"""User-specified Imagenette restart: budget5%, K1, 40 epochs, batch128.

Preprocessing and targets are unchanged. Both surrogate and victim start from
random weights. No old checkpoint/poison and no defense condition is reused.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import socket
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import forest
from forest.data.kettle import Kettle
from experiments.compare_defenses import seed_all,write_json
from experiments.run_bilevel_trials import (SliceExpired,capture_rng,restore_rng,
    save_checkpoint,prepare_gradient_journal)
from experiments.run_imagenette_warmup import (ImagenetteExperiment,CropAugment,
    CanonicalDataset,BrewingVictim,ObservedWitch,build_cache,MEAN,STD,digest,global_norm)


def validate_protocol(protocol):
    expected=dict(dataset='Imagenette320',epochs=40,batch_size=128,pretrained=False,
        surrogate_seed=314159,victim_seed=18001,conditions=['standard'])
    if any(protocol.get(k)!=v for k,v in expected.items()):
        raise ValueError('Protocol differs from the exact user-specified training.')
    if protocol['optimizer'] != dict(lr=.1,momentum=.9,nesterov=True,weight_decay=.0005,
                                    milestones=[14,24,35],gamma=.1):
        raise ValueError('SGD/scheduler hyperparameters changed.')
    if protocol['attack'] != dict(budget=.05,poison_count=474,epsilon=16,iterations=250,
                                 restarts=8,ensemble=1,tau=.1,batch=128,optimizer='signAdam',loss='similarity'):
        raise ValueError('Poison hyperparameters changed.')


def poison_ids_for(labels, intended, seed):
    candidates=np.flatnonzero(np.asarray(labels)==intended)
    count=math.ceil(.05*len(labels))
    return np.random.RandomState(seed).choice(candidates,count,replace=False).tolist()


def make_optimizer(model):
    optimizer=torch.optim.SGD(model.parameters(),lr=.1,momentum=.9,nesterov=True,weight_decay=.0005)
    return optimizer,torch.optim.lr_scheduler.MultiStepLR(optimizer,[14,24,35],gamma=.1)


def attack_options():
    options=forest.options().parse_args([])
    options.dataset,options.pbatch,options.attackiter,options.restarts='Imagenette',128,250,8
    options.eps,options.budget,options.ensemble,options.tau=16.,.05,1,.1
    return options


class Budget5Experiment(ImagenetteExperiment):
    def __init__(self, args, protocol):
        self.args, self.protocol = args, protocol
        self.out = Path(args.output).resolve()
        self.out.mkdir(parents=True, exist_ok=True)
        self.deadline = time.monotonic()+args.slice_seconds
        self.stop_requested = False
        for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
            signal.signal(signum, lambda *_: setattr(self, 'stop_requested', True))
        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        self.device = torch.device('cuda:0')
        self.dm = torch.tensor(MEAN, device=self.device)[None, :, None, None]
        self.ds = torch.tensor(STD, device=self.device)[None, :, None, None]
        self.augment = CropAugment()
        self.status(phase='loading_data')
        train = torchvision.datasets.Imagenette(args.data, split='train', size='320px', download=False)
        valid = torchvision.datasets.Imagenette(args.data, split='val', size='320px', download=False)
        if len(train) != 9469 or len(valid) != 3925 or len(train.wnids) != 10:
            raise RuntimeError('Require full clean-label Imagenette v2: 9469 train/3925 validation.')
        cache_root = Path(args.data)/'cache'
        cache_root.mkdir(exist_ok=True)
        self.train_images = build_cache(cache_root, 'train', train._samples, 4)
        self.valid = build_cache(cache_root, 'val', valid._samples, 4)
        self.labels = torch.tensor([y for _, y in train._samples], dtype=torch.long)
        self.valid_labels = torch.tensor([y for _, y in valid._samples], dtype=torch.long)
        self.cases = []
        for spec in protocol['targets']:
            paths = [Path(path).relative_to(Path(args.data)/'imagenette2-320').as_posix()
                     for path, _ in valid._samples]
            if spec.get('path'):
                target = paths.index(spec['path'])
            else:
                candidates = [i for i, label in enumerate(self.valid_labels.tolist())
                              if train.wnids[label] == spec['true_wnid']]
                target = int(np.random.RandomState(spec['selection_seed']).choice(candidates))
            true_label = int(self.valid_labels[target])
            intended = train.wnid_to_idx[spec['intended_wnid']]
            if train.wnids[true_label] != spec['true_wnid'] or true_label == intended:
                raise RuntimeError('Invalid predeclared target class.')
            poison_ids = poison_ids_for(self.labels.numpy(), intended, spec['poison_seed'])
            self.cases.append(dict(**spec, target_id=target, true_label=true_label,
                intended_label=intended, resolved_path=paths[target], poison_ids=poison_ids))
        self.case = self.cases[args.target_index]
        if len({c['target_id'] for c in self.cases}) != 2:
            raise RuntimeError('Targets must be distinct.')
        self.excluded = {c['target_id'] for c in self.cases}
        self.source_hash = hashlib.sha256(b''.join((Path(__file__).resolve().parents[1]/p).read_bytes()
            for p in protocol['source_files'])).hexdigest()
        frozen = dict(protocol=protocol, cases=self.cases, source_sha256=self.source_hash)
        frozen_path = self.out/'frozen.json'
        if frozen_path.exists() and json.loads(frozen_path.read_text()) != frozen:
            raise RuntimeError('Refuse to mix protocol, target, code or poison identities.')
        write_json(frozen_path, frozen)
        write_json(self.out/'cases.json', self.cases)
        write_json(self.out/'manifest.json', dict(**frozen, host=socket.gethostname(),
            gpu=torch.cuda.get_device_name(), torch=torch.__version__, torchvision=torchvision.__version__,
            target_index=args.target_index, pretrained=False,
            precision='FP32; TF32 enabled; cuDNN autotune enabled; no cross-GPU bitwise claim',
            normalization=dict(mean=MEAN, std=STD), train_cache='Resize shorter side 320, center crop 320; uint8',
            train_augmentation='Differentiable random resized crop 224, scale .08..1, ratio .75..1.333; horizontal flip .5; bilinear, no antialias',
            evaluation='Resize shorter side 256, center crop 224; common two-target exclusion (3923 images), also full 3925',
            attack_scope='ALL network parameters; original WitchGradientMatching objective and optimizer',
            regularizer_scope='none; source and victim both use ordinary CE'))

    def train_ce(self, condition, seed, poison=None):
        if (condition,seed) not in (('surrogate',314159),('standard',18001)):
            raise ValueError('Only one fresh clean source and one fresh victim are authorized.')
        if (poison is None) != (condition=='surrogate'):
            raise ValueError('Poison source/victim roles are inconsistent.')
        result_path = self.out/'runs'/(condition+'.json')
        if result_path.exists():
            return json.loads(result_path.read_text())
        if self.expired():
            raise SliceExpired()
        model = self.model(seed)
        optimizer,scheduler = make_optimizer(model)
        generators = [torch.Generator().manual_seed(seed+100),torch.Generator().manual_seed(seed+200)]
        path = self.out/'checkpoints'/(condition+'.pt')
        epoch,offset,order,history,total,batches,elapsed = 0,0,None,[],0.,0,0.
        if path.exists():
            saved = torch.load(path,map_location='cpu',weights_only=False)
            if saved['source_sha256'] != self.source_hash or saved['seed'] != seed:
                raise RuntimeError('CE checkpoint source or seed mismatch.')
            model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
            scheduler.load_state_dict(saved['scheduler'])
            epoch,offset,order = saved['epoch'],saved['offset'],saved['order']
            history,total,batches,elapsed = saved['history'],saved['total'],saved['batches'],saved['elapsed']
            restore_rng(saved['rng'],generators)
            del saved
        resumed = time.monotonic(); last_saved = resumed
        steps = math.ceil(len(self.labels)/128)
        journal = prepare_gradient_journal(self.out/'gradients'/(condition+'.jsonl'),epoch*steps+batches)
        last_metrics = None

        def checkpoint(destination=path):
            save_checkpoint(destination,dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),epoch=epoch,offset=offset,order=order,
                history=history,total=total,batches=batches,elapsed=elapsed+time.monotonic()-resumed,
                rng=capture_rng(generators),source_sha256=self.source_hash,seed=seed,last_metrics=last_metrics))

        print(json.dumps(dict(event='condition_started',condition=condition,seed=seed,epoch=epoch+1,offset=offset)),flush=True)
        try:
            while epoch < 40:
                if order is None:
                    order = torch.randperm(len(self.labels),generator=generators[0])
                while offset < len(order):
                    if self.expired():
                        checkpoint(); raise SliceExpired()
                    indices=order[offset:offset+128]
                    x,y=self.batch(indices,poison)
                    x=self.augment(x,torch.rand(len(indices),41,generator=generators[1]))
                    model.train(); optimizer.zero_grad(set_to_none=True)
                    loss=F.cross_entropy(model(x),y)
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Nonfinite CE loss.')
                    loss.backward()
                    if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()):
                        raise FloatingPointError('Nonfinite CE gradient.')
                    norm=global_norm([p.grad for p in model.parameters()])
                    optimizer.step()
                    if not all(torch.isfinite(v).all() for v in model.state_dict().values()):
                        raise FloatingPointError('Nonfinite parameter or BatchNorm buffer.')
                    value=float(loss.detach()); offset+=len(indices); batches+=1
                    total+=value*len(indices)
                    last_metrics=dict(classification=value,ce_gradient_norm=norm,learning_rate=optimizer.param_groups[0]['lr'])
                    journal.write(json.dumps(dict(global_step=epoch*steps+batches,epoch=epoch+1,
                        batch=batches,condition=condition,seed=seed,metrics=last_metrics),allow_nan=False)+'\n')
                    self.status(phase='training',condition=condition,seed=seed,epoch=epoch+1,
                        epochs=40,processed=offset,train_images=len(order),metrics=last_metrics,
                        train_seconds=elapsed+time.monotonic()-resumed)
                    if batches==1 or batches%25==0:
                        print(json.dumps(dict(event='batch',condition=condition,epoch=epoch+1,
                            processed=offset,classification=value)),flush=True)
                    if time.monotonic()-last_saved >= 120:
                        checkpoint(); last_saved=time.monotonic()
                epoch+=1; scheduler.step()
                row=dict(epoch=epoch,classification=total/len(order),next_lr=optimizer.param_groups[0]['lr'],
                    target=self.target_metrics(model))
                history.append(row)
                print(json.dumps(dict(event='epoch',condition=condition,**row)),flush=True)
                order,offset,total,batches=None,0,0.,0
                checkpoint(); last_saved=time.monotonic()
            record=dict(condition=condition,status='complete',seed=seed,epochs=40,history=history,
                train_seconds=elapsed+time.monotonic()-resumed,poisoned=poison is not None,
                defense='none',source_sha256=self.source_hash,**self.evaluate(model))
            if poison is not None:
                record['poison_sha256']=digest(self.out/'poisons/poison.pt')
            save_checkpoint(self.out/'models'/(condition+'.pt'),{k:v.cpu() for k,v in model.state_dict().items()})
            write_json(result_path,record)
            path.unlink(missing_ok=True)
            print(json.dumps(dict(event='condition_complete',condition=condition,
                accuracy=record['clean_validation_accuracy'],target=record['target'])),flush=True)
            return record
        except FloatingPointError as error:
            checkpoint(self.out/'failures'/(condition+'.pt'))
            record=dict(condition=condition,status='numerical_failure',seed=seed,error=str(error),
                epoch=epoch+1,processed=offset,history=history,last_finite_metrics=last_metrics,
                train_seconds=elapsed+time.monotonic()-resumed,target=None)
            write_json(result_path,record)
            if condition!='standard':
                raise RuntimeError('Clean surrogate failed; brewing is invalid.') from error
            return record
        finally:
            journal.close()
            del model,optimizer
            torch.cuda.empty_cache()

    def brew(self):
        path = self.out/'poisons/poison.pt'
        receipt = path.with_suffix('.json')
        if path.exists() and receipt.exists():
            saved = torch.load(path, map_location='cpu', weights_only=True)
            if saved['case'] != self.case or digest(path) != json.loads(receipt.read_text())['sha256']:
                raise RuntimeError('Poison target or checksum mismatch.')
            return saved['delta']
        model = self.model(314159)
        model.load_state_dict(torch.load(self.out/'models/surrogate.pt', map_location=self.device, weights_only=True))
        dataset = CanonicalDataset(self.train_images, self.labels)
        ids = self.case['poison_ids']
        target_id = self.case['target_id']
        target = torch.from_numpy(np.array(self.valid[target_id], copy=True)).float()/255
        target = (target-torch.tensor(MEAN)[:,None,None])/torch.tensor(STD)[:,None,None]
        options = attack_options()
        kettle = SimpleNamespace(args=options, trainset=dataset, dm=self.dm, ds=self.ds,
            poison_ids=torch.tensor(ids), poisonset=torch.utils.data.Subset(dataset, ids),
            targetset=[(target, self.case['true_label'], target_id)],
            poison_setup=dict(intended_class=[self.case['intended_label']]),
            poison_lookup={image_id:i for i,image_id in enumerate(ids)}, augment=self.augment)
        kettle.poisonloader = torch.utils.data.DataLoader(kettle.poisonset, batch_size=128,
            shuffle=False, num_workers=0)
        kettle.initialize_poison = lambda initializer=None: Kettle.initialize_poison(kettle, initializer)
        victim = BrewingVictim(model)
        witch = ObservedWitch(options, dict(device=self.device, dtype=torch.float32, non_blocking=True))
        witch.owner, witch.poison_batches = self, len(kettle.poisonloader)
        witch._initialize_brew(victim, kettle)
        if not math.isclose(witch.tau0, .025, rel_tol=0, abs_tol=1e-15):
            raise RuntimeError('Original tau/batch scaling changed.')
        print(json.dumps(dict(event='attack_settings', ensemble=1, tau=.1, poison_batch=128, effective_adam_lr=witch.tau0)), flush=True)
        progress_path = self.out/'checkpoints/brewing.pt'
        seed_all(self.case['poison_seed'])
        if progress_path.exists():
            progress = torch.load(progress_path, map_location='cpu', weights_only=False)
            if progress['case'] != self.case:
                raise RuntimeError('Brewing checkpoint target mismatch.')
            restore_rng(progress['rng'], [])
        else:
            progress = dict(next_restart=0, best_score=None, best_delta=None, case=self.case, seconds=0.)
        for trial in range(progress['next_restart'], 8):
            if self.expired(margin=900):
                raise SliceExpired()
            witch.restart, witch.observed_batches = trial, 0
            self.status(phase='brewing', restart=trial+1, restarts=8, iteration=0, iterations=250)
            # Commit the RNG at restart entry. Interrupted trials replay exactly.
            progress['rng'] = capture_rng([])
            save_checkpoint(progress_path, progress)
            started = time.monotonic()
            delta, score = witch._run_trial(victim, kettle)
            score = float(score)
            if not math.isfinite(score) or not torch.isfinite(delta).all():
                raise FloatingPointError('Nonfinite original gradient-matching poison.')
            if progress['best_score'] is None or score < progress['best_score']:
                progress.update(best_score=score, best_delta=delta.detach().cpu())
            progress.update(next_restart=trial+1, rng=capture_rng([]), seconds=progress['seconds']+time.monotonic()-started)
            save_checkpoint(progress_path, progress)
            print(json.dumps(dict(event='poison_restart_complete', restart=trial+1, score=score,
                seconds=progress['seconds'])), flush=True)
        delta = progress['best_delta']
        maximum = float((delta*self.ds.cpu()).abs().max())
        if maximum > 16/255+1e-6:
            raise RuntimeError('Poison bound violation.')
        save_checkpoint(path, dict(delta=delta, case=self.case))
        write_json(receipt, dict(sha256=digest(path), count=474, pixel_linf=maximum,
            matching_loss=progress['best_score'], seconds=progress['seconds'], scope='all-network',
            recipe='Original WitchGradientMatching._run_trial; signAdam; similarity; 250 iterations; 8 restarts', ensemble=1, tau=.1, poison_batch=128, effective_adam_lr=witch.tau0))
        progress_path.unlink(missing_ok=True)
        del model, victim, witch
        torch.cuda.empty_cache()
        return delta


    def summarize(self):
        path=self.out/'runs/standard.json'
        record=json.loads(path.read_text()) if path.exists() else {}
        target=record.get('target') or {}
        result=dict(expected_victims=1,completed=int(record.get('status')=='complete'),
            numerical_failures=int(record.get('status')=='numerical_failure'),
            status=record.get('status','pending'),seed=18001,epochs=40,poison_count=474,
            true_label=self.case['true_name'],intended_label=self.case['intended_name'],
            target=self.case['resolved_path'],accuracy=record.get('clean_validation_accuracy'),
            full_validation_accuracy=record.get('full_validation_accuracy'),
            attack_success=target.get('attack_success'),target_correct=target.get('target_correct'),
            true_probability=target.get('true_probability'),intended_probability=target.get('intended_probability'),
            train_seconds=record.get('train_seconds'),error=record.get('error'))
        write_json(self.out/'results.json',result)
        return result

    def run(self):
        self.summarize()
        source=self.train_ce('surrogate',314159)
        if source['status']!='complete':
            raise RuntimeError('No valid freshly trained clean surrogate.')
        write_json(self.out/'source-ready.json',dict(seed=314159,pretrained=False,
            source_accuracy=source['clean_validation_accuracy'],target=source['target'],
            model_sha256=digest(self.out/'models/surrogate.pt'),epochs=40))
        poison=self.brew()
        self.train_ce('standard',18001,poison)
        result=self.summarize()
        self.status(phase='complete' if result['completed'] else 'complete_with_failures',
            completed=result['completed'],numerical_failures=result['numerical_failures'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol',default='experiments/protocols/imagenette-budget5-user-settings.json')
    parser.add_argument('--data',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--target-index',type=int,choices=[0,1],required=True)
    parser.add_argument('--slice-seconds',type=float,default=6600.)
    args=parser.parse_args(); protocol=json.loads(Path(args.protocol).read_text())
    validate_protocol(protocol)
    worker=None
    try:
        worker=Budget5Experiment(args,protocol)
        worker.run()
    except SliceExpired:
        if worker: worker.status(phase='checkpointed',reason='Exact training state saved; brewing replays interrupted restart.')
        return 75
    except BaseException:
        write_json(Path(args.output)/'status.json',dict(phase='failed',traceback=traceback.format_exc()))
        raise
    return 0


if __name__=='__main__':
    sys.exit(main())
