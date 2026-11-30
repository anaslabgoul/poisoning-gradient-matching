"""Fresh two-surrogate Witches' Brew poisons; one undefended victim per target.

Preserves the previous Imagenette targets, poison row IDs, pixel budget and
victim recipe. Only the surrogate ensemble changes. No defense is trained.
"""
import argparse
import copy
import json
import math
from pathlib import Path
import shutil
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import forest
from experiments.compare_defenses import seed_all, write_json
from experiments.run_bilevel_trials import (SliceExpired, capture_rng, restore_rng,
    save_checkpoint, prepare_gradient_journal)
from experiments.run_imagenette_warmup import (ImagenetteExperiment, CanonicalDataset,
    ObservedWitch, MEAN, STD, digest, global_norm)


class MeanEnsembleVictim:
    """Separately normalized model objectives, sharing a single pixel pattern."""
    def __init__(self, models):
        self.models = models

    def eval(self, dropout=False):
        for model in self.models:
            model.eval()

    def gradient(self, images, labels, criterion=None):
        gradients, norms = [], []
        for model in self.models:
            gradient = torch.autograd.grad((criterion or F.cross_entropy)(model(images), labels),
                                           tuple(model.parameters()))
            gradients.append(gradient)
            norms.append(sum(g.detach().square().sum() for g in gradient).sqrt())
        return gradients, norms

    def compute(self, closure, *args):
        outputs = []
        for index, model in enumerate(self.models):
            # Clear observational model gradients; only the pixel gradient drives Adam.
            model.zero_grad(set_to_none=True)
            arguments = [None if value is None else value[index] for value in args]
            outputs.append(closure(model, F.cross_entropy, None, *arguments))
        return (torch.stack([row[0] for row in outputs]).mean(),
                torch.stack([row[1].float() for row in outputs]).mean())

    def distributed_control(self, inputs, labels, slices, positions):
        return inputs, labels, slices, positions, None

    def sync_gradients(self, inputs):
        return inputs


class MeanEnsembleWitch(ObservedWitch):
    def _define_objective(self, inputs, labels, targets, intended_classes, true_classes):
        def closure(model, criterion, optimizer, target_grad, target_clean_grad, target_gnorm):
            outputs = model(inputs)
            poison_loss = criterion(outputs, labels)
            gradients = torch.autograd.grad(poison_loss, tuple(model.parameters()),
                                            retain_graph=True, create_graph=True)
            # Original whole-network cosine objective; mean over models explicitly.
            loss = self._passenger_loss(gradients, target_grad, target_clean_grad, target_gnorm)
            (loss/self.args.ensemble).backward(retain_graph=self.retain)
            prediction = (outputs.detach().argmax(1) == labels).sum()
            return loss.detach().cpu(), prediction.detach().cpu()
        return closure

    def _initialize_brew(self, victim, kettle):
        super()._initialize_brew(victim, kettle)
        expected = .0125  # previous actual lr = .1 * (64/512), for one model
        if not math.isclose(self.tau0, expected, rel_tol=0., abs_tol=1e-15):
            raise RuntimeError('Effective poison Adam learning rate changed.')
        print(json.dumps(dict(event='ensemble_attack_settings', surrogate_count=2,
            tau_argument=self.args.tau, effective_adam_lr=self.tau0,
            gradient_scope='all-network', reduction='mean of model-specific cosine losses')), flush=True)


def attack_options():
    options = forest.options().parse_args([])
    options.dataset, options.pbatch, options.attackiter, options.restarts = 'Imagenette', 64, 250, 8
    options.eps, options.budget, options.ensemble = 16., 95/9469, 2
    # The original framework divides tau by ensemble size. Compensate exactly.
    options.tau = .2
    return options


class EnsembleExperiment(ImagenetteExperiment):
    def __init__(self, args, protocol):
        super().__init__(args, protocol)
        self.reference = Path(args.reference).resolve()
        old_manifest = json.loads((self.reference/'manifest.json').read_text())
        if old_manifest['cases'] != self.cases:
            raise RuntimeError('Target or poison row selection changed from the paired benchmark.')
        ready = json.loads((self.reference/'source-ready.json').read_text())
        source = self.reference/'models/surrogate.pt'
        expected = protocol['reused_source_sha256'][args.target_index]
        if digest(source) != expected or ready['model_sha256'] != expected:
            raise RuntimeError('Old clean attack surrogate failed its identity check.')
        old_record = json.loads((self.reference/'runs/surrogate.json').read_text())
        if (old_record['status'] != 'complete' or old_record['seed'] != 314159 or
                len(old_record['history']) != 80):
            raise RuntimeError('Require completed seed-314159 clean attack surrogate.')
        if old_manifest['protocol']['optimizer'] != protocol['optimizer']:
            raise RuntimeError('Victim optimizer recipe changed.')
        destination = self.out/'models/surrogate-314159.pt'
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            temporary = destination.with_suffix('.tmp')
            shutil.copyfile(source, temporary)
            temporary.replace(destination)
        if digest(destination) != expected:
            raise RuntimeError('Copied attack source checksum mismatch.')
        write_json(self.out/'reused-source.json', dict(seed=314159, source=str(source),
            sha256=expected, role='Clean brewing surrogate only; never reused as the victim'))
        manifest = json.loads((self.out/'manifest.json').read_text())
        manifest.update(regularizer_scope='none; all new training is ordinary CE',
            victim_models=1, victim_seed=18001, surrogate_seeds=[314159,314160],
            reused_clean_sources=1, new_clean_sources=1, attack_ensemble_reduction='mean of two model-specific cosine losses',
            effective_poison_adam_lr=.0125, reference=str(self.reference))
        write_json(self.out/'manifest.json', manifest)

    def train_ce(self, condition, seed, poison=None):
        if (condition,seed) not in (('surrogate-314160',314160),('standard',18001)):
            raise ValueError('Only one additional clean source and one victim are authorized.')
        if (poison is None) != (condition=='surrogate-314160'):
            raise ValueError('Poison source/victim roles are inconsistent.')
        result_path = self.out/'runs'/(condition+'.json')
        if result_path.exists():
            return json.loads(result_path.read_text())
        if self.expired():
            raise SliceExpired()
        model = self.model(seed)
        optimizer = torch.optim.SGD(model.parameters(), lr=.05, momentum=.9,
                                    nesterov=True, weight_decay=.0005)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer,[40,60,72],gamma=.1)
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
        steps = math.ceil(len(self.labels)/64)
        journal = prepare_gradient_journal(self.out/'gradients'/(condition+'.jsonl'),epoch*steps+batches)
        last_metrics = None

        def checkpoint(destination=path):
            save_checkpoint(destination,dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),epoch=epoch,offset=offset,order=order,
                history=history,total=total,batches=batches,elapsed=elapsed+time.monotonic()-resumed,
                rng=capture_rng(generators),source_sha256=self.source_hash,seed=seed,last_metrics=last_metrics))

        print(json.dumps(dict(event='condition_started',condition=condition,seed=seed,epoch=epoch+1,offset=offset)),flush=True)
        try:
            while epoch < 80:
                if order is None:
                    order = torch.randperm(len(self.labels),generator=generators[0])
                while offset < len(order):
                    if self.expired():
                        checkpoint(); raise SliceExpired()
                    indices=order[offset:offset+64]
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
                        epochs=80,processed=offset,train_images=len(order),metrics=last_metrics,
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
            record=dict(condition=condition,status='complete',seed=seed,epochs=80,history=history,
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
                raise RuntimeError('Second clean surrogate failed; ensemble brewing is invalid.') from error
            return record
        finally:
            journal.close()
            del model,optimizer
            torch.cuda.empty_cache()

    def brew(self):
        path=self.out/'poisons/poison.pt'; receipt=path.with_suffix('.json')
        if path.exists() and receipt.exists():
            stored=torch.load(path,map_location='cpu',weights_only=True)
            metadata=json.loads(receipt.read_text())
            if stored['case']!=self.case or metadata['sha256']!=digest(path):
                raise RuntimeError('Saved ensemble poison identity mismatch.')
            return stored['delta']
        models=[]
        for seed in (314159,314160):
            model=self.model(seed)
            model.load_state_dict(torch.load(self.out/'models'/('surrogate-'+str(seed)+'.pt'),
                map_location=self.device,weights_only=True))
            models.append(model)
        dataset=CanonicalDataset(self.train_images,self.labels)
        ids=self.case['poison_ids']; target_id=self.case['target_id']
        target=torch.from_numpy(np.array(self.valid[target_id],copy=True)).float()/255
        target=(target-torch.tensor(MEAN)[:,None,None])/torch.tensor(STD)[:,None,None]
        options=attack_options()
        kettle=SimpleNamespace(args=options,trainset=dataset,dm=self.dm,ds=self.ds,
            poison_ids=torch.tensor(ids),poisonset=torch.utils.data.Subset(dataset,ids),
            targetset=[(target,self.case['true_label'],target_id)],
            poison_setup=dict(intended_class=[self.case['intended_label']]),
            poison_lookup={image_id:i for i,image_id in enumerate(ids)},augment=self.augment)
        kettle.poisonloader=torch.utils.data.DataLoader(kettle.poisonset,batch_size=64,shuffle=False,num_workers=0)
        kettle.initialize_poison=lambda initializer=None: forest.Kettle.initialize_poison(kettle,initializer)
        victim=MeanEnsembleVictim(models)
        witch=MeanEnsembleWitch(options,dict(device=self.device,dtype=torch.float32,non_blocking=True))
        witch.owner,witch.poison_batches=self,len(kettle.poisonloader)
        witch._initialize_brew(victim,kettle)
        progress_path=self.out/'checkpoints/brewing.pt'
        seed_all(self.case['poison_seed'])
        source_hashes=[digest(self.out/'models'/('surrogate-'+str(seed)+'.pt')) for seed in (314159,314160)]
        if progress_path.exists():
            progress=torch.load(progress_path,map_location='cpu',weights_only=False)
            if progress['case']!=self.case or progress['source_hashes']!=source_hashes:
                raise RuntimeError('Brewing checkpoint sources or target changed.')
            restore_rng(progress['rng'],[])
        else:
            progress=dict(next_restart=0,best_score=None,best_delta=None,case=self.case,
                source_hashes=source_hashes,seconds=0.,scores=[])
        for trial in range(progress['next_restart'],8):
            if self.expired(margin=900):
                raise SliceExpired()
            witch.restart,witch.observed_batches=trial,0
            self.status(phase='brewing',restart=trial+1,restarts=8,iteration=0,iterations=250,
                ensemble_size=2,effective_adam_lr=witch.tau0)
            progress['rng']=capture_rng([])
            save_checkpoint(progress_path,progress)
            started=time.monotonic()
            delta,score=witch._run_trial(victim,kettle)
            score=float(score)
            if not math.isfinite(score) or not torch.isfinite(delta).all():
                raise FloatingPointError('Nonfinite two-model brewing result.')
            if progress['best_score'] is None or score < progress['best_score']:
                progress.update(best_score=score,best_delta=delta.detach().cpu())
            progress['scores'].append(score)
            progress.update(next_restart=trial+1,rng=capture_rng([]),seconds=progress['seconds']+time.monotonic()-started)
            save_checkpoint(progress_path,progress)
            print(json.dumps(dict(event='poison_restart_complete',restart=trial+1,
                score=score,seconds=progress['seconds'])),flush=True)
        delta=progress['best_delta']
        maximum=float((delta*self.ds.cpu()).abs().max())
        if maximum > 16/255+1e-6:
            raise RuntimeError('Poison pixel bound exceeded.')
        save_checkpoint(path,dict(delta=delta,case=self.case,source_hashes=source_hashes))
        write_json(receipt,dict(sha256=digest(path),count=95,pixel_linf=maximum,
            matching_loss=progress['best_score'],restart_scores=progress['scores'],seconds=progress['seconds'],
            surrogate_seeds=[314159,314160],source_hashes=source_hashes,scope='all-network',
            reduction='mean of two separately normalized cosine losses',tau_argument=.2,
            initial_effective_adam_lr=.0125,iterations=250,restarts=8,poison_batch=64))
        progress_path.unlink(missing_ok=True)
        del models,model,victim,witch
        torch.cuda.empty_cache()
        return delta

    def summarize(self):
        path=self.out/'runs/standard.json'
        record=json.loads(path.read_text()) if path.exists() else {}
        target=record.get('target') or {}
        result=dict(expected_victims=1,attempted=int(bool(record)),
            completed=int(record.get('status')=='complete'),
            numerical_failures=int(record.get('status')=='numerical_failure'),
            dataset='Imagenette320',condition='undefended-two-surrogate-poison',
            seed=18001,epochs=80,target=self.case['resolved_path'],true_label=self.case['true_name'],
            intended_label=self.case['intended_name'],status=record.get('status','pending'),
            accuracy=record.get('clean_validation_accuracy'),
            full_validation_accuracy=record.get('full_validation_accuracy'),
            attack_success=target.get('attack_success'),target_correct=target.get('target_correct'),
            true_probability=target.get('true_probability'),intended_probability=target.get('intended_probability'),
            train_seconds=record.get('train_seconds'),error=record.get('error'))
        write_json(self.out/'results.json',result)
        return result

    def run(self):
        self.summarize()
        source=self.train_ce('surrogate-314160',314160)
        if source['status']!='complete':
            raise RuntimeError('No valid second attack surrogate.')
        write_json(self.out/'source-ready.json',dict(surrogate_seeds=[314159,314160],
            source_hashes=[digest(self.out/'models'/('surrogate-'+str(s)+'.pt')) for s in (314159,314160)],
            new_source_accuracy=source['clean_validation_accuracy'],victim_seed=18001))
        poison=self.brew()
        self.train_ce('standard',18001,poison)
        result=self.summarize()
        self.status(phase='complete' if result['completed'] else 'complete_with_failures',
            completed=result['completed'],numerical_failures=result['numerical_failures'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol',default='experiments/protocols/imagenette-two-surrogates-one-seed.json')
    parser.add_argument('--data',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--reference',required=True)
    parser.add_argument('--target-index',type=int,choices=[0,1],required=True)
    parser.add_argument('--slice-seconds',type=float,default=6600.)
    args=parser.parse_args(); protocol=json.loads(Path(args.protocol).read_text())
    if (protocol['victim_seeds']!=[18001] or protocol['conditions']!=['standard'] or
            protocol['surrogate_seeds']!=[314159,314160] or protocol['new_victims_total']!=2):
        raise ValueError('Require exactly one undefended seed per target and two attack surrogates.')
    worker=None
    try:
        worker=EnsembleExperiment(args,protocol)
        worker.run()
    except SliceExpired:
        if worker:
            worker.status(phase='checkpointed',reason='Training resumes exactly; interrupted brewing restarts replay saved RNG.')
        return 75
    except BaseException:
        write_json(Path(args.output)/'status.json',dict(phase='failed',traceback=traceback.format_exc()))
        raise
    return 0


if __name__=='__main__':
    sys.exit(main())
