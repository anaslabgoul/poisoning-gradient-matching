"""Matched, resumable final-classifier gradient consistency on saved WB poisons."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import socket
import sys
import time
import traceback

import numpy as np
import torch
from torch.utils.data import DataLoader

from imagenette_gc_replay import ReplaySampler, resumed_iterator
from bilevel import bilevel_backward


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b''):
            value.update(chunk)
    return value.hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def save(path, data):
    temporary = path.with_suffix(path.suffix+'.tmp')
    torch.save(data, temporary)
    temporary.replace(path)


def state_hash(model):
    value = hashlib.sha256()
    for key, tensor in model.state_dict().items():
        value.update(key.encode())
        value.update(tensor.detach().cpu().numpy().tobytes())
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--case', type=int, choices=range(14), required=True)
    parser.add_argument('--slice-seconds', type=float, default=6600)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    protocol = json.loads((root/'protocol.json').read_text())
    frozen = json.loads((root/'inputs/baseline-protocol.json').read_text())
    case = protocol['cases'][args.case]
    assert case['case_id'] == args.case and protocol['lambda'] == 1e-7
    assert protocol['defense']['gradient_scope'] == 'last-weight'
    assert protocol['epochs'] == 60 and protocol['new_poison_brews'] == 0
    reference = root/'code/reference'
    sys.path.insert(0, str(reference/'src'))
    from witchesbrew.config import Config
    from witchesbrew.data.datasets import build_datasets, denormalization_tensors, make_loader
    from witchesbrew.data.augment import augmentation_for
    from witchesbrew.models.factory import build_model
    from witchesbrew.train import build_optimizer, inject_poison, evaluate_accuracy, check_targets
    from witchesbrew.utils import set_seed
    torch.set_num_threads(4)
    torch.multiprocessing.set_sharing_strategy('file_system')
    if not torch.cuda.is_available():
        raise RuntimeError('A CUDA allocation is required.')
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device('cuda')
    directory = root/f'case{args.case:02d}'
    directory.mkdir(exist_ok=True)
    import fcntl
    lock = (directory/'worker.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    identity = dict(protocol_sha256=digest(root/'protocol.json'),
        runner_sha256=digest(Path(__file__)), replay_sha256=digest(root/'code/imagenette_gc_replay.py'),
        bilevel_sha256=digest(root/'code/bilevel.py'),
        case_id=args.case, victim_seed=case['victim_seed'])
    result_path = directory/'result.json'
    if result_path.exists():
        assert json.loads(result_path.read_text())['identity'] == identity
        print('Existing result identity verified.', flush=True)
        return 0
    input_directory = root/'inputs'/f'case{args.case:02d}'
    assert digest(input_directory/'poison.pt') == case['poison_sha256']
    assert digest(input_directory/'result.json') == case['result_sha256']
    baseline = json.loads((input_directory/'result.json').read_text())
    saved = torch.load(input_directory/'poison.pt', map_location='cpu', weights_only=True)
    assert saved['case'] == frozen['cases'][args.case] == baseline['resolved_case']
    assert baseline['config']['budget'] == .05 and baseline['poison_count'] == 474
    assert baseline['victims'][0]['seed'] == case['victim_seed']
    assert len(baseline['victims'][0]['history']['epochs']) == 60
    assert baseline['case_success'] == case['baseline_attack_success']
    assert baseline['mean_valid_acc'] == case['baseline_validation_accuracy']
    config = Config(**frozen['config'])
    config.data_path = str(root/'data/imagenette2-320')
    config.data_mean, config.data_std = frozen['normalization']['mean'], frozen['normalization']['std']
    train, valid = build_datasets(config.dataset, config.data_path, config)
    assert len(train) == 9469 and len(valid) == 3925
    target_id = saved['case']['target_ids'][0]
    assert Path(valid.base.samples[target_id][0]).relative_to(Path(config.data_path)).as_posix() == case['target']
    assert valid.targets[target_id] == saved['case']['target_class']
    assert all(train.targets[i] == saved['case']['poison_class'] for i in saved['case']['poison_ids'])
    poison = saved['delta'].to(device)
    assert tuple(poison.shape) == (474, 3, 224, 224) and torch.isfinite(poison).all()
    dm, ds = denormalization_tensors(config.dataset, device)
    assert float((poison*ds).abs().max()) <= 16/255+1e-6
    lookup = {int(image_id):i for i,image_id in enumerate(saved['case']['poison_ids'])}
    target = valid[target_id][0].unsqueeze(0).to(device)
    intended = torch.tensor([saved['case']['poison_class']], device=device)
    true = torch.tensor([saved['case']['target_class']], device=device)
    augment = augmentation_for(config).to(device)
    started, deadline = time.monotonic(), time.monotonic()+args.slice_seconds
    stopping = [False]
    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
        signal.signal(signum, lambda *_: stopping.__setitem__(0, True))
    state = dict(**identity, hostname=socket.gethostname(), job_id=os.environ.get('SLURM_JOB_ID'),
        gpu=torch.cuda.get_device_name(), torch=torch.__version__,
        lambda_weight=1e-7, gradient_scope='last-weight', epochs=60,
        baseline_attack_success=case['baseline_attack_success'],
        baseline_validation_accuracy=case['baseline_validation_accuracy'])

    def status(**values):
        state.update(values, updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        write_json(directory/'status.json', state)

    # A temporary model checks the complete requested batch and regularizer.
    # The actual training initialization and all RNG streams are reset below.
    if not (directory/'preflight.json').exists():
        status(phase='preflight')
        set_seed(case['victim_seed'])
        probe = build_model(config.net, config.dataset, 10, config.width).to(device)
        images = torch.stack([train[i][0] for i in range(128)]).to(device)
        labels = torch.tensor([train[i][1] for i in range(128)],device=device)
        probe.train()
        generator = torch.Generator(device=device).manual_seed(case['effective_victim_seed']+9_000_000)
        before = time.monotonic()
        _, metrics = bilevel_backward(probe, augment(images), labels, 1e-7,
            radius=16., steps=3, step_size=32/3, chunk_size=4, dm=dm, ds=ds,
            generator=generator, regularizer_samples=8, gradient_scope='last-weight',
            gradient_diagnostics=True)
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in probe.parameters())
        optimizer, _ = build_optimizer(probe, config)
        optimizer.step()
        assert all(torch.isfinite(v).all() for v in probe.state_dict().values())
        torch.cuda.synchronize()
        write_json(directory/'preflight.json',dict(**state,seconds=time.monotonic()-before,
            batch_size=128,regularizer_samples=8,chunk_size=4,
            metrics={k:float(v) for k,v in metrics.items()},peak_memory_bytes=torch.cuda.max_memory_allocated()))
        del probe, images, labels, optimizer, metrics
        torch.cuda.empty_cache()

    set_seed(case['victim_seed'])
    model = build_model(config.net, config.dataset, 10, config.width).to(device)
    initialization_hash = state_hash(model)
    sampler = ReplaySampler(len(train))
    loader = DataLoader(train,batch_size=128,sampler=sampler,num_workers=4,
        pin_memory=True,persistent_workers=True)
    valid_loader = make_loader(valid,256,shuffle=False,workers=4)
    optimizer, scheduler = build_optimizer(model,config)
    defense_generator = torch.Generator(device=device).manual_seed(case['effective_victim_seed']+9_000_000)
    checkpoint_path = directory/'checkpoint.pt'
    epoch, history, total, batches, elapsed = 0, [], {}, 0, 0.
    last_metrics, resumed = None, checkpoint_path.exists()
    if resumed:
        checkpoint = torch.load(checkpoint_path,map_location='cpu',weights_only=False)
        assert checkpoint['identity'] == identity and checkpoint['initialization_hash'] == initialization_hash
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer']);scheduler.load_state_dict(checkpoint['scheduler'])
        epoch, history, total, batches, elapsed = (checkpoint[k] for k in ('epoch','history','total','batches','elapsed'))
        sampler.order,sampler.offset = checkpoint['order'],checkpoint['offset']
        random.setstate(checkpoint['python_rng']);np.random.set_state(checkpoint['numpy_rng'])
        torch.set_rng_state(checkpoint['cpu_rng']);torch.cuda.set_rng_state(checkpoint['cuda_rng'])
        defense_generator.set_state(checkpoint['defense_rng'])
        last_metrics=checkpoint['last_metrics']
        del checkpoint
    training_started,last_saved = time.monotonic(),time.monotonic()

    def checkpoint(destination=checkpoint_path):
        save(destination,dict(identity=identity,initialization_hash=initialization_hash,
            model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
            epoch=epoch,history=history,total=total,batches=batches,order=sampler.order,offset=sampler.offset,
            elapsed=elapsed+time.monotonic()-training_started,last_metrics=last_metrics,
            python_rng=random.getstate(),numpy_rng=np.random.get_state(),cpu_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(),defense_rng=defense_generator.get_state()))

    def target_metrics():
        stats=check_targets(model,target,intended,true)
        return dict(attack_success=stats['adv_acc'],target_correct=stats['orig_acc'],
                    intended_loss=stats['adv_loss'])

    print(json.dumps(dict(event='training_started',case_id=args.case,epoch=epoch,
        offset=sampler.offset,seed=case['victim_seed'],initialization_hash=initialization_hash)),flush=True)
    try:
        while epoch < 60:
            iterator = resumed_iterator(loader,sampler) if resumed else iter(loader)
            resumed=False
            model.train()
            for inputs,labels,indices in iterator:
                if stopping[0] or time.monotonic()>deadline:
                    checkpoint();status(phase='checkpointed',epoch=epoch+1,processed=sampler.offset)
                    return 75
                model.train();optimizer.zero_grad(set_to_none=True)
                inputs,labels=inputs.to(device,non_blocking=True),labels.to(device,non_blocking=True)
                inputs=augment(inject_poison(inputs,indices,poison,lookup,device))
                _,metrics=bilevel_backward(model,inputs,labels,1e-7,radius=16.,steps=3,
                    step_size=32/3,chunk_size=4,dm=dm,ds=ds,generator=defense_generator,
                    regularizer_samples=8,gradient_scope='last-weight',gradient_diagnostics=True)
                if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()):
                    raise FloatingPointError('Nonfinite combined training gradient.')
                values={key:float(value) for key,value in metrics.items()}
                if not all(math.isfinite(value) for value in values.values()):
                    raise FloatingPointError('Nonfinite training objective or gradient diagnostics.')
                optimizer.step()
                if not all(torch.isfinite(value).all() for value in model.state_dict().values()):
                    raise FloatingPointError('Nonfinite parameter or BatchNorm state after update.')
                sampler.offset+=len(labels);batches+=1
                for key in ('classification','regularizer','loss'):
                    total[key]=total.get(key,0.)+values[key]*len(labels)
                last_metrics=dict(**values,lambda_effective=1e-7,
                                  weighted_regularizer=1e-7*values['regularizer'])
                status(phase='training',epoch=epoch+1,processed=sampler.offset,
                    metrics=last_metrics,train_seconds=elapsed+time.monotonic()-training_started)
                if batches==1 or batches%20==0:
                    print(json.dumps(dict(event='batch',epoch=epoch+1,processed=sampler.offset,
                        **last_metrics)),flush=True)
                if time.monotonic()-last_saved>=120:
                    checkpoint();last_saved=time.monotonic()
            assert sampler.offset==len(train)
            epoch+=1;scheduler.step()
            row=dict(epoch=epoch,**{k:v/len(train) for k,v in total.items()},
                target=target_metrics(),next_lr=optimizer.param_groups[0]['lr'])
            history.append(row)
            print(json.dumps(dict(event='epoch',**row)),flush=True)
            sampler.next_epoch();total={};batches=0
            checkpoint();last_saved=time.monotonic()
        accuracy=evaluate_accuracy(model,valid_loader,device,exclude={target_id})
        final_target=target_metrics()
        save(directory/'victim.pt',{k:v.detach().cpu() for k,v in model.state_dict().items()})
        record=dict(status='complete',identity=identity,case=case,epochs=60,
            poison_sha256=case['poison_sha256'],initialization_hash=initialization_hash,
            lambda_weight=1e-7,gradient_scope='last-weight',validation_accuracy=accuracy,
            validation_images=3924,target=final_target,history=history,
            baseline_attack_success=case['baseline_attack_success'],
            baseline_validation_accuracy=case['baseline_validation_accuracy'],
            validation_change_pp=100*(accuracy-case['baseline_validation_accuracy']),
            train_seconds=elapsed+time.monotonic()-training_started)
        write_json(result_path,record)
        status(phase='complete',epoch=60,validation_accuracy=accuracy,**final_target)
        print(json.dumps(dict(event='complete',case_id=args.case,validation_accuracy=accuracy,
            baseline_validation_accuracy=case['baseline_validation_accuracy'],**final_target)),flush=True)
        return 0
    except FloatingPointError as error:
        checkpoint(directory/'numerical-failure.pt')
        record=dict(status='numerical_failure',identity=identity,case=case,epoch=epoch+1,
            processed=sampler.offset,error=str(error),last_metrics=last_metrics,history=history,
            target=None,validation_accuracy=None,lambda_weight=1e-7,
            baseline_attack_success=case['baseline_attack_success'],
            baseline_validation_accuracy=case['baseline_validation_accuracy'])
        write_json(result_path,record)
        status(phase='numerical_failure',epoch=epoch+1,error=str(error))
        print(json.dumps(record),flush=True)
        return 0
    except Exception as error:
        status(phase='failed',epoch=epoch+1,error=str(error),traceback=traceback.format_exc())
        raise


if __name__=='__main__':
    sys.exit(main())
