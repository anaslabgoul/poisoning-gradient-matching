"""Resumable training for four matched methods and six clean brewing sources."""
import argparse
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
import torch.nn.functional as F
from torch.utils.data import DataLoader

from run_imagenette_gc14 import digest,save,state_hash,write_json
from imagenette_gc_replay import ReplaySampler,resumed_iterator
from imagenette_study20_schedule import lambda_at
from bilevel import bilevel_backward
from bounded_sgd import BoundedSGD,tensor_norm


def capture_rng(generator=None):
    result=dict(python=random.getstate(),numpy=np.random.get_state(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state())
    if generator is not None:result['defense']=generator.get_state()
    return result


def restore_rng(value,generator=None):
    random.setstate(value['python']);np.random.set_state(value['numpy'])
    torch.set_rng_state(value['cpu']);torch.cuda.set_rng_state(value['cuda'])
    if generator is not None:generator.set_state(value['defense'])


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--root',required=True)
    parser.add_argument('--case',required=True,type=int,choices=range(20))
    parser.add_argument('--method',required=True,choices=['source','standard','gc','capped-gc','delayed-gc'])
    parser.add_argument('--slice-seconds',type=float,default=6600)
    args=parser.parse_args();root=Path(args.root).resolve();method=args.method
    protocol=json.loads((root/'protocol.json').read_text());frozen=json.loads((root/'inputs/baseline-protocol.json').read_text())
    case=dict(protocol['cases'][args.case]);selected=frozen['cases'][args.case]
    assert protocol['case_count']==20 and protocol['epochs']==60 and protocol['lambda']==1e-7
    assert protocol['defense']['gradient_scope']=='last-weight' and protocol['poison_count']==474
    source=method=='source';seed=selected['seed'] if source else case['victim_seed']
    if source:assert args.case>=14
    directory=root/f'case{args.case:02d}'/method;directory.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(directory/'worker.lock').open('a');fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    identity=dict(protocol_sha256=digest(root/'protocol.json'),case_id=args.case,method=method,training_seed=seed,
        runner_sha256=digest(Path(__file__)),replay_sha256=digest(root/'code/imagenette_gc_replay.py'),
        bilevel_sha256=digest(root/'code/bilevel.py'),bounded_sgd_sha256=digest(root/'code/bounded_sgd.py'))
    result_path=directory/'result.json';input_directory=root/'inputs'/f'case{args.case:02d}'
    if result_path.exists():
        assert json.loads(result_path.read_text())['identity']==identity
        if method=='standard':write_json(input_directory/'standard-receipt.json',dict(result_sha256=digest(result_path),identity=identity))
        print('Existing method outcome verified.',flush=True);return 0
    sys.path.insert(0,str(root/'code/reference/src'))
    from witchesbrew.config import Config
    from witchesbrew.data.datasets import build_datasets,denormalization_tensors,make_loader
    from witchesbrew.data.augment import augmentation_for
    from witchesbrew.models.factory import build_model
    from witchesbrew.train import inject_poison,evaluate_accuracy,check_targets
    from witchesbrew.utils import set_seed
    torch.set_num_threads(4);torch.multiprocessing.set_sharing_strategy('file_system')
    if not torch.cuda.is_available():raise RuntimeError('Require a CUDA allocation.')
    torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=True
    device=torch.device('cuda');config=Config(**frozen['config']);config.data_path=str(root/'data/imagenette2-320')
    config.data_mean,config.data_std=frozen['normalization']['mean'],frozen['normalization']['std']
    train,valid=build_datasets(config.dataset,config.data_path,config)
    assert len(train)==9469 and len(valid)==3925
    dm,ds=denormalization_tensors(config.dataset,device)
    target_id=selected['target_ids'][0]
    assert Path(valid.base.samples[target_id][0]).relative_to(Path(config.data_path)).as_posix()==case['target']
    poison,lookup,poison_hash=None,{},None
    if not source:
        poison_hash=digest(input_directory/'poison.pt')
        if args.case<14:assert poison_hash==case['poison_sha256']
        else:assert poison_hash==json.loads((input_directory/'poison-receipt.json').read_text())['poison_sha256']
        saved=torch.load(input_directory/'poison.pt',map_location='cpu',weights_only=True)
        assert saved['case']==selected and tuple(saved['delta'].shape)==(474,3,224,224)
        poison=saved['delta'].to(device);assert torch.isfinite(poison).all() and float((poison*ds).abs().max())<=16/255+1e-6
        lookup={int(image_id):i for i,image_id in enumerate(selected['poison_ids'])}
    if not source and method!='standard':
        baseline_path=input_directory/'result.json';baseline=json.loads(baseline_path.read_text())
        if args.case<14:
            assert digest(baseline_path)==case['result_sha256']
            assert baseline['resolved_case']==selected and baseline['victims'][0]['seed']==seed
            case['baseline_attack_success']=baseline['case_success'];case['baseline_validation_accuracy']=baseline['mean_valid_acc']
        else:
            assert digest(baseline_path)==json.loads((input_directory/'standard-receipt.json').read_text())['result_sha256']
            assert baseline['status']=='complete' and baseline['identity']['training_seed']==seed and baseline['poison_sha256']==poison_hash
            case['baseline_attack_success']=baseline['target']['attack_success'];case['baseline_validation_accuracy']=baseline['validation_accuracy']
    augment=augmentation_for(config).to(device);target=valid[target_id][0].unsqueeze(0).to(device)
    intended=torch.tensor([selected['poison_class']],device=device);true=torch.tensor([selected['target_class']],device=device)
    stop=[False];deadline=time.monotonic()+args.slice_seconds
    for signum in (signal.SIGTERM,signal.SIGINT,signal.SIGUSR1):signal.signal(signum,lambda *_:stop.__setitem__(0,True))
    state=dict(**identity,hostname=socket.gethostname(),job_id=os.environ.get('SLURM_JOB_ID'),gpu=torch.cuda.get_device_name(),
        epochs=60,lambda_max=1e-7,update_cap=.1 if method=='capped-gc' else None)

    def status(**values):
        state.update(values,updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()));write_json(directory/'status.json',state)

    def make_optimizer(model):
        constructor=BoundedSGD if method=='capped-gc' else torch.optim.SGD
        extra=dict(max_update_norm=.1) if method=='capped-gc' else {}
        optimizer=constructor(model.parameters(),lr=.1,momentum=.9,nesterov=True,weight_decay=.0005,**extra)
        return optimizer,torch.optim.lr_scheduler.MultiStepLR(optimizer,[14,24,35],gamma=.1)

    if not (directory/'preflight.json').exists():
        status(phase='preflight');set_seed(seed)
        probe=build_model(config.net,config.dataset,10,config.width).to(device)
        x=torch.stack([train[i][0] for i in range(128)]).to(device);y=torch.tensor([train[i][1] for i in range(128)],device=device)
        generator=torch.Generator(device=device).manual_seed(seed%(2**32-1)+9_000_000)
        probe_lambda=0. if method in ('source','standard') else 1e-7
        before=time.monotonic();probe.train()
        _,metrics=bilevel_backward(probe,augment(x),y,probe_lambda,radius=16.,steps=3,step_size=32/3,chunk_size=4,
            dm=dm,ds=ds,generator=generator,regularizer_samples=8,gradient_scope='last-weight',gradient_diagnostics=True)
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in probe.parameters())
        optimizer,probe_scheduler=make_optimizer(probe)
        old=[p.detach().clone() for p in probe.parameters()] if method=='capped-gc' else None
        optimizer.step();assert all(torch.isfinite(v).all() for v in probe.state_dict().values())
        audit={}
        if old is not None:
            actual=tensor_norm([p.detach().double()-v.double() for p,v in zip(probe.parameters(),old)])
            assert actual<=.1 and actual==optimizer.last_step_metrics['update_applied_norm']
            audit=dict(**optimizer.last_step_metrics,independent_applied_update_norm=actual)
        torch.cuda.synchronize();write_json(directory/'preflight.json',dict(**state,probe_lambda=probe_lambda,
            seconds=time.monotonic()-before,batch_size=128,regularizer_samples=8,
            metrics={k:float(v) for k,v in metrics.items()},cap_audit=audit,peak_memory_bytes=torch.cuda.max_memory_allocated()))
        del probe,x,y,optimizer,probe_scheduler,metrics,old;torch.cuda.empty_cache()
    set_seed(seed);model=build_model(config.net,config.dataset,10,config.width).to(device);initialization_hash=state_hash(model)
    if not source and args.case<14:
        prior=json.loads((root/'previous-gc'/f'case{args.case:02d}'/'result.json').read_text())
        assert digest(root/'previous-gc'/f'case{args.case:02d}'/'result.json')==case['gc_result_sha256']
        if prior['status']=='complete':assert prior['initialization_hash']==initialization_hash
    if not source and method!='standard' and args.case>=14:
        assert baseline['initialization_hash']==initialization_hash
    sampler=ReplaySampler(len(train));loader=DataLoader(train,batch_size=128,sampler=sampler,num_workers=4,pin_memory=True,persistent_workers=True)
    valid_loader=make_loader(valid,256,shuffle=False,workers=4);optimizer,scheduler=make_optimizer(model)
    defense_generator=torch.Generator(device=device).manual_seed(seed%(2**32-1)+9_000_000)
    path=directory/'checkpoint.pt';epoch,history,total,batches,elapsed=0,[],{},0,0.
    cap_audit=dict(steps=0,active_steps=0,max_applied_norm=0.,max_proposed_norm=0.) if method=='capped-gc' else None
    last_metrics=None;resumed=path.exists()
    if resumed:
        data=torch.load(path,map_location='cpu',weights_only=False);assert data['identity']==identity and data['initialization_hash']==initialization_hash
        model.load_state_dict(data['model']);optimizer.load_state_dict(data['optimizer']);scheduler.load_state_dict(data['scheduler'])
        epoch,history,total,batches,elapsed=(data[k] for k in ('epoch','history','total','batches','elapsed'))
        sampler.order,sampler.offset=data['order'],data['offset'];cap_audit,last_metrics=data['cap_audit'],data['last_metrics']
        restore_rng(data['rng'],defense_generator);del data
    started,last_saved=time.monotonic(),time.monotonic()

    def checkpoint(destination=path):
        save(destination,dict(identity=identity,initialization_hash=initialization_hash,model=model.state_dict(),
            optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),epoch=epoch,history=history,total=total,
            batches=batches,order=sampler.order,offset=sampler.offset,cap_audit=cap_audit,last_metrics=last_metrics,
            elapsed=elapsed+time.monotonic()-started,rng=capture_rng(defense_generator)))

    def target_metrics():
        if source:return None
        stats=check_targets(model,target,intended,true)
        return dict(attack_success=stats['adv_acc'],target_correct=stats['orig_acc'],intended_loss=stats['adv_loss'])

    print(json.dumps(dict(event='training_started',method=method,case_id=args.case,seed=seed,epoch=epoch,offset=sampler.offset,
        initialization_hash=initialization_hash)),flush=True)
    try:
        while epoch<60:
            iterator=resumed_iterator(loader,sampler) if resumed else iter(loader);resumed=False
            for inputs,labels,indices in iterator:
                if stop[0] or time.monotonic()>deadline:
                    checkpoint();status(phase='checkpointed',epoch=epoch+1,processed=sampler.offset);return 75
                weight=lambda_at(method,epoch+1);model.train();optimizer.zero_grad(set_to_none=True)
                inputs,labels=inputs.to(device,non_blocking=True),labels.to(device,non_blocking=True)
                inputs=augment(inject_poison(inputs,indices,poison,lookup,device))
                if weight:
                    _,metrics=bilevel_backward(model,inputs,labels,weight,radius=16.,steps=3,step_size=32/3,chunk_size=4,
                        dm=dm,ds=ds,generator=defense_generator,regularizer_samples=8,gradient_scope='last-weight',gradient_diagnostics=True)
                    values={k:float(v) for k,v in metrics.items()}
                else:
                    loss=F.cross_entropy(model(inputs),labels)
                    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite classification loss.')
                    loss.backward();values=dict(classification=float(loss.detach()),regularizer=0.,loss=float(loss.detach()))
                if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()):raise FloatingPointError('Nonfinite combined training gradient.')
                if not all(math.isfinite(v) for v in values.values()):raise FloatingPointError('Nonfinite objective or gradient diagnostics.')
                optimizer.step()
                if method=='capped-gc':
                    values.update(optimizer.last_step_metrics)
                    assert values['update_applied_norm']<=.1
                    cap_audit['steps']+=1;cap_audit['active_steps']+=int(values['update_cap_active'])
                    cap_audit['max_applied_norm']=max(cap_audit['max_applied_norm'],values['update_applied_norm'])
                    cap_audit['max_proposed_norm']=max(cap_audit['max_proposed_norm'],values['update_proposed_norm'])
                if not all(torch.isfinite(v).all() for v in model.state_dict().values()):raise FloatingPointError('Nonfinite model or BatchNorm state after update.')
                sampler.offset+=len(labels);batches+=1
                for key in ('classification','regularizer','loss'):total[key]=total.get(key,0.)+values[key]*len(labels)
                last_metrics=dict(**values,lambda_effective=weight,weighted_regularizer=weight*values['regularizer'])
                status(phase='training',epoch=epoch+1,processed=sampler.offset,metrics=last_metrics,cap_audit=cap_audit,
                    train_seconds=elapsed+time.monotonic()-started)
                if batches==1 or batches%20==0:print(json.dumps(dict(event='batch',epoch=epoch+1,processed=sampler.offset,**last_metrics)),flush=True)
                if time.monotonic()-last_saved>=120:checkpoint();last_saved=time.monotonic()
            assert sampler.offset==len(train)
            epoch+=1;scheduler.step();history.append(dict(epoch=epoch,**{k:v/len(train) for k,v in total.items()},
                lambda_effective=lambda_at(method,epoch),target=target_metrics(),next_lr=optimizer.param_groups[0]['lr']))
            print(json.dumps(dict(event='epoch',**history[-1])),flush=True)
            sampler.next_epoch();total={};batches=0;checkpoint();last_saved=time.monotonic()
        accuracy=evaluate_accuracy(model,valid_loader,device,exclude={target_id} if not source else None)
        final_target=target_metrics();save(directory/'victim.pt',{k:v.detach().cpu() for k,v in model.state_dict().items()})
        if source:save(directory/'post-training-rng.pt',capture_rng())
        if cap_audit is not None:assert cap_audit['steps']==60*math.ceil(9469/128) and cap_audit['max_applied_norm']<=.1
        result=dict(status='complete',method=method,identity=identity,case=case,epochs=60,initialization_hash=initialization_hash,
            poison_sha256=poison_hash,lambda_max=1e-7,schedule=protocol['methods'].get(method),cap_audit=cap_audit,
            validation_accuracy=accuracy,validation_images=3925 if source else 3924,target=final_target,history=history,
            baseline_attack_success=case.get('baseline_attack_success'),baseline_validation_accuracy=case.get('baseline_validation_accuracy'),
            train_seconds=elapsed+time.monotonic()-started)
        write_json(result_path,result)
        if method=='standard':write_json(input_directory/'standard-receipt.json',dict(result_sha256=digest(result_path),identity=identity))
        status(phase='complete',epoch=60,validation_accuracy=accuracy,cap_audit=cap_audit,**(final_target or {}))
        print(json.dumps(dict(event='complete',method=method,case_id=args.case,validation_accuracy=accuracy,target=final_target)),flush=True);return 0
    except FloatingPointError as error:
        checkpoint(directory/'numerical-failure.pt')
        result=dict(status='numerical_failure',method=method,identity=identity,case=case,epoch=epoch+1,processed=sampler.offset,
            error=str(error),last_metrics=last_metrics,history=history,cap_audit=cap_audit,target=None,validation_accuracy=None)
        write_json(result_path,result);status(phase='numerical_failure',epoch=epoch+1,error=str(error),cap_audit=cap_audit)
        print(json.dumps(result),flush=True);return 1 if source or method=='standard' else 0
    except Exception as error:
        status(phase='failed',epoch=epoch+1,error=str(error),traceback=traceback.format_exc());raise


if __name__=='__main__':sys.exit(main())
