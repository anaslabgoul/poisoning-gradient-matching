"""Validate the user's exact 128-image training and brewing batch on GPU."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import forest
from experiments.compare_defenses import write_json
from experiments.run_imagenette_budget5 import (Budget5Experiment,attack_options,make_optimizer,validate_protocol)
from experiments.run_imagenette_warmup import CanonicalDataset,BrewingVictim,ObservedWitch,MEAN,STD


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--target-index',required=True,type=int)
    parser.add_argument('--protocol',default='experiments/protocols/imagenette-budget5-user-settings.json')
    args=parser.parse_args(); args.slice_seconds=6600.
    protocol=json.loads(Path(args.protocol).read_text())
    validate_protocol(protocol)
    worker=Budget5Experiment(args,protocol)
    assert len(worker.case['poison_ids'])==474
    model=worker.model(18001)
    optimizer,scheduler=make_optimizer(model)
    ids=torch.arange(128)
    images,labels=worker.batch(ids)
    augmented=worker.augment(images,torch.rand(128,41,generator=torch.Generator().manual_seed(71)))
    model.train(); optimizer.zero_grad(set_to_none=True)
    loss=F.cross_entropy(model(augmented),labels); loss.backward(); optimizer.step()
    assert all(torch.isfinite(v).all() for v in model.state_dict().values())
    del model,optimizer,images,augmented,loss
    torch.cuda.empty_cache()
    model=worker.model(314159); model.eval()
    victim=BrewingVictim(model)
    dataset=CanonicalDataset(worker.train_images,worker.labels)
    ids=worker.case['poison_ids'][:128]
    index=worker.case['target_id']
    target=torch.from_numpy(np.array(worker.valid[index],copy=True)).float()/255
    target=(target-torch.tensor(MEAN)[:,None,None])/torch.tensor(STD)[:,None,None]
    options=attack_options()
    kettle=SimpleNamespace(args=options,trainset=dataset,dm=worker.dm,ds=worker.ds,
        poison_ids=torch.tensor(ids),poisonset=torch.utils.data.Subset(dataset,ids),
        targetset=[(target,worker.case['true_label'],index)],
        poison_setup=dict(intended_class=[worker.case['intended_label']]),
        poison_lookup={image_id:i for i,image_id in enumerate(ids)},augment=worker.augment)
    kettle.initialize_poison=lambda initializer=None: forest.Kettle.initialize_poison(kettle,initializer)
    witch=ObservedWitch(options,dict(device=torch.device('cuda'),dtype=torch.float32,non_blocking=True))
    witch.owner,witch.poison_batches,witch.observed_batches,witch.restart=worker,1,0,0
    witch._initialize_brew(victim,kettle)
    assert witch.tau0==.025 and options.ensemble==1
    assert len(witch.target_grad)==len(list(model.parameters()))
    delta=kettle.initialize_poison(); delta.grad=torch.zeros_like(delta)
    bounds=torch.zeros_like(delta)
    images,labels=worker.batch(torch.tensor(ids))
    torch.cuda.reset_peak_memory_stats()
    score,_=witch._batched_step(delta,bounds,(images,labels,torch.tensor(ids)),victim,kettle)
    assert torch.isfinite(delta.grad).all() and float(delta.grad.abs().sum())>0
    optimizer=torch.optim.Adam([delta],lr=witch.tau0)
    delta.grad.sign_(); optimizer.step()
    with torch.no_grad():
        ds,dm=worker.ds.cpu(),worker.dm.cpu()
        delta.copy_(torch.maximum(torch.minimum(delta,16/ds/255),-16/ds/255))
        delta.copy_(torch.maximum(torch.minimum(delta,(1-dm)/ds-bounds),-dm/ds-bounds))
    maximum=float((delta*ds).abs().max())
    assert maximum<=16/255+1e-6
    report=dict(status='passed',gpu=torch.cuda.get_device_name(),pretrained=False,
        train_batch=128,poison_batch=128,production_poison_count=474,ensemble=1,tau=.1,
        effective_poison_adam_lr=witch.tau0,attack_gradient_tensors=len(witch.target_grad),
        finite_pixel_gradient=True,pixel_linf=maximum,peak_gpu_bytes=torch.cuda.max_memory_allocated(),
        matching_loss=score,interpretation='Full 128-image execution check only; both production models train fresh under the frozen user protocol.')
    write_json(worker.out/'preflight.json',report)
    print(json.dumps(dict(event='budget5_preflight_passed',**report)),flush=True)


if __name__=='__main__': main()
