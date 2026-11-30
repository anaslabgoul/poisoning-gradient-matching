"""Inference/gradient-only audit of fixed Imagenette poisons; no optimization."""
import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.run_imagenette_warmup import CropAugment, MEAN, STD
from experiments.compare_defenses import seed_all, target_confidence, write_json


def cosine(first, second):
    dot=torch.stack([(a.double()*b.double()).sum() for a,b in zip(first,second)]).sum()
    a=torch.stack([v.double().square().sum() for v in first]).sum()
    b=torch.stack([v.double().square().sum() for v in second]).sum()
    return float(dot/(a*b).sqrt()), float(a.sqrt()), float(b.sqrt())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--target-index',type=int,required=True)
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=True
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    root=Path('/Data/anas-imagenette-20261125')
    output=root/('target-'+str(args.target_index))
    manifest=json.loads((output/'manifest.json').read_text())
    case=manifest['cases'][args.target_index]
    train=np.load(root/'data/cache/train-uint8.npy',mmap_mode='r')
    valid=np.load(root/'data/cache/val-uint8.npy',mmap_mode='r')
    poison=torch.load(output/'poisons/poison.pt',map_location='cpu',weights_only=True)
    assert poison['case']==case
    delta=poison['delta'].cuda()
    dm=torch.tensor(MEAN,device='cuda')[None,:,None,None]
    ds=torch.tensor(STD,device='cuda')[None,:,None,None]
    x=torch.from_numpy(np.array(train[case['poison_ids']],copy=True)).cuda().float()/255
    x=(x-dm)/ds
    target=torch.from_numpy(np.array(valid[case['target_id']:case['target_id']+1],copy=True)).cuda().float()/255
    target=(target-dm)/ds
    labels=torch.full((len(x),),case['intended_label'],device='cuda',dtype=torch.long)
    intended=torch.tensor([case['intended_label']],device='cuda')
    pixels=(x+delta)*ds+dm
    checks=dict(poison_count=len(x), pixel_linf=float((delta*ds).abs().max()),
        perturbed_pixel_min=float(pixels.min()),perturbed_pixel_max=float(pixels.max()),
        fraction_nonzero=float((delta!=0).float().mean()),
        unchanged_labels=True, full_network_gradients=True)
    assert checks['pixel_linf'] <= 16/255+1e-6
    assert checks['perturbed_pixel_min'] >= -1e-5 and checks['perturbed_pixel_max'] <= 1+1e-5
    transform=CropAugment()
    records=[]
    started=time.monotonic()
    for stage in ('initialization','surrogate','standard'):
        seed_all(18001 if stage=='initialization' else 314159)
        model=torchvision.models.resnet18(weights=None,num_classes=10).cuda().eval()
        if stage!='initialization':
            model.load_state_dict(torch.load(output/'models'/(stage+'.pt'),map_location='cuda',weights_only=True))
        with torch.no_grad():
            prediction=target_confidence(model(target)[0],case['true_label'],case['intended_label'])
        target_grad=torch.autograd.grad(F.cross_entropy(model(target),intended),tuple(model.parameters()))
        observations=[]
        for seed in (713,714,715,716):
            draws=torch.rand(len(x),41,generator=torch.Generator().manual_seed(seed))
            # Exactly the same crops for zero-delta and saved-poison comparisons.
            for poisoned in (False,True):
                scores=[]; summed=None
                for start in range(0,len(x),64):
                    end=min(start+64,len(x))
                    data=x[start:end]+delta[start:end] if poisoned else x[start:end]
                    augmented=transform(data,draws[start:end])
                    gradient=torch.autograd.grad(F.cross_entropy(model(augmented),labels[start:end]),tuple(model.parameters()))
                    scores.append(cosine(gradient,target_grad)[0])
                    if summed is None:
                        summed=[g.detach()*(end-start)/len(x) for g in gradient]
                    else:
                        for accumulator,g in zip(summed,gradient):
                            accumulator.add_(g.detach(),alpha=(end-start)/len(x))
                full,target_poison_norm,target_norm=cosine(summed,target_grad)
                observations.append(dict(augmentation_seed=seed,poisoned=poisoned,
                    mean_minibatch_cosine=sum(scores)/len(scores), full_poison_cosine=full,
                    poison_gradient_norm=target_poison_norm,target_gradient_norm=target_norm))
        records.append(dict(model=stage,target=prediction,observations=observations))
        del model,target_grad
        torch.cuda.empty_cache()
    logs=output/'scheduler'/('training-'+('355' if args.target_index==0 else '356')+'.log')
    restart_scores=[]
    early_losses=[]
    for line in logs.read_text().splitlines():
        if line.startswith('{'):
            try:
                row=json.loads(line)
            except ValueError:
                continue
            if row.get('event')=='poison_restart_complete':
                restart_scores.append(row)
        elif line.startswith('Iteration 0:') or line.startswith('Iteration 249:'):
            early_losses.append(line)
    report=dict(target=case['resolved_path'], true_label=case['true_name'],
        intended_label=case['intended_name'],checks=checks,models=records,
        restart_scores=restart_scores,initial_final_logged_losses=early_losses,
        seconds=time.monotonic()-started,
        limitations='Gradient-only observations at initialization and final checkpoints, not a replay of the victim training trajectory or a matched clean-data control. No model or poison optimization performed.')
    write_json(output/'diagnostics/attack-transfer.json',report)
    for row in records:
        for state in (False,True):
            selected=[o for o in row['observations'] if o['poisoned']==state]
            print(json.dumps(dict(model=row['model'],poisoned=state,
                mean_minibatch_cosine=sum(o['mean_minibatch_cosine'] for o in selected)/len(selected),
                mean_full_poison_cosine=sum(o['full_poison_cosine'] for o in selected)/len(selected))),flush=True)
    print(json.dumps(dict(checks=checks,restarts=restart_scores,initial_final_losses=early_losses)),flush=True)


if __name__=='__main__':
    main()
