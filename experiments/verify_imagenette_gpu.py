"""Real-image GPU check of the declared model, attack and last-weight defense."""
import argparse
import json
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.run_imagenette_warmup import (
    ImagenetteExperiment, BrewingVictim, global_norm, lambda_at)
from experiments.compare_defenses import write_json
from forest.victims.bilevel import bilevel_backward
from forest.victims.bounded_sgd import BoundedSGD
from forest.witchcoven.witch_matching import WitchGradientMatching
import forest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--target-index', type=int, required=True)
    args = parser.parse_args(); args.slice_seconds=6600
    protocol = json.loads(Path('experiments/protocols/imagenette-two-targets-warmup.json').read_text())
    worker = ImagenetteExperiment(args, protocol)
    assert callable(worker.train) and callable(worker.brew)
    model = worker.model(18001)
    canonical, labels = worker.batch(torch.arange(4))
    inputs = worker.augment(canonical, torch.rand(4, 41, generator=torch.Generator().manual_seed(71)))
    records = []
    for condition in ('standard', 'gc', 'capped-gc', 'warmup-gc'):
        model = worker.model(18001)
        optimizer = (BoundedSGD(model.parameters(), lr=.05, momentum=.9, nesterov=True,
            weight_decay=.0005, max_update_norm=.1) if condition=='capped-gc' else
            torch.optim.SGD(model.parameters(), lr=.05, momentum=.9, nesterov=True, weight_decay=.0005))
        started=time.monotonic()
        model.train(); optimizer.zero_grad(set_to_none=True)
        weight=lambda_at(condition, 35 if condition=='warmup-gc' else 1)
        if weight:
            _, metrics = bilevel_backward(model, inputs, labels, weight, radius=16, steps=3,
                step_size=32/3, chunk_size=2, dm=worker.dm, ds=worker.ds,
                generator=torch.Generator(device='cuda').manual_seed(72),
                regularizer_samples=2, gradient_scope='last-weight', gradient_diagnostics=True)
        else:
            loss=F.cross_entropy(model(inputs), labels); loss.backward()
            metrics=dict(classification=float(loss.detach()))
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        optimizer.step()
        assert all(torch.isfinite(t).all() for t in model.state_dict().values())
        if condition=='capped-gc':
            assert optimizer.last_step_metrics['update_applied_norm'] <= .1
        records.append(dict(condition=condition, seconds=time.monotonic()-started,
            metrics={k:float(v) for k,v in metrics.items()}))
        del model, optimizer
    # Exercise the original full-network attack closure and its pixel gradient.
    model=worker.model(314159); model.eval()
    victim=BrewingVictim(model)
    target=inputs[:1].detach()
    intended=torch.tensor([worker.case['intended_label']],device='cuda')
    target_grad,target_norm=victim.gradient(target,intended)
    assert len(target_grad)==len(list(model.parameters()))
    delta=torch.zeros_like(canonical[:2],requires_grad=True)
    witch=WitchGradientMatching(forest.options().parse_args([]),dict(device=torch.device('cuda'),dtype=torch.float32))
    augmented=worker.augment(canonical[:2]+delta, torch.rand(2,41,generator=torch.Generator().manual_seed(73)))
    closure=witch._define_objective(augmented,labels[:2],target,intended,labels[:1])
    score,_=victim.compute(closure,target_grad,None,target_norm)
    assert torch.isfinite(score) and delta.grad is not None and torch.isfinite(delta.grad).all()
    # An isolated penalty reaches the backbone, rather than freezing it.
    model.zero_grad(set_to_none=True)
    from forest.victims.bilevel import gradient_penalties
    perturbation=torch.full_like(inputs[:1],1/255)
    penalty=gradient_penalties(model,inputs[:1],labels[:1],perturbation,worker.dm,worker.ds,'last-weight').mean()
    penalty.backward()
    assert model.conv1.weight.grad is not None and global_norm([model.conv1.weight.grad]) > 0
    report=dict(status='passed', gpu=torch.cuda.get_device_name(), target=worker.case,
        conditions=records, attack_gradient_tensors=len(target_grad),
        penalty_backbone_gradient_norm=global_norm([model.conv1.weight.grad]),
        interpretation='Small real-image execution check; no attack/accuracy conclusion and no experiment checkpoints reused.')
    write_json(Path(args.output)/'preflight.json',report)
    print(json.dumps(dict(event='preflight_passed',gpu=report['gpu'])),flush=True)


if __name__=='__main__':
    main()
