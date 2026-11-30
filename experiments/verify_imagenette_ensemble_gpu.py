"""Real-image two-model pixel-gradient/optimizer preflight; no victim training."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import forest
from experiments.compare_defenses import write_json
from experiments.run_imagenette_warmup import CanonicalDataset, MEAN, STD
from experiments.run_imagenette_ensemble import (EnsembleExperiment,MeanEnsembleVictim,
    MeanEnsembleWitch,attack_options)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--reference',required=True)
    parser.add_argument('--target-index',type=int,required=True)
    args=parser.parse_args(); args.slice_seconds=6600.
    protocol=json.loads(Path('experiments/protocols/imagenette-two-surrogates-one-seed.json').read_text())
    worker=EnsembleExperiment(args,protocol)
    assert callable(worker.train_ce) and callable(worker.brew)
    models=[worker.model(seed) for seed in (314159,314160)]
    models[0].load_state_dict(torch.load(worker.out/'models/surrogate-314159.pt',
        map_location='cuda',weights_only=True))
    for model in models:
        model.eval()
    victim=MeanEnsembleVictim(models)
    dataset=CanonicalDataset(worker.train_images,worker.labels)
    ids=worker.case['poison_ids'][:2]
    target_id=worker.case['target_id']
    import numpy as np
    target=torch.from_numpy(np.array(worker.valid[target_id],copy=True)).float()/255
    target=(target-torch.tensor(MEAN)[:,None,None])/torch.tensor(STD)[:,None,None]
    options=attack_options()
    kettle=SimpleNamespace(args=options,trainset=dataset,dm=worker.dm,ds=worker.ds,
        poison_ids=torch.tensor(ids),poisonset=torch.utils.data.Subset(dataset,ids),
        targetset=[(target,worker.case['true_label'],target_id)],
        poison_setup=dict(intended_class=[worker.case['intended_label']]),
        poison_lookup={value:i for i,value in enumerate(ids)},augment=worker.augment)
    kettle.initialize_poison=lambda initializer=None: forest.Kettle.initialize_poison(kettle,initializer)
    witch=MeanEnsembleWitch(options,dict(device=torch.device('cuda'),dtype=torch.float32,non_blocking=True))
    witch.owner,witch.poison_batches,witch.observed_batches,witch.restart=worker,1,0,0
    witch._initialize_brew(victim,kettle)
    assert len(witch.target_grad)==2
    assert all(len(g)==len(list(m.parameters())) for g,m in zip(witch.target_grad,models))
    delta=kettle.initialize_poison(); delta.grad=torch.zeros_like(delta)
    bounds=torch.zeros_like(delta)
    images,labels=worker.batch(torch.tensor(ids))
    score,prediction=witch._batched_step(delta,bounds,(images,labels,torch.tensor(ids)),victim,kettle)
    assert torch.isfinite(delta.grad).all() and float(delta.grad.abs().sum()) > 0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for m in models for p in m.parameters())
    optimizer=torch.optim.Adam([delta],lr=witch.tau0)
    delta.grad.sign_(); optimizer.step()
    with torch.no_grad():
        ds=worker.ds.cpu(); dm=worker.dm.cpu()
        delta.copy_(torch.maximum(torch.minimum(delta,16/ds/255),-16/ds/255))
        delta.copy_(torch.maximum(torch.minimum(delta,(1-dm)/ds-bounds),-dm/ds-bounds))
    maximum=float((delta*ds).abs().max())
    assert maximum <= 16/255+1e-6
    report=dict(status='passed',gpu=torch.cuda.get_device_name(),surrogate_count=2,
        all_network_gradient_tensors=[len(g) for g in witch.target_grad],
        effective_poison_adam_lr=witch.tau0,finite_pixel_gradient=True,pixel_linf=maximum,
        matching_loss=score,interpretation='Two-image execution check. Surrogate314160 is an isolated random test model here; production trains it independently for 80 epochs before brewing.')
    write_json(worker.out/'preflight.json',report)
    print(json.dumps(dict(event='ensemble_preflight_passed',**report)),flush=True)


if __name__=='__main__':
    main()
