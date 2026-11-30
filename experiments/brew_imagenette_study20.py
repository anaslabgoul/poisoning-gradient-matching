"""Brew each of the six new fixed poison sets once, with restart checkpoints."""
import argparse
import json
from pathlib import Path
import signal
import socket
import sys
import time

import torch

from run_imagenette_gc14 import digest,save,write_json
from run_imagenette_study20 import capture_rng,restore_rng


class SliceExpired(Exception):pass


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--root',required=True)
    parser.add_argument('--case',type=int,choices=range(14,20),required=True)
    parser.add_argument('--slice-seconds',type=float,default=6600)
    args=parser.parse_args();root=Path(args.root).resolve();protocol=json.loads((root/'protocol.json').read_text())
    frozen=json.loads((root/'inputs/baseline-protocol.json').read_text());case=frozen['cases'][args.case]
    directory=root/f'case{args.case:02d}'/'brew';directory.mkdir(parents=True,exist_ok=True)
    inputs=root/'inputs'/f'case{args.case:02d}';receipt=inputs/'poison-receipt.json'
    identity=dict(protocol_sha256=digest(root/'protocol.json'),case_id=args.case,runner_sha256=digest(Path(__file__)))
    import fcntl
    lock=(directory/'worker.lock').open('a');fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    if receipt.exists():
        saved=json.loads(receipt.read_text());assert saved['identity']==identity and digest(inputs/'poison.pt')==saved['poison_sha256']
        print('Saved poison verified; no new brewing.',flush=True);return 0
    if not torch.cuda.is_available():raise RuntimeError('Require a CUDA allocation.')
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=True
    device=torch.device('cuda');sys.path.insert(0,str(root/'code/reference/src'))
    from witchesbrew.config import Config
    from witchesbrew.data.datasets import build_datasets
    from witchesbrew.data.augment import augmentation_for
    from witchesbrew.models.factory import build_model
    from witchesbrew.attacks.brew import Brewer
    source=root/f'case{args.case:02d}'/'source'
    assert json.loads((source/'result.json').read_text())['status']=='complete'
    config=Config(**frozen['config']);config.data_path=str(root/'data/imagenette2-320')
    config.data_mean,config.data_std=frozen['normalization']['mean'],frozen['normalization']['std']
    train,valid=build_datasets(config.dataset,config.data_path,config)
    model=build_model(config.net,config.dataset,10,config.width).to(device)
    model.load_state_dict(torch.load(source/'victim.pt',map_location=device,weights_only=True))
    clean=torch.stack([train[i][0] for i in case['poison_ids']])
    labels=torch.tensor([train[i][1] for i in case['poison_ids']])
    assert len(clean)==474 and bool((labels==case['poison_class']).all())
    target=torch.stack([valid[i][0] for i in case['target_ids']]).to(device)
    intended=torch.full((len(target),),case['poison_class'],device=device,dtype=torch.long)
    deadline=time.monotonic()+args.slice_seconds;stop=[False]
    for signum in (signal.SIGTERM,signal.SIGINT,signal.SIGUSR1):signal.signal(signum,lambda *_:stop.__setitem__(0,True))
    state=dict(**identity,hostname=socket.gethostname(),phase='brewing',restarts=8)

    def status(**values):
        state.update(values,updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()));write_json(directory/'status.json',state)

    class ResumableBrewer(Brewer):
        def _step_objective(self,delta):
            if stop[0] or time.monotonic()>deadline:raise SliceExpired()
            return super()._step_objective(delta)

    brewer=ResumableBrewer(config,[model],clean,labels,target,intended,device,augment=augmentation_for(config).to(device))
    path=directory/'checkpoint.pt'
    if path.exists():
        progress=torch.load(path,map_location='cpu',weights_only=False);assert progress['identity']==identity
        restore_rng(progress['rng'])
    else:
        restore_rng(torch.load(source/'post-training-rng.pt',map_location='cpu',weights_only=False))
        progress=dict(identity=identity,next_restart=0,best_delta=None,best_value=None,per_restart=[],rng=capture_rng())
    for restart in range(progress['next_restart'],8):
        progress['rng']=capture_rng();save(path,progress)
        status(restart=restart+1)
        try:delta,value=brewer._run_trial()
        except SliceExpired:
            status(phase='checkpointed',restart=restart+1);return 75
        if not torch.isfinite(delta).all() or not torch.isfinite(torch.tensor(value)):
            status(phase='failed',error='Nonfinite poison optimization.');raise FloatingPointError('Nonfinite poison optimization.')
        if progress['best_value'] is None or value<progress['best_value']:
            progress.update(best_value=value,best_delta=delta.detach().cpu())
        progress['per_restart'].append(value);progress.update(next_restart=restart+1,rng=capture_rng())
        save(path,progress);status(restart=restart+1,restart_loss=value)
        print(json.dumps(dict(event='restart_complete',restart=restart+1,loss=value)),flush=True)
        del delta
    delta=progress['best_delta'];pixels=(clean+delta)*brewer.bounds.ds.cpu()+brewer.bounds.dm.cpu()
    assert float((delta*brewer.bounds.ds.cpu()).abs().max())<=16/255+1e-6
    assert float(pixels.min())>=-1e-6 and float(pixels.max())<=1+1e-6
    save(inputs/'poison.pt',dict(delta=delta,case=case,value=progress['best_value'],per_restart=progress['per_restart']))
    write_json(receipt,dict(identity=identity,poison_sha256=digest(inputs/'poison.pt'),poison_count=474,
        case=case,brew_loss=progress['best_value'],per_restart=progress['per_restart']))
    status(phase='complete',brew_loss=progress['best_value']);return 0


if __name__=='__main__':sys.exit(main())
