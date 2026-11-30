"""One host-local paired GPU benchmark; never changes a training RNG stream."""
import json
import time
import torch
from bilevel import bilevel_backward
from bounded_sgd import BoundedSGD
from run_imagenette_gc14 import write_json


def benchmark(root, config, train, augment, dm, ds, seed):
    path=root/'benchmark.json'
    if path.exists():return
    from witchesbrew.models.factory import build_model
    from witchesbrew.utils import set_seed
    results=[]
    for scope,chunk,weight in [('ce',1,0.),('last-weight',4,1e-7),('all',1,1e-7)]:
        measurements=[]
        for repeat in range(2):
            set_seed(seed)
            model=build_model(config.net,config.dataset,10,config.width).cuda().train()
            optimizer=BoundedSGD(model.parameters(),lr=.1,momentum=.9,nesterov=True,weight_decay=.0005,max_update_norm=.1)
            x=torch.stack([train[i][0] for i in range(128)]).cuda()
            y=torch.tensor([train[i][1] for i in range(128)],device='cuda')
            x=augment(x);generator=torch.Generator(device='cuda').manual_seed(seed%(2**32-1)+9_000_000)
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();started=time.monotonic()
            _,metrics=bilevel_backward(model,x,y,weight,radius=16.,steps=3,step_size=32/3,
                chunk_size=chunk,dm=dm,ds=ds,generator=generator,regularizer_samples=8,
                gradient_scope='all' if scope=='ce' else scope,gradient_diagnostics=True)
            finite=all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
            if finite:optimizer.step()
            torch.cuda.synchronize()
            measurements.append(dict(seconds=time.monotonic()-started,finite=bool(finite),
                peak_memory_bytes=torch.cuda.max_memory_allocated(),
                parameter_count=sum(p.numel() for p in model.parameters() if p.requires_grad)))
            del model,optimizer,x,y,metrics;torch.cuda.empty_cache()
        results.append(dict(scope=scope,chunk_size=chunk,measurements=measurements))
    write_json(path,dict(gpu=torch.cuda.get_device_name(),batch_size=128,regularizer_samples=8,
        inner_steps=3,lambda_max=1e-7,update_cap=.1,results=results,
        note='Synthetic probe batch from first 128 dataset examples; timing includes backward and capped optimizer; second repetition reduces first-use overhead. Not an experimental outcome.'))
    print(json.dumps(dict(event='benchmark_complete',results=results)),flush=True)
