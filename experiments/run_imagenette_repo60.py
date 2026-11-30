"""Run fourteen preregistered Imagenette cases at 5% poisoning with the pinned repo.

The reference implementation supplies dataset transforms, model, objective,
optimizer, brewing and training. This wrapper only records progress and artifacts.
"""
import argparse
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time
import traceback


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=True) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--reference', required=True)
    parser.add_argument('--root', required=True)
    parser.add_argument('--case', type=int, choices=range(14))
    parser.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    reference = Path(args.reference).resolve()
    sys.path.insert(0, str(reference / 'src'))
    import torch
    import torchvision
    # Avoid per-worker file-descriptor sockets disappearing on these shared hosts.
    torch.multiprocessing.set_sharing_strategy('file_system')
    import witchesbrew.evaluate as evaluation
    import witchesbrew.train as training
    from witchesbrew.config import Config
    from witchesbrew.data.datasets import build_datasets, denormalization_tensors
    from witchesbrew.data.setup import build_case
    from witchesbrew.data.augment import augmentation_for
    from witchesbrew.models.factory import build_model
    from witchesbrew.utils import set_seed

    root = Path(args.root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    fingerprint = hashlib.sha256()
    for path in sorted((reference / 'src').rglob('*.py')):
        fingerprint.update(path.relative_to(reference).as_posix().encode())
        fingerprint.update(path.read_bytes())
    cfg = Config(name='imagenette-repo60-budget5-fourteen-random', dataset='custom',
        data_path=str(root / 'data'), image_size=224, case_seed=20261127,
        budget=.05, eps=16., cases=14, victim_runs=1, epochs=60,
        pretrain_epochs=60, batch_size=128, poison_batch_size=128,
        workers=4, checkpoint_dir=str(root / 'surrogates'),
        results_dir=str(root / 'results'), device='cuda', progress=False,
        overrides={'epochs':60, 'pretrain_epochs':60, 'cases':14, 'budget':.05,
                   'victim_runs':1, 'case_seed':20261127})
    train, valid = build_datasets(cfg.dataset, cfg.data_path, cfg)
    assert len(train) == 9469 and len(valid) == 3925 and len(train.classes) == 10
    cases = [build_case(i, cfg, train, valid) for i in range(14)]
    previous = {'n02102040/n02102040_1122.JPEG',
        'n03888257/n03888257_15840.JPEG', 'n01440764/n01440764_10110.JPEG',
        'n03445777/n03445777_4062.JPEG', 'n02979186/ILSVRC2012_val_00045110.JPEG',
        'n03417042/n03417042_29361.JPEG'}
    resolved = []
    for case in cases:
        image = Path(valid.base.samples[case.target_ids[0]][0]).relative_to(root / 'data' / 'val').as_posix()
        assert image not in previous, 'A new random draw repeated an old target; stop before training.'
        assert case.target_class != case.poison_class and len(case.poison_ids) == 474
        assert all(train.targets[i] == case.poison_class for i in case.poison_ids)
        resolved.append(dict(**case.to_dict(), target_path='val/' + image,
            surrogate_seed=case.seed, victim_seed=case.seed + 7919,
            effective_surrogate_seed=case.seed % (2**32 - 1),
            effective_victim_seed=(case.seed + 7919) % (2**32 - 1),
            host='truite' if case.case_id % 2 == 0 else 'test-253'))
    assert len({c['target_path'] for c in resolved}) == 14
    assert len({c['effective_victim_seed'] for c in resolved}) == 14
    protocol = dict(reference_commit='1da06af78152cf7d1d7b080d7cffdc3b1be652b2',
        reference_source_sha256=fingerprint.hexdigest(), config=cfg.to_dict(),
        cases=resolved, victim_trainings_total=14, surrogate_trainings_total=14,
        selection='Fourteen random class pairs and validation images, fixed before training; first eight target/class pairs retained; no outcome filtering.',
        normalization=dict(mean=train.base.transform.transforms[-1].mean,
                           std=train.base.transform.transforms[-1].std),
        epoch_override='Both clean surrogates and poisoned victims train 60 epochs; LR milestones remain 14/24/35.',
        recipe='Unmodified pinned reference implementation, full-frequency poisons, no defense.',
        accuracy='Validation target excluded, as in the reference; exact intended class required for success.')
    protocol_path = root / 'protocol.json'
    if protocol_path.exists():
        assert json.loads(protocol_path.read_text()) == protocol, 'Frozen protocol changed.'
    else:
        write_json(protocol_path, protocol)
    if args.prepare:
        print(json.dumps(protocol, indent=2), flush=True)
        return
    if args.case is None:
        parser.error('--case is required unless --prepare is used')
    import fcntl
    case_dir = root / f'case{args.case:02d}'
    case_dir.mkdir(exist_ok=True)
    lock = (case_dir / 'worker.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    result_path = case_dir / 'result.json'
    if result_path.exists():
        result = json.loads(result_path.read_text())
        assert result['protocol_sha256'] == hashlib.sha256(protocol_path.read_bytes()).hexdigest()
        print('Existing completed case verified.', flush=True)
        return
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for the requested experiment.')
    torch.backends.cudnn.benchmark = True
    # Preserve the reference PyTorch defaults for TF32 and full FP32 training.
    device = torch.device('cuda')
    started = time.monotonic()
    state = dict(case_id=args.case, hostname=socket.gethostname(),
        gpu=torch.cuda.get_device_name(), torch=torch.__version__, torchvision=torchvision.__version__,
        tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
        tf32_cudnn=torch.backends.cudnn.allow_tf32,
        tensor_sharing=torch.multiprocessing.get_sharing_strategy(),
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        target=resolved[args.case], epochs=60, victim_trainings=1)

    def status(**values):
        state.update(values, updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                     elapsed_seconds=time.monotonic()-started)
        write_json(case_dir / 'status.json', state)
        print(json.dumps(values, allow_nan=False), flush=True)

    status(phase='preflight')
    set_seed(123)
    model = build_model(cfg.net, cfg.dataset, 10, cfg.width).to(device)
    images = torch.stack([train[i][0] for i in range(128)]).to(device)
    labels = torch.tensor([train[i][1] for i in range(128)], device=device)
    loss = torch.nn.functional.cross_entropy(model(augmentation_for(cfg).to(device)(images)), labels)
    loss.backward()
    assert torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    optimizer, _ = training.build_optimizer(model, cfg)
    optimizer.step()
    assert all(torch.isfinite(v).all() for v in model.state_dict().values())
    write_json(case_dir / 'preflight.json', dict(batch_size=128, finite=True,
        model_parameters=sum(p.numel() for p in model.parameters()), classification=float(loss.detach()), **state))
    del model, images, labels, loss, optimizer
    torch.cuda.empty_cache()

    original_train = evaluation.train_model
    original_optimizer = training.build_optimizer

    def observed_train(config, model, *positional, **kwargs):
        stage = 'victim' if kwargs.get('poison_delta') is not None else 'surrogate'
        status(phase='training', stage=stage, epoch=0, seed=kwargs.get('seed'))

        def observed_optimizer(network, settings):
            optimizer, scheduler = original_optimizer(network, settings)
            step = scheduler.step
            epoch = 0

            def observed_step(*a, **k):
                nonlocal epoch
                result = step(*a, **k)
                epoch += 1
                status(phase='training', stage=stage, epoch=epoch,
                       next_learning_rate=optimizer.param_groups[0]['lr'])
                return result

            scheduler.step = observed_step
            return optimizer, scheduler

        training.build_optimizer = observed_optimizer
        try:
            history = original_train(config, model, *positional, **kwargs)
            torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()}, case_dir / (stage + '.pt'))
            write_json(case_dir / (stage + '-history.json'), history.to_dict())
            return history
        finally:
            training.build_optimizer = original_optimizer

    original_brewer = evaluation.Brewer

    class RecordedBrewer(original_brewer):
        def _run_trial(self):
            self.trial = getattr(self, 'trial', 0) + 1
            status(phase='brewing', restart=self.trial, restarts=8)
            delta, value = super()._run_trial()
            status(phase='brewing', restart=self.trial, restarts=8, restart_loss=value)
            return delta, value

        def brew(self):
            path = case_dir / 'poison.pt'
            if path.exists():
                saved = torch.load(path, map_location=device, weights_only=True)
                assert saved['case'] == resolved[args.case]
                return saved['delta'], saved['value'], saved['per_restart']
            delta, value, per_restart = super().brew()
            dm, ds = denormalization_tensors(cfg.dataset, device)
            pixels = (self._clean_device + delta)*ds + dm
            assert float((delta*ds).abs().max()) <= 16/255 + 1e-6
            assert float(pixels.min()) >= -1e-6 and float(pixels.max()) <= 1+1e-6
            assert torch.isfinite(delta).all()
            torch.save(dict(delta=delta.cpu(), value=value, per_restart=per_restart,
                            case=resolved[args.case]), path)
            return delta, value, per_restart

    evaluation.train_model = observed_train
    evaluation.Brewer = RecordedBrewer
    try:
        result = evaluation.run_case(cfg, args.case, device)
        result['resolved_case'] = resolved[args.case]
        result['protocol_sha256'] = hashlib.sha256(protocol_path.read_bytes()).hexdigest()
        result['environment'] = state.copy()
        write_json(result_path, result)
        status(phase='complete', attack_success=result['case_success'],
               validation_accuracy=result['mean_valid_acc'], brew_loss=result['brew_loss'])
    except Exception as error:
        status(phase='failed', error=str(error), traceback=traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
