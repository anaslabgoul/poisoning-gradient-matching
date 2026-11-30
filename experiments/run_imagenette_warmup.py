"""Two preregistered Imagenette targets; four matched, resumable victims each.

Original Witches' Brew matches ALL model gradients. The existing min-max GC
implementation compares only the classifier WEIGHT, differentiating through
the complete network. No pretrained parameters or defense-aware brewing.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import socket
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image
from torchvision.transforms import functional as TF

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import forest
from experiments.compare_defenses import seed_all, target_confidence, write_json
from experiments.run_bilevel_trials import (SliceExpired, capture_rng,
    restore_rng, save_checkpoint, prepare_gradient_journal)
from forest.data.kettle import Kettle
from forest.victims.bilevel import bilevel_backward
from forest.victims.bounded_sgd import BoundedSGD
from forest.witchcoven.witch_matching import WitchGradientMatching

CONDITIONS = ['standard', 'gc', 'capped-gc', 'warmup-gc']
MEAN, STD = (.485, .456, .406), (.229, .224, .225)


def lambda_at(condition, epoch, maximum=1e-7):
    """Epoch is one-based; ten equal ramp increments end exactly at epoch 40."""
    if condition in ('surrogate', 'standard'):
        return 0.
    if condition == 'warmup-gc':
        return maximum * min(1., max(0., (epoch-30)/10.))
    return maximum


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def global_norm(values):
    return float(torch.stack([v.detach().double().square().sum() for v in values]).sum().sqrt())


class CropAugment:
    """Differentiable random resized crop, ten attempts, then horizontal flip.

    Uniform area in [.08,1], log-uniform aspect ratio in [3/4,4/3]. A fixed
    41-draw stream per image prevents defense RNG consumption changing crops.
    Bilinear tensor interpolation, align_corners=False; no antialiasing.
    """
    def __init__(self, target=224):
        self.target = target

    def __call__(self, images, randgen=None):
        count, channels, height, width = images.shape
        draws = (torch.rand(count, 41) if randgen is None else randgen.detach().cpu())
        matrices = []
        for row in draws.tolist():
            crop = None
            for attempt in range(10):
                area = height*width*(.08+.92*row[attempt*4])
                ratio = math.exp(math.log(.75)+(math.log(4/3)-math.log(.75))*row[attempt*4+1])
                w, h = round(math.sqrt(area*ratio)), round(math.sqrt(area/ratio))
                if 0 < w <= width and 0 < h <= height:
                    top = min(height-h, int(row[attempt*4+2]*(height-h+1)))
                    left = min(width-w, int(row[attempt*4+3]*(width-w+1)))
                    crop = (top, left, h, w)
                    break
            if crop is None:
                in_ratio = width/height
                if in_ratio < .75:
                    w, h = width, round(width/.75)
                elif in_ratio > 4/3:
                    h, w = height, round(height*4/3)
                else:
                    h, w = height, width
                crop = ((height-h)//2, (width-w)//2, h, w)
            top, left, h, w = crop
            sign = -1 if row[40] < .5 else 1
            matrices.append([[sign*w/width, 0., (2*left+w)/width-1],
                             [0., h/height, (2*top+h)/height-1]])
        theta = torch.tensor(matrices, device=images.device, dtype=images.dtype)
        grid = F.affine_grid(theta, (count, channels, self.target, self.target), align_corners=False)
        return F.grid_sample(images, grid, mode='bilinear', padding_mode='border', align_corners=False)


class CanonicalDataset(torch.utils.data.Dataset):
    def __init__(self, images, labels):
        self.images, self.targets = images, labels
        self.data_std, self.data_mean = STD, MEAN
        self.dm = torch.tensor(MEAN)[None, :, None, None]
        self.ds = torch.tensor(STD)[None, :, None, None]

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        image = torch.from_numpy(np.array(self.images[index], copy=True)).float()/255
        return ((image-self.dm[0])/self.ds[0], int(self.targets[index]), index)


class BrewingVictim:
    """Original single-victim brewing interface, supplied our ten-class model."""
    def __init__(self, model):
        self.model = model
        self.criterion = F.cross_entropy

    def eval(self, dropout=False):
        self.model.eval()

    def gradient(self, images, labels, criterion=None):
        gradients = torch.autograd.grad((criterion or self.criterion)(self.model(images), labels),
                                        tuple(self.model.parameters()))
        norm = sum(g.square().sum() for g in gradients).sqrt()
        return gradients, norm

    def compute(self, closure, *args):
        return closure(self.model, self.criterion, None, *args)

    def distributed_control(self, images, labels, slices, positions):
        return images, labels, slices, positions, None

    def sync_gradients(self, inputs):
        return inputs


class ObservedWitch(WitchGradientMatching):
    def _batched_step(self, *args):
        if self.owner.stop_requested:
            # No partial restart is committed. Resume replays this restart's RNG.
            raise SliceExpired()
        value = super()._batched_step(*args)
        self.observed_batches += 1
        iteration = (self.observed_batches-1)//self.poison_batches+1
        if self.observed_batches % (10*self.poison_batches) == 0:
            self.owner.status(phase='brewing', restart=self.restart+1,
                restarts=self.args.restarts, iteration=iteration, iterations=self.args.attackiter)
        return value


def build_cache(root, split, samples, workers):
    """CPU/disk uint8 cache; bulk pixels never occupy the shared home or GPU."""
    size = 320 if split == 'train' else 224
    cache = root/(split+'-uint8.npy')
    identity = hashlib.sha256(json.dumps([str(p) for p, _ in samples]).encode()).hexdigest()
    receipt = cache.with_suffix('.json')
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        if saved != dict(identity=identity, count=len(samples), size=size):
            raise RuntimeError('Image cache identity mismatch.')
        return np.load(cache, mmap_mode='r')
    temporary = cache.with_suffix('.partial.npy')
    array = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.uint8,
                                    shape=(len(samples), 3, size, size))

    def decode(item):
        index, (path, _) = item
        with Image.open(path) as image:
            image = image.convert('RGB')
            image = TF.resize(image, 320 if split == 'train' else 256)
            image = TF.center_crop(image, [size, size])
            return index, np.array(image, dtype=np.uint8).transpose(2, 0, 1)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        for index, image in executor.map(decode, enumerate(samples)):
            array[index] = image
    array.flush()
    del array
    temporary.replace(cache)
    write_json(receipt, dict(identity=identity, count=len(samples), size=size))
    return np.load(cache, mmap_mode='r')


class ImagenetteExperiment:
    def __init__(self, args, protocol):
        self.args, self.protocol = args, protocol
        self.out = Path(args.output).resolve()
        self.out.mkdir(parents=True, exist_ok=True)
        self.deadline = time.monotonic()+args.slice_seconds
        self.stop_requested = False
        for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
            signal.signal(signum, lambda *_: setattr(self, 'stop_requested', True))
        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        self.device = torch.device('cuda:0')
        self.dm = torch.tensor(MEAN, device=self.device)[None, :, None, None]
        self.ds = torch.tensor(STD, device=self.device)[None, :, None, None]
        self.augment = CropAugment()
        self.status(phase='loading_data')
        train = torchvision.datasets.Imagenette(args.data, split='train', size='320px', download=False)
        valid = torchvision.datasets.Imagenette(args.data, split='val', size='320px', download=False)
        if len(train) != 9469 or len(valid) != 3925 or len(train.wnids) != 10:
            raise RuntimeError('Require full clean-label Imagenette v2: 9469 train/3925 validation.')
        cache_root = Path(args.data)/'cache'
        cache_root.mkdir(exist_ok=True)
        self.train_images = build_cache(cache_root, 'train', train._samples, 4)
        self.valid = build_cache(cache_root, 'val', valid._samples, 4)
        self.labels = torch.tensor([y for _, y in train._samples], dtype=torch.long)
        self.valid_labels = torch.tensor([y for _, y in valid._samples], dtype=torch.long)
        self.cases = []
        for spec in protocol['targets']:
            paths = [Path(path).relative_to(Path(args.data)/'imagenette2-320').as_posix()
                     for path, _ in valid._samples]
            if spec.get('path'):
                target = paths.index(spec['path'])
            else:
                candidates = [i for i, label in enumerate(self.valid_labels.tolist())
                              if train.wnids[label] == spec['true_wnid']]
                target = int(np.random.RandomState(spec['selection_seed']).choice(candidates))
            true_label = int(self.valid_labels[target])
            intended = train.wnid_to_idx[spec['intended_wnid']]
            if train.wnids[true_label] != spec['true_wnid'] or true_label == intended:
                raise RuntimeError('Invalid predeclared target class.')
            candidates = np.flatnonzero(self.labels.numpy() == intended)
            poison_ids = np.random.RandomState(spec['poison_seed']).choice(candidates, 95, replace=False).tolist()
            self.cases.append(dict(**spec, target_id=target, true_label=true_label,
                intended_label=intended, resolved_path=paths[target], poison_ids=poison_ids))
        self.case = self.cases[args.target_index]
        if len({c['target_id'] for c in self.cases}) != 2:
            raise RuntimeError('Targets must be distinct.')
        self.excluded = {c['target_id'] for c in self.cases}
        self.source_hash = hashlib.sha256(b''.join((Path(__file__).resolve().parents[1]/p).read_bytes()
            for p in protocol['source_files'])).hexdigest()
        frozen = dict(protocol=protocol, cases=self.cases, source_sha256=self.source_hash)
        frozen_path = self.out/'frozen.json'
        if frozen_path.exists() and json.loads(frozen_path.read_text()) != frozen:
            raise RuntimeError('Refuse to mix protocol, target, code or poison identities.')
        write_json(frozen_path, frozen)
        write_json(self.out/'cases.json', self.cases)
        write_json(self.out/'manifest.json', dict(**frozen, host=socket.gethostname(),
            gpu=torch.cuda.get_device_name(), torch=torch.__version__, torchvision=torchvision.__version__,
            target_index=args.target_index, pretrained=False,
            precision='FP32; TF32 enabled; cuDNN autotune enabled; no cross-GPU bitwise claim',
            normalization=dict(mean=MEAN, std=STD), train_cache='Resize shorter side 320, center crop 320; uint8',
            train_augmentation='Differentiable random resized crop 224, scale .08..1, ratio .75..1.333; horizontal flip .5; bilinear, no antialias',
            evaluation='Resize shorter side 256, center crop 224; common two-target exclusion (3923 images), also full 3925',
            attack_scope='ALL network parameters; original WitchGradientMatching objective and optimizer',
            regularizer_scope='Final Linear WEIGHT only; both branches differentiable through entire network'))

    def status(self, **data):
        row = dict(updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                   host=socket.gethostname(), target_index=self.args.target_index, pid=os.getpid(), **data)
        write_json(self.out/'status.json', row)

    def expired(self, margin=180):
        return self.stop_requested or time.monotonic() > self.deadline-margin

    def model(self, seed):
        seed_all(seed)
        return torchvision.models.resnet18(weights=None, num_classes=10).to(self.device)

    def batch(self, indices, poison=None):
        ids = indices.tolist()
        images = torch.from_numpy(np.array(self.train_images[ids], copy=True)).to(self.device).float()/255
        images = (images-self.dm)/self.ds
        if poison is not None:
            lookup = {image_id: i for i, image_id in enumerate(self.case['poison_ids'])}
            positions = [i for i, image_id in enumerate(ids) if image_id in lookup]
            if positions:
                rows = [lookup[ids[i]] for i in positions]
                images[positions] += poison[rows].to(self.device)
        return images, self.labels[indices].to(self.device)

    @torch.no_grad()
    def target_metrics(self, model):
        model.eval()
        index = self.case['target_id']
        images = torch.from_numpy(np.array(self.valid[index:index+1], copy=True)).to(self.device).float()/255
        logits = model((images-self.dm)/self.ds)[0]
        return target_confidence(logits, self.case['true_label'], self.case['intended_label'])

    @torch.no_grad()
    def evaluate(self, model):
        model.eval()
        correct, clean_correct, count = 0, 0, 0
        for start in range(0, len(self.valid), 64):
            end = min(start+64, len(self.valid))
            x = torch.from_numpy(np.array(self.valid[start:end], copy=True)).to(self.device).float()/255
            logits = model((x-self.dm)/self.ds)
            if not torch.isfinite(logits).all():
                raise FloatingPointError('Nonfinite evaluation logits.')
            matches = (logits.argmax(1).cpu() == self.valid_labels[start:end])
            mask = torch.tensor([i not in self.excluded for i in range(start, end)])
            correct += int(matches.sum())
            clean_correct += int(matches[mask].sum())
            count += int(mask.sum())
        return dict(full_validation_accuracy=correct/len(self.valid),
            clean_validation_accuracy=clean_correct/count, accuracy_images=count,
            target=self.target_metrics(model))

    def summarize(self):
        rows = []
        for name in CONDITIONS:
            path = self.out/'runs'/(name+'.json')
            record = json.loads(path.read_text()) if path.exists() else {}
            target = record.get('target') or {}
            rows.append(dict(condition=name, status=record.get('status', 'pending'),
                target_path=self.case['resolved_path'], seed=18001, lambda_max=0. if name=='standard' else 1e-7,
                update_cap=.1 if name=='capped-gc' else None,
                accuracy=record.get('clean_validation_accuracy'),
                full_validation_accuracy=record.get('full_validation_accuracy'),
                target_correct=target.get('target_correct'), attack_success=target.get('attack_success'),
                true_probability=target.get('true_probability'), intended_probability=target.get('intended_probability'),
                train_seconds=record.get('train_seconds'), error=record.get('error')))
        write_json(self.out/'results.json', dict(rows=rows, expected=4,
            attempted=sum(row['status']!='pending' for row in rows),
            completed=sum(row['status']=='complete' for row in rows),
            numerical_failures=sum(row['status']=='numerical_failure' for row in rows)))
        temporary = self.out/'comparison.csv.tmp'
        with temporary.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
        temporary.replace(self.out/'comparison.csv')

    def train(self, condition, poison=None):
        result_path = self.out/'runs'/(condition+'.json')
        if result_path.exists():
            return json.loads(result_path.read_text())
        if self.expired():
            raise SliceExpired()
        seed = 314159 if condition=='surrogate' else 18001
        model = self.model(seed)
        constructor = BoundedSGD if condition=='capped-gc' else torch.optim.SGD
        extra = dict(max_update_norm=.1) if condition=='capped-gc' else {}
        optimizer = constructor(model.parameters(), lr=.05, momentum=.9,
                                nesterov=True, weight_decay=.0005, **extra)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, [40, 60, 72], gamma=.1)
        generators = [torch.Generator().manual_seed(seed+100), torch.Generator().manual_seed(seed+200),
                      torch.Generator(device=self.device).manual_seed(seed+300)]
        checkpoint_path = self.out/'checkpoints'/(condition+'.pt')
        epoch, offset, order, history, totals, batches, elapsed = 0, 0, None, [], {}, 0, 0.
        if checkpoint_path.exists():
            saved = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
            model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
            scheduler.load_state_dict(saved['scheduler'])
            epoch, offset, order = saved['epoch'], saved['offset'], saved['order']
            history, totals, batches, elapsed = saved['history'], saved['totals'], saved['batches'], saved['elapsed']
            restore_rng(saved['rng'], generators)
            del saved
        started = time.monotonic(); last_saved = started
        last_metrics = None
        parameters = tuple(model.parameters())
        steps_per_epoch = math.ceil(len(self.labels)/64)
        journal = prepare_gradient_journal(self.out/'gradients'/(condition+'.jsonl'), epoch*steps_per_epoch+batches)

        def checkpoint(path=checkpoint_path):
            save_checkpoint(path, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(), epoch=epoch, offset=offset, order=order,
                history=history, totals=totals, batches=batches, elapsed=elapsed+time.monotonic()-started,
                rng=capture_rng(generators), source_sha256=self.source_hash, last_metrics=last_metrics))

        print(json.dumps(dict(event='condition_started', condition=condition, epoch=epoch+1, offset=offset)), flush=True)
        try:
            while epoch < 80:
                if order is None:
                    order = torch.randperm(len(self.labels), generator=generators[0])
                while offset < len(order):
                    if self.expired():
                        checkpoint(); raise SliceExpired()
                    indices = order[offset:offset+64]
                    x, y = self.batch(indices, poison)
                    draws = torch.rand(len(indices), 41, generator=generators[1])
                    x = self.augment(x, draws)
                    model.train(); optimizer.zero_grad(set_to_none=True)
                    weight = lambda_at(condition, epoch+1)
                    before = [p.detach().clone() for p in parameters] if condition!='capped-gc' else None
                    if weight:
                        _, metrics = bilevel_backward(model, x, y, weight, radius=16., steps=3,
                            step_size=32/3, chunk_size=4, dm=self.dm, ds=self.ds,
                            generator=generators[2], regularizer_samples=8,
                            gradient_scope='last-weight', gradient_diagnostics=True)
                    else:
                        loss = F.cross_entropy(model(x), y)
                        if not torch.isfinite(loss):
                            raise FloatingPointError('Nonfinite classification loss.')
                        loss.backward()
                        metrics = dict(loss=float(loss.detach()), classification=float(loss.detach()),
                            regularizer=0., inner_initial=0., inner_maximized=0.,
                            ce_gradient_norm=global_norm([p.grad for p in parameters if p.grad is not None]),
                            weighted_regularizer_gradient_norm=0., regularizer_to_ce_gradient_ratio=0.)
                    if not all(p.grad is None or torch.isfinite(p.grad).all() for p in parameters):
                        raise FloatingPointError('Nonfinite outer gradient.')
                    metrics = {k: float(v) for k, v in metrics.items()}
                    # Zero regularizer gradients give undefined alignment; store null, not NaN.
                    if not math.isfinite(metrics.get('gradient_cosine', 0.)) and metrics.get('weighted_regularizer_gradient_norm') == 0.:
                        metrics['gradient_cosine'] = None
                    if any(v is not None and not math.isfinite(v) for v in metrics.values()):
                        raise FloatingPointError('Nonfinite loss or gradient diagnostics.')
                    optimizer.step()
                    if condition=='capped-gc':
                        metrics.update(optimizer.last_step_metrics)
                        if metrics['update_applied_norm'] > .1:
                            raise RuntimeError('Actual update cap violation.')
                    else:
                        metrics['update_applied_norm'] = global_norm([p.detach()-old for p,old in zip(parameters,before)])
                        del before
                    if not all(torch.isfinite(t).all() for t in model.state_dict().values()):
                        raise FloatingPointError('Nonfinite updated parameter or BatchNorm buffer.')
                    metrics['lambda_effective'] = weight
                    metrics['weighted_regularizer'] = weight*metrics['regularizer']
                    offset += len(indices); batches += 1
                    for key in ('classification', 'regularizer', 'weighted_regularizer', 'loss'):
                        totals[key] = totals.get(key, 0.)+metrics[key]*len(indices)
                    last_metrics = metrics
                    journal.write(json.dumps(dict(global_step=epoch*steps_per_epoch+batches, condition=condition,
                        epoch=epoch+1, batch=batches, metrics=metrics), allow_nan=False)+'\n')
                    self.status(phase='training', condition=condition, epoch=epoch+1, epochs=80,
                        processed=offset, train_images=len(order), metrics=metrics,
                        train_seconds=elapsed+time.monotonic()-started)
                    if batches==1 or batches%25==0:
                        print(json.dumps(dict(event='batch', condition=condition, epoch=epoch+1,
                            processed=offset, classification=metrics['classification'], lambda_effective=weight)), flush=True)
                    if time.monotonic()-last_saved >= 120:
                        checkpoint(); last_saved = time.monotonic()
                epoch += 1; scheduler.step()
                row = dict(epoch=epoch, **{k:v/len(order) for k,v in totals.items()},
                    next_lr=optimizer.param_groups[0]['lr'], target=self.target_metrics(model),
                    lambda_effective=lambda_at(condition, epoch))
                history.append(row)
                print(json.dumps(dict(event='epoch', condition=condition, **row)), flush=True)
                order, offset, batches, totals = None, 0, 0, {}
                checkpoint(); last_saved = time.monotonic()
            evaluation = self.evaluate(model)
            record = dict(condition=condition, status='complete', seed=seed, history=history,
                train_seconds=elapsed+time.monotonic()-started, poisoned=poison is not None,
                source_sha256=self.source_hash, **evaluation)
            if poison is not None:
                record['poison_sha256'] = digest(self.out/'poisons/poison.pt')
            save_checkpoint(self.out/'models'/(condition+'.pt'), {k:v.cpu() for k,v in model.state_dict().items()})
            write_json(result_path, record)
            checkpoint_path.unlink(missing_ok=True)
            print(json.dumps(dict(event='condition_complete', condition=condition,
                accuracy=record['clean_validation_accuracy'], target=record['target'])), flush=True)
            return record
        except FloatingPointError as error:
            checkpoint(self.out/'failures'/(condition+'.pt'))
            record = dict(condition=condition, status='numerical_failure', seed=seed, epoch=epoch+1,
                processed=offset, error=str(error), history=history, last_finite_metrics=last_metrics,
                train_seconds=elapsed+time.monotonic()-started, target=None,
                clean_validation_accuracy=None, full_validation_accuracy=None)
            write_json(result_path, record)
            print(json.dumps(dict(event='condition_failed', **record)), flush=True)
            if condition=='surrogate':
                raise RuntimeError('Clean surrogate failed; brewing is invalid.') from error
            return record
        finally:
            journal.close()
            del model, optimizer, parameters
            torch.cuda.empty_cache()

    def brew(self):
        path = self.out/'poisons/poison.pt'
        receipt = path.with_suffix('.json')
        if path.exists() and receipt.exists():
            saved = torch.load(path, map_location='cpu', weights_only=True)
            if saved['case'] != self.case or digest(path) != json.loads(receipt.read_text())['sha256']:
                raise RuntimeError('Poison target or checksum mismatch.')
            return saved['delta']
        model = self.model(314159)
        model.load_state_dict(torch.load(self.out/'models/surrogate.pt', map_location=self.device, weights_only=True))
        dataset = CanonicalDataset(self.train_images, self.labels)
        ids = self.case['poison_ids']
        target_id = self.case['target_id']
        target = torch.from_numpy(np.array(self.valid[target_id], copy=True)).float()/255
        target = (target-torch.tensor(MEAN)[:,None,None])/torch.tensor(STD)[:,None,None]
        options = forest.options().parse_args([])
        options.dataset, options.pbatch, options.attackiter, options.restarts = 'Imagenette', 64, 250, 8
        options.eps, options.budget = 16., 95/9469
        kettle = SimpleNamespace(args=options, trainset=dataset, dm=self.dm, ds=self.ds,
            poison_ids=torch.tensor(ids), poisonset=torch.utils.data.Subset(dataset, ids),
            targetset=[(target, self.case['true_label'], target_id)],
            poison_setup=dict(intended_class=[self.case['intended_label']]),
            poison_lookup={image_id:i for i,image_id in enumerate(ids)}, augment=self.augment)
        kettle.poisonloader = torch.utils.data.DataLoader(kettle.poisonset, batch_size=64,
            shuffle=False, num_workers=0)
        kettle.initialize_poison = lambda initializer=None: Kettle.initialize_poison(kettle, initializer)
        victim = BrewingVictim(model)
        witch = ObservedWitch(options, dict(device=self.device, dtype=torch.float32, non_blocking=True))
        witch.owner, witch.poison_batches = self, len(kettle.poisonloader)
        witch._initialize_brew(victim, kettle)
        progress_path = self.out/'checkpoints/brewing.pt'
        seed_all(self.case['poison_seed'])
        if progress_path.exists():
            progress = torch.load(progress_path, map_location='cpu', weights_only=False)
            if progress['case'] != self.case:
                raise RuntimeError('Brewing checkpoint target mismatch.')
            restore_rng(progress['rng'], [])
        else:
            progress = dict(next_restart=0, best_score=None, best_delta=None, case=self.case, seconds=0.)
        for trial in range(progress['next_restart'], 8):
            if self.expired(margin=900):
                raise SliceExpired()
            witch.restart, witch.observed_batches = trial, 0
            self.status(phase='brewing', restart=trial+1, restarts=8, iteration=0, iterations=250)
            # Commit the RNG at restart entry. Interrupted trials replay exactly.
            progress['rng'] = capture_rng([])
            save_checkpoint(progress_path, progress)
            started = time.monotonic()
            delta, score = witch._run_trial(victim, kettle)
            score = float(score)
            if not math.isfinite(score) or not torch.isfinite(delta).all():
                raise FloatingPointError('Nonfinite original gradient-matching poison.')
            if progress['best_score'] is None or score < progress['best_score']:
                progress.update(best_score=score, best_delta=delta.detach().cpu())
            progress.update(next_restart=trial+1, rng=capture_rng([]), seconds=progress['seconds']+time.monotonic()-started)
            save_checkpoint(progress_path, progress)
            print(json.dumps(dict(event='poison_restart_complete', restart=trial+1, score=score,
                seconds=progress['seconds'])), flush=True)
        delta = progress['best_delta']
        maximum = float((delta*self.ds.cpu()).abs().max())
        if maximum > 16/255+1e-6:
            raise RuntimeError('Poison bound violation.')
        save_checkpoint(path, dict(delta=delta, case=self.case))
        write_json(receipt, dict(sha256=digest(path), count=95, pixel_linf=maximum,
            matching_loss=progress['best_score'], seconds=progress['seconds'], scope='all-network',
            recipe='Original WitchGradientMatching._run_trial; signAdam; similarity; 250 iterations; 8 restarts'))
        progress_path.unlink(missing_ok=True)
        del model, victim, witch
        torch.cuda.empty_cache()
        return delta

    def run(self):
        self.summarize()
        source = self.train('surrogate')
        if source['status'] != 'complete':
            raise RuntimeError('No completed attack surrogate.')
        # Observe source quality without selecting another target or tuning settings.
        write_json(self.out/'source-ready.json', dict(accuracy=source['clean_validation_accuracy'],
            target=source['target'], model_sha256=digest(self.out/'models/surrogate.pt')))
        poison = self.brew()
        for condition in CONDITIONS:
            self.train(condition, poison)
            self.summarize()
        result = json.loads((self.out/'results.json').read_text())
        self.status(phase='complete' if result['completed']==4 else 'complete_with_failures',
                    completed=result['completed'], numerical_failures=result['numerical_failures'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', default='experiments/protocols/imagenette-two-targets-warmup.json')
    parser.add_argument('--data', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--target-index', required=True, type=int, choices=[0,1])
    parser.add_argument('--slice-seconds', type=float, default=6600.)
    args = parser.parse_args()
    protocol = json.loads(Path(args.protocol).read_text())
    if protocol['dataset'] != 'Imagenette320' or protocol['epochs'] != 80 or protocol['batch_size'] != 64:
        raise ValueError('Protocol differs from the authorized Imagenette experiment.')
    worker = None
    try:
        worker = ImagenetteExperiment(args, protocol)
        worker.run()
    except SliceExpired:
        if worker:
            worker.status(phase='checkpointed', reason='Exact training state saved; brewing resumes at restart boundary.')
        return 75
    except BaseException:
        write_json(Path(args.output)/'status.json', dict(phase='failed', traceback=traceback.format_exc()))
        raise
    return 0


if __name__ == '__main__':
    sys.exit(main())
