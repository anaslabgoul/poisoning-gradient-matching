"""Ten preregistered CIFAR-100 targets; only capped-GC victim training.

A separate clean surrogate is necessary for fresh fixed Witches' Brew poisons.
Victims and the surrogate resume exact minibatch/RNG checkpoints. Target poison
brewing restarts from its declared seed if interrupted before atomic completion.
"""
import argparse
from contextlib import contextmanager
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import traceback

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.compare_defenses import load_state, write_json
from experiments.run_bilevel_trials import BilevelTrials, SliceExpired, make_config
from experiments.run_full_update_sweep import audit_updates


PROTOCOL = 'experiments/protocols/cifar100-ten-targets-capped-gc.json'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_protocol(protocol):
    expected = dict(dataset='CIFAR100', model='ResNet18', train_images=50000,
        test_images=10000, epochs=40, batch_size=128, trial_count=10,
        victim_models=10, victim_seeds=[18001], surrogate_seed=314159,
        selection_seed=20261122, case_keys=list(range(3800001000,3800001010)),
        lambdas=[1e-7], conditions=['capped-gc'], optimizer_update_cap=.1)
    if any(protocol.get(k) != v for k,v in expected.items()):
        raise ValueError('Require CIFAR100/ResNet18, ten targets and only capped GC at lambda 1e-7/cap 0.1.')
    previous = json.loads(Path('experiments/protocols/ten-seed-target-7171.json').read_text())
    for key in ('defense', 'optimizer', 'optimizer_update_control'):
        if protocol[key] != previous[key]:
            raise ValueError('Previous capped-GC method changed: '+key)
    for key in ('budget','epsilon_pixel_units','iterations','restarts','poison_batch','loss','recipe'):
        if protocol['attack'][key] != previous['attack'][key]:
            raise ValueError('Previous attack benchmark changed: '+key)


def select_cases(train_labels, test_labels, classes, protocol):
    """Uniform test-image sampling without filtering on predictions or outcomes."""
    rng = np.random.RandomState(protocol['selection_seed'])
    target_ids = rng.choice(len(test_labels), size=10, replace=False)
    train_labels = np.asarray(train_labels)
    cases = []
    for index, target_id in enumerate(target_ids):
        true_label = int(test_labels[target_id])
        intended = int(rng.choice([c for c in range(100) if c != true_label]))
        poison_ids = rng.permutation(np.flatnonzero(train_labels == intended)).tolist()
        if len(poison_ids) != 500:
            raise ValueError('Full CIFAR100 must provide exactly 500 examples in the poison class.')
        cases.append(dict(key=protocol['case_keys'][index], target_id=int(target_id),
            true_label=true_label, intended_label=intended, poison_ids=poison_ids,
            poison_seed=protocol['case_keys'][index], true_label_name=classes[true_label],
            intended_label_name=classes[intended]))
    return cases


def prepare_cases(root, protocol, data):
    from torchvision.datasets import CIFAR100
    train = CIFAR100(str(Path(data).expanduser()), train=True, download=True)
    test = CIFAR100(str(Path(data).expanduser()), train=False, download=True)
    if (len(train) != 50000 or len(test) != 10000 or len(train.classes) != 100):
        raise ValueError('Require the full unmodified CIFAR100 dataset.')
    selected = dict(selection_seed=protocol['selection_seed'], classes=train.classes,
        cases=select_cases(train.targets,test.targets,train.classes,protocol),
        selection='Ten uniformly sampled distinct test image IDs, chosen before model training; no correctness or attack filtering.',
        accuracy_images=9990, excluded_target_ids=None)
    selected['excluded_target_ids'] = [case['target_id'] for case in selected['cases']]
    path = root/'cases.json'
    if path.exists() and json.loads(path.read_text()) != selected:
        raise RuntimeError('Persisted target selection differs from the preregistered draw.')
    write_json(path,selected)
    return selected


def experiment(args, protocol, output, cases, cap):
    worker_args = copy.copy(args); worker_args.output = str(output)
    config = make_config(worker_args,protocol)
    config.fixed_cases = copy.deepcopy(cases)
    config.regularizer_samples = 8
    config.gradient_scope = 'last-weight'
    config.optimizer_update_cap = cap
    config.gradient_diagnostics = cap is not None
    config.gradient_diagnostics_every_batch = cap is not None
    config.update_diagnostics = config.validate_buffers = True
    config.log_target_confidences = config.save_failure_checkpoint = True
    config.log_gradient_every_batch = cap is not None
    return BilevelTrials(config,protocol,args.slice_seconds)


@contextmanager
def report_lock(root):
    # Production workers run on Linux; flock is released on process termination.
    with (root/'report.lock').open('a') as stream:
        if os.name != 'nt':
            import fcntl
            fcntl.flock(stream.fileno(),fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name != 'nt':
                fcntl.flock(stream.fileno(),fcntl.LOCK_UN)


def aggregate(root, protocol):
    root.mkdir(parents=True,exist_ok=True)
    with report_lock(root):
        selection = json.loads((root/'cases.json').read_text()) if (root/'cases.json').exists() else {}
        cases = selection.get('cases',[])
        rows = []
        for index in range(10):
            case = cases[index] if len(cases)==10 else {}
            name = 'target-'+str(index).zfill(2)+'-capped-gc'
            path = root/('target-'+str(index).zfill(2))/'runs'/(name+'.json')
            record = json.loads(path.read_text()) if path.exists() else {}
            if record and (record.get('seed') != 18001 or record.get('case_key') != case['key'] or
                    record.get('target_id') != case['target_id'] or record.get('lambda_weight') != 1e-7 or
                    record.get('optimizer_update_cap') != .1):
                raise RuntimeError('Stored victim differs from declared target/seed/method.')
            complete = record.get('status') == 'complete'
            target = record.get('target') or {}
            audit = record.get('update_audit') or {}
            rows.append(dict(index=index, name=name, dataset='CIFAR100', model='ResNet18',
                condition='capped-gc', seed=18001, case_key=case.get('key'), target_id=case.get('target_id'),
                true_label=case.get('true_label_name'), false_label=case.get('intended_label_name'),
                true_label_id=case.get('true_label'), false_label_id=case.get('intended_label'),
                lambda_weight=1e-7, update_cap=.1, epochs=40, status=record.get('status','pending'),
                accuracy=record.get('clean_test_accuracy') if complete else None,
                full_test_accuracy=record.get('full_test_accuracy') if complete else None,
                true_label_probability=target.get('true_probability') if complete else None,
                false_label_probability=target.get('intended_probability') if complete else None,
                predicted_label=target.get('predicted_label') if complete else None,
                attack_success=record.get('attack_success') if complete else None,
                target_correct=target.get('target_correct') if complete else None,
                train_seconds=record.get('train_seconds'), poison_sha256=record.get('poison_sha256'),
                journal_updates=audit.get('updates'), maximum_applied_update=audit.get('maximum_applied_update'),
                cap_fraction=audit.get('cap_fraction'), rho_samples=(record.get('rho_audit') or {}).get('samples'),
                error=record.get('error')))
        complete = [row for row in rows if row['status']=='complete']
        attempted = [row for row in rows if row['status']!='pending']
        summary = dict(expected=10, attempted=len(attempted), completed=len(complete),
            numerical_failures=sum(row['status']=='numerical_failure' for row in rows),
            successful_attacks=sum(row['attack_success'] for row in complete),
            target_correct=sum(row['target_correct'] for row in complete),
            mean_accuracy=statistics.mean(row['accuracy'] for row in complete) if complete else None,
            accuracy_images=9990, probability_units='fraction in [0,1]',
            inference=protocol['inference'])
        write_json(root/'results.json',dict(summary=summary,rows=rows))
        temporary = root/'comparison.csv.tmp'
        with temporary.open('w',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        temporary.replace(root/'comparison.csv')
        phase = ('complete' if len(complete)==10 else 'complete_with_failures') if len(attempted)==10 else 'running'
        write_json(root/'status.json',dict(phase=phase,**summary))
        return dict(summary=summary,rows=rows)


def prepare(args, root, protocol):
    selection = prepare_cases(root,protocol,args.data)
    # Native CE here constructs the attack source only, never a victim/control row.
    source = experiment(args,protocol,root/'source',selection['cases'],None)
    result = source.train_condition('surrogate',protocol['surrogate_seed'])
    if result['status'] != 'complete':
        raise RuntimeError('Clean attack-source training failed; no valid poisons can be constructed.')
    write_json(root/'source-ready.json',dict(model_sha256=digest(root/'source/models/surrogate.pt'),
        cases_sha256=digest(root/'cases.json'), protocol=protocol,
        dataset='CIFAR100',model='ResNet18',seed=314159,
        clean_source_accuracy=result['clean_test_accuracy'],victim_or_control=False))
    aggregate(root,protocol)


def run_target(args, root, protocol):
    ready = json.loads((root/'source-ready.json').read_text())
    source_path = root/'source/models/surrogate.pt'
    if (ready['protocol'] != protocol or ready['model_sha256'] != digest(source_path) or
            ready['cases_sha256'] != digest(root/'cases.json')):
        raise RuntimeError('Source/protocol/target integrity check failed.')
    cases = json.loads((root/'cases.json').read_text())['cases']
    index = args.target_index; case = cases[index]
    output = root/('target-'+str(index).zfill(2))
    worker = experiment(args,protocol,output,cases,.1)
    name = 'target-'+str(index).zfill(2)+'-capped-gc'
    final_path = output/'runs'/(name+'.json')
    if not final_path.exists():
        if not worker.poison_path(case).exists() and worker.out_of_time(margin=1800):
            raise SliceExpired()
        write_json(output/'status.json',dict(phase='brewing',target_id=case['target_id'],index=index))
        delta = worker.brew(case,load_state(source_path))
        write_json(output/'inputs_verified.json',dict(source=ready,
            case=case,poison_sha256=digest(worker.poison_path(case)),new_poison_generation=True))
        record = worker.train_condition(name,18001,1e-7,case,delta)
    else:
        record = json.loads(final_path.read_text())
    journal = output/'gradients'/(name+'.jsonl')
    if journal.exists():
        record['update_audit'] = audit_updates(journal,.1,record['status']=='complete')
        values = [json.loads(line)['metrics'].get('regularizer_to_ce_gradient_ratio')
                  for line in journal.read_text().splitlines()]
        if any(v is None or not math.isfinite(v) for v in values):
            raise RuntimeError('Continuous rho logging has missing/nonfinite observations.')
        record['rho_audit'] = dict(samples=len(values),minimum=min(values) if values else None,
            maximum=max(values) if values else None,
            definition='Norm of stored combined-minus-CE gradient increment / norm(CE gradient), before optimizer momentum and update cap.')
    record.update(dataset='CIFAR100',model='ResNet18',study_condition='capped-gc',
        source_model_sha256=ready['model_sha256'])
    write_json(final_path,record)
    aggregate(root,protocol)
    write_json(output/'status.json',dict(phase=record['status'],index=index,target_id=case['target_id']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol',default=PROTOCOL)
    parser.add_argument('--output',default='artifacts/cifar100-ten-targets-capped-gc')
    parser.add_argument('--data',default='~/data')
    parser.add_argument('--slice-seconds',type=float,default=6600.)
    parser.add_argument('--target-index',type=int,choices=range(10))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--prepare',action='store_true')
    modes.add_argument('--summarize-only',action='store_true')
    args = parser.parse_args()
    protocol = json.loads(Path(args.protocol).read_text());validate_protocol(protocol)
    root = Path(args.output).resolve();root.mkdir(parents=True,exist_ok=True)
    if args.summarize_only:
        print(json.dumps(aggregate(root,protocol)['summary']),flush=True);return 0
    if not args.prepare and args.target_index is None:
        parser.error('Choose --prepare, --target-index, or --summarize-only.')
    write_json(root/'protocol.json',protocol) if not (root/'protocol.json').exists() else None
    if json.loads((root/'protocol.json').read_text()) != protocol:
        raise RuntimeError('Output belongs to a different protocol.')
    try:
        prepare(args,root,protocol) if args.prepare else run_target(args,root,protocol)
    except SliceExpired:
        print(json.dumps(dict(event='slice_checkpointed',target_index=args.target_index)),flush=True)
        return 75
    except BaseException:
        output = root/'source' if args.prepare else root/('target-'+str(args.target_index).zfill(2))
        write_json(output/'status.json',dict(phase='failed',traceback=traceback.format_exc()))
        raise
    return 0


if __name__ == '__main__':
    sys.exit(main())
