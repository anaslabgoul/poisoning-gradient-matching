"""Exactly two smaller lambdas on the frozen dog-to-frog case and baseline."""
import argparse
import copy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.compare_defenses import write_json
from experiments.run_bilevel_trials import SliceExpired, make_config
from experiments.run_bilevel_overnight import slice_outcome
from experiments.run_small_lambda import SmallLambdaTrials
from experiments.run_new_target_lambda_sweep import validate_protocol as validate_original_protocol


def validate_protocol(protocol):
    if (protocol['lambdas'] != [1e-11, 1e-12] or protocol['victim_models'] != 3 or
            protocol['new_victim_trainings'] != 2 or protocol['reused_undefended_models'] != 1 or
            protocol['additional_clean_surrogates'] != 0 or protocol['fixed_target_id'] != 8745):
        raise ValueError('Require only lambda 1e-11 and 1e-12 on the frozen dog case, with one cached baseline.')
    # Apply every original scientific scope check, substituting only the original
    # run counts/lambda list expected by that validator. Actual counts stay above.
    original = copy.deepcopy(protocol)
    original.update(lambdas=[1e-10, 1e-8, 1e-7, 1e-6, 1e-5], victim_models=6,
                    new_victim_trainings=6, reused_undefended_models=0)
    validate_original_protocol(original)


def verify_inputs(protocol, source):
    for relative, expected in protocol['frozen_files'].items():
        if hashlib.sha256((source/relative).read_bytes()).hexdigest() != expected:
            raise RuntimeError('Frozen dog-case asset changed: '+relative)
    manifest = json.loads((source/'manifest.json').read_text())
    identity = json.loads((source/'case.json').read_text())
    baseline = json.loads((source/'runs/trial-0-standard.json').read_text())
    verified = json.loads((source/'inputs_verified.json').read_text())
    expected = dict(dataset='CIFAR10', model='ResNet18', train_size=None, epochs=40,
        batch_size=128, cases=[2000000000], seeds=[18001], precision='fp32',
        eps=16., budget=.01, radius=16., inner_steps=3, regularizer_samples=8)
    if any(manifest['config'].get(k) != v for k, v in expected.items()):
        raise RuntimeError('Frozen dog-case training configuration mismatch.')
    for key in ('attack', 'defense', 'optimizer'):
        if manifest['protocol'][key] != protocol[key]:
            raise RuntimeError('Frozen dog-case scientific settings changed: '+key)
    case = identity['case']
    if (manifest['cases'] != [case] or case['key'] != 2000000000 or case['target_id'] != 8745 or
            case['true_label'] != 5 or case['intended_label'] != 6 or len(case['poison_ids']) != 500 or
            identity['classes'][5:7] != ['dog', 'frog']):
        raise RuntimeError('Frozen dog target, classes or poison IDs mismatch.')
    digest = protocol['frozen_files']['poisons/2000000000.pt']
    if (baseline['status'] != 'complete' or baseline['seed'] != 18001 or
            baseline['case_key'] != 2000000000 or baseline['target_id'] != 8745 or
            not baseline['poisoned'] or len(baseline['history']) != 40 or
            baseline['poison_sha256'] != digest or verified['poison_sha256'] != digest):
        raise RuntimeError('Frozen dog-case undefended baseline identity mismatch.')
    return manifest, baseline, identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', default='experiments/protocols/bilevel-dog-tiny-lambdas.json')
    parser.add_argument('--output', default='artifacts/bilevel-dog-tiny-lambdas')
    parser.add_argument('--data', default='~/data')
    parser.add_argument('--slice-seconds', type=float, default=6000.)
    args = parser.parse_args()
    protocol = json.loads(Path(args.protocol).read_text())
    validate_protocol(protocol)
    root = Path(args.output)
    hard_stop = datetime.fromisoformat(protocol['hard_stop_utc']).timestamp()
    if time.time() >= hard_stop-180:
        write_json(root/'status.json', dict(phase='deadline_reached', hard_stop_utc=protocol['hard_stop_utc']))
        return 0
    try:
        source = Path(protocol['baseline_directory']).expanduser().resolve()
        manifest, baseline, identity = verify_inputs(protocol, source)
        if torch.__version__ != manifest['torch']:
            raise RuntimeError('PyTorch differs from the saved dog-case experiment.')
        config = make_config(args, protocol)
        config.fixed_cases = manifest['cases']
        config.regularizer_samples = 8
        config.gradient_diagnostics = True
        config.update_diagnostics = True
        config.validate_buffers = True
        config.log_target_confidences = True
        config.save_failure_checkpoint = True
        experiment = SmallLambdaTrials(config, protocol, args.slice_seconds, source, baseline)
        experiment.manifest['confidence'] = manifest['confidence']
        write_json(root/'manifest.json', experiment.manifest)
        write_json(root/'case.json', identity)
        experiment.deadline = min(experiment.deadline, time.monotonic()+max(0, hard_stop-time.time()))
        experiment.run_cached()
    except SliceExpired:
        phase, code = slice_outcome(hard_stop, time.time())
        write_json(root/'status.json', dict(phase=phase, hard_stop_utc=protocol['hard_stop_utc'],
            reason='Exact checkpoint saved; resume only within this experiment deadline.'))
        return code
    except BaseException:
        write_json(root/'status.json', dict(phase='failed', traceback=traceback.format_exc()))
        raise
    return 0


if __name__ == '__main__':
    sys.exit(main())
