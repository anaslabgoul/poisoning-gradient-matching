"""One matched victim: bird rho=100, or frozen dog rho=1/10/100."""
import argparse
import copy
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import traceback

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.compare_defenses import write_json
from experiments.run_bilevel_trials import SliceExpired, make_config
from experiments.run_bilevel_overnight import slice_outcome
from experiments.run_dog_tiny_lambdas import validate_protocol as validate_dog
from experiments.run_dog_tiny_lambdas import verify_inputs as verify_dog
from experiments.run_rho_cap_bird import audit_gradient_journal, baseline_confidence_probe
from experiments.run_small_lambda import SmallLambdaTrials, verify_inputs as verify_bird
from experiments.run_small_lambda import validate_protocol as validate_bird


def validate_protocol(protocol):
    cases = protocol['case_keys']
    limit = protocol['rho_control']['limit']
    bird = cases == [3800000000]
    dog = cases == [2000000000]
    if (not (bird or dog) or limit not in ((100.,) if bird else (1., 10., 100.)) or
            protocol['lambdas'] != [1e-7] or protocol['victim_seeds'] != [18001] or
            protocol['victim_models'] != 2 or protocol['new_victim_trainings'] != 1 or
            protocol['reused_undefended_models'] != 1 or
            protocol['fixed_target_id'] != (7171 if bird else 8745) or
            protocol['surrogate_seed'] != 314159 or
            protocol['rho_control'] != dict(limit=limit, lambda_ceiling=1e-7,
                mode='shrink-only', coefficient_gradient='detached', bound='applied FP32 increment') or
            protocol['optimizer']['adaptive_lambda'] is not True):
        raise ValueError('Only bird rho=100 and dog rho=1/10/100, seed 18001, lambda ceiling 1e-7 are authorized.')
    original = copy.deepcopy(protocol)
    original['optimizer']['adaptive_lambda'] = False
    if bird:
        original.update(lambdas=[1e-7, 1e-6, 1e-5], victim_models=4, new_victim_trainings=3)
        validate_bird(original)
        canonical_path = 'experiments/protocols/bilevel-rho-cap-10-bird.json'
    else:
        original.update(lambdas=[1e-11, 1e-12], victim_models=3, new_victim_trainings=2)
        validate_dog(original)
        canonical_path = 'experiments/protocols/bilevel-dog-tiny-lambdas.json'
    canonical = json.loads(Path(canonical_path).read_text())
    for key in ['attack', 'defense', 'frozen_files', 'baseline_directory']:
        if protocol[key] != canonical[key]:
            raise ValueError('The original case assets and scientific settings must remain unchanged: '+key)


def verify_failure_reference(protocol):
    reference = protocol['fixed_failure_reference']
    path = Path(reference['directory']).expanduser()/reference['file']
    if hashlib.sha256(path.read_bytes()).hexdigest() != reference['sha256']:
        raise RuntimeError('The original fixed-lambda failure record changed.')
    failed = json.loads(path.read_text())
    expected = dict(status='numerical_failure', seed=18001, lambda_weight=1e-7,
                    case_key=protocol['case_keys'][0], target_id=protocol['fixed_target_id'])
    if any(failed.get(key) != value for key, value in expected.items()):
        raise RuntimeError('Original failed-run reference identity mismatch.')
    return failed


def verify_cached_inputs(protocol, source):
    if protocol['case_keys'] == [3800000000]:
        manifest, baseline = verify_bird(protocol, source)
        identity = None
        labels = (2, 0)
    else:
        # Compare against the fixed-lambda source settings; adaptive weighting
        # is the declared change, not a mutation of the original source.
        fixed = copy.deepcopy(protocol)
        fixed['optimizer']['adaptive_lambda'] = False
        manifest, baseline, identity = verify_dog(fixed, source)
        labels = (5, 6)
    case = manifest['cases'][0]
    if (len(manifest['cases']) != 1 or case['key'] != protocol['case_keys'][0] or
            case['target_id'] != protocol['fixed_target_id'] or
            (case['true_label'], case['intended_label']) != labels or len(case['poison_ids']) != 500):
        raise RuntimeError('The frozen target, classes or poison count changed.')
    return manifest, baseline, identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', required=True)
    parser.add_argument('--output', required=True)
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
        manifest, baseline, identity = verify_cached_inputs(protocol, source)
        write_json(root/'fixed_lambda_reference.json', verify_failure_reference(protocol))
        if torch.__version__ != manifest['torch']:
            raise RuntimeError('PyTorch differs from the frozen source environment.')
        config = make_config(args, protocol)
        config.fixed_cases = manifest['cases']
        config.regularizer_samples = 8
        config.gradient_diagnostics = config.update_diagnostics = config.validate_buffers = True
        config.log_target_confidences = config.save_failure_checkpoint = True
        config.rho_limit = protocol['rho_control']['limit']
        config.log_gradient_every_batch = True
        experiment = SmallLambdaTrials(config, protocol, args.slice_seconds, source, baseline)
        experiment.baseline = baseline_confidence_probe(experiment)
        experiment.manifest['rho_control'] = protocol['rho_control']
        experiment.manifest['confidence'] = dict(log_base='e', classes=list(experiment.full_validset.classes))
        write_json(root/'manifest.json', experiment.manifest)
        if identity is not None:
            write_json(root/'case.json', identity)
        experiment.deadline = min(experiment.deadline, time.monotonic()+max(0, hard_stop-time.time()))
        experiment.run_cached()
        journal = root/'gradients/trial-0-lambda-1e-07.jsonl'
        if journal.exists():
            for line in journal.read_text().splitlines():
                metrics = json.loads(line)['metrics']
                if any(not math.isfinite(v) for v in metrics.values() if isinstance(v, (int, float))):
                    raise RuntimeError('Nonfinite metrics in the committed gradient journal.')
            summary = audit_gradient_journal(journal, config.rho_limit)
            completed = json.loads((root/'runs/trial-0-lambda-1e-07.json').read_text())
            if completed['status'] == 'complete' and summary['updates'] != 40*391:
                raise RuntimeError('Completed model lacks a full 40-epoch gradient journal.')
            write_json(root/'rho_summary.json', summary)
    except SliceExpired:
        phase, code = slice_outcome(hard_stop, time.time())
        write_json(root/'status.json', dict(phase=phase, hard_stop_utc=protocol['hard_stop_utc'],
            reason='Exact checkpoint saved; continue only within the overnight cutoff.'))
        return code
    except BaseException:
        write_json(root/'status.json', dict(phase='failed', traceback=traceback.format_exc()))
        raise
    return 0


if __name__ == '__main__':
    sys.exit(main())
