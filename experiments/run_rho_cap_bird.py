"""Rerun the failed bird lambda-1e-7 condition with an authorized rho ceiling."""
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
from experiments.compare_defenses import load_state, write_json, target_confidence
from experiments.run_bilevel_trials import SliceExpired, make_config
from experiments.run_bilevel_overnight import slice_outcome
from experiments.run_small_lambda import SmallLambdaTrials, verify_inputs
from experiments.run_small_lambda import validate_protocol as validate_fixed_protocol
from forest.victims.models import get_model


def validate_protocol(protocol, expected_limit=None):
    limit = protocol['rho_control']['limit']
    if (protocol['lambdas'] != [1e-7] or protocol['victim_seeds'] != [18001] or
            protocol['case_keys'] != [3800000000] or protocol['victim_models'] != 2 or
            protocol['new_victim_trainings'] != 1 or protocol['reused_undefended_models'] != 1 or
            limit not in (1., 10.) or (expected_limit is not None and limit != expected_limit) or
            protocol['rho_control'] != dict(limit=limit, lambda_ceiling=1e-7,
                mode='shrink-only', coefficient_gradient='detached', bound='applied FP32 increment') or
            protocol['optimizer']['adaptive_lambda'] is not True):
        raise ValueError('Require exactly the original failed bird condition and the requested rho cap (1 or 10).')
    # Reuse all original dataset/model/optimizer/penalty checks. Only the
    # authorized adaptive weighting and declared run count differ.
    original = copy.deepcopy(protocol)
    original.update(lambdas=[1e-7, 1e-6, 1e-5], victim_models=4, new_victim_trainings=3)
    original['optimizer']['adaptive_lambda'] = False
    validate_fixed_protocol(original)


def audit_gradient_journal(path, limit=1.):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r['global_step'] for r in rows] == list(range(1, len(rows)+1))
    epochs = {}
    for row in rows:
        m = row['metrics']
        if m['rho_applied'] > limit or not 0 <= m['lambda_effective'] <= 1e-7:
            raise RuntimeError('Gradient journal violates the declared rho/lambda bound.')
        epochs.setdefault(row['epoch'], []).append(m)
    return dict(rho_limit=limit, updates=len(rows), maximum_rho=max((r['metrics']['rho_applied'] for r in rows), default=0.),
        cap_fraction=sum(r['metrics']['rho_cap_active'] for r in rows)/max(1, len(rows)),
        epochs=[dict(epoch=e, updates=len(ms), maximum_rho=max(m['rho_applied'] for m in ms),
                     maximum_uncontrolled_rho=max(m['rho_uncontrolled'] for m in ms),
                     mean_lambda=sum(m['lambda_effective'] for m in ms)/len(ms),
                     cap_fraction=sum(m['rho_cap_active'] for m in ms)/len(ms))
                for e, ms in sorted(epochs.items())])


def baseline_confidence_probe(experiment):
    """Add both class confidences using the unchanged baseline checkpoint."""
    model = get_model('ResNet18', 'CIFAR10').to(experiment.device)
    model.load_state_dict(load_state(experiment.source/'models/trial-0-standard.pt'))
    model.eval()
    case = experiment.cases[0]
    start = case['target_id']//256*256
    with torch.no_grad():
        logits = model(experiment.test_images[start:start+256]).float()[case['target_id']-start]
    confidence = target_confidence(logits, case['true_label'], case['intended_label'])
    original = experiment.baseline['target']
    if confidence['predicted_label'] != original['predicted_label']:
        raise RuntimeError('Cached baseline target prediction changed on re-evaluation.')
    baseline = copy.deepcopy(experiment.baseline)
    for target in [baseline['target'], *baseline.get('targets', [])]:
        if target['target_id'] == case['target_id']:
            target.update(confidence)
    baseline['confidence_evaluation'] = dict(source='Unchanged cached checkpoint; original 256-image evaluation block.',
        retrained=False, original_intended_probability=original['intended_probability'])
    del model
    torch.cuda.empty_cache()
    return baseline


def main(default_protocol='experiments/protocols/bilevel-rho-cap-bird.json',
         default_output='artifacts/bilevel-rho-cap-bird', expected_limit=1.):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', default=default_protocol)
    parser.add_argument('--output', default=default_output)
    parser.add_argument('--data', default='~/data')
    parser.add_argument('--slice-seconds', type=float, default=6000.)
    args = parser.parse_args()
    protocol = json.loads(Path(args.protocol).read_text())
    validate_protocol(protocol, expected_limit)
    root = Path(args.output)
    hard_stop = datetime.fromisoformat(protocol['hard_stop_utc']).timestamp()
    if time.time() >= hard_stop-180:
        write_json(root/'status.json', dict(phase='deadline_reached', hard_stop_utc=protocol['hard_stop_utc']))
        return 0
    try:
        source = Path(protocol['baseline_directory']).expanduser().resolve()
        manifest, baseline = verify_inputs(protocol, source)
        reference = protocol['fixed_failure_reference']
        reference_path = Path(reference['directory']).expanduser()/reference['file']
        if hashlib.sha256(reference_path.read_bytes()).hexdigest() != reference['sha256']:
            raise RuntimeError('The original fixed-lambda failure record changed.')
        failed = json.loads(reference_path.read_text())
        if (failed['status'] != 'numerical_failure' or failed['seed'] != 18001 or
                failed['case_key'] != 3800000000 or failed['lambda_weight'] != 1e-7):
            raise RuntimeError('Original failed-run reference identity mismatch.')
        write_json(root/'fixed_lambda_reference.json', failed)
        if torch.__version__ != manifest['torch']:
            raise RuntimeError('PyTorch differs from the fixed-lambda reference environment.')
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
        experiment.deadline = min(experiment.deadline, time.monotonic()+max(0, hard_stop-time.time()))
        experiment.run_cached()
        journal = root/'gradients/trial-0-lambda-1e-07.jsonl'
        if journal.exists():
            summary = audit_gradient_journal(journal, config.rho_limit)
            completed = json.loads((root/'runs/trial-0-lambda-1e-07.json').read_text())
            if completed['status'] == 'complete' and summary['updates'] != 40*391:
                raise RuntimeError('Completed model lacks a full 40-epoch gradient journal.')
            write_json(root/'rho_summary.json', summary)
    except SliceExpired:
        phase, code = slice_outcome(hard_stop, time.time())
        write_json(root/'status.json', dict(phase=phase, hard_stop_utc=protocol['hard_stop_utc'],
            reason='Exact checkpoint saved; continue within this experiment deadline.'))
        return code
    except BaseException:
        write_json(root/'status.json', dict(phase='failed', traceback=traceback.format_exc()))
        raise
    return 0


if __name__ == '__main__':
    sys.exit(main())
