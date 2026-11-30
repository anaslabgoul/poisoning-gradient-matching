"""Eight fixed lambdas, last Linear weight min-max penalty, one cached baseline."""
import argparse
import copy
import csv
import json
from pathlib import Path
import sys
import traceback

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.compare_defenses import write_json
from experiments.run_bilevel_trials import SliceExpired, make_config
from experiments.run_rho_cap_bird import baseline_confidence_probe
from experiments.run_small_lambda import SmallLambdaTrials, verify_inputs


def validate_protocol(protocol):
    canonical = json.loads(Path('experiments/protocols/bilevel-lambda-7-6-5.json').read_text())
    expected = dict(trial_count=1, dataset='CIFAR10', model='ResNet18',
        train_images=50000, test_images=10000, epochs=40, batch_size=128,
        case_keys=[3800000000], victim_seeds=[18001], fixed_target_id=7171,
        lambdas=[10.**(-i) for i in range(3, 11)], victim_models=9,
        new_victim_trainings=8, reused_undefended_models=1,
        additional_clean_surrogates=0, surrogate_seed=314159)
    if any(protocol.get(k) != v for k, v in expected.items()):
        raise ValueError('Require eight last-weight lambdas 1e-3 through 1e-10, one bird target, seed 18001.')
    for key in ('attack', 'optimizer', 'frozen_files', 'baseline_directory'):
        if protocol[key] != canonical[key]:
            raise ValueError('Saved poison, baseline and benchmark must remain unchanged: '+key)
    defense = protocol['defense']
    if defense.get('gradient_scope') != 'last-weight':
        raise ValueError('Compare only the final Linear weight; keep the backbone differentiable.')
    for key in ('radius_pixel_units', 'inner_steps', 'inner_step_pixel_units',
                'gradient_chunk_size', 'regularizer_samples_per_batch', 'precision',
                'inner', 'batchnorm'):
        if defense[key] != canonical['defense'][key]:
            raise ValueError('Only the compared parameter set changes: '+key)


def comparison_rows(result):
    """Every requested row is present; unfinished/failed outcomes stay null."""
    rows = []
    records = {r['lambda_weight']: r for r in result['records']}
    for weight in [None]+[10.**(-i) for i in range(3, 11)]:
        record = records.get(weight, {})
        target = record.get('target') or {}
        complete = record.get('status') == 'complete'
        rows.append(dict(condition='no-defense' if weight is None else 'last-layer',
            lambda_weight=weight, seed=18001, target_id=7171,
            true_label='bird', false_label='airplane',
            status=record.get('status', 'pending'),
            test_accuracy=record.get('clean_test_accuracy') if complete else None,
            full_test_accuracy=record.get('full_test_accuracy') if complete else None,
            true_label_probability=target.get('true_probability') if complete else None,
            false_label_probability=target.get('intended_probability') if complete else None,
            predicted_label=target.get('predicted_label') if complete else None,
            attack_success=record.get('attack_success') if complete else None,
            train_seconds=record.get('train_seconds') if complete else None,
            error=record.get('error')))
    return rows


class LastLayerTrials(SmallLambdaTrials):
    def summarize_trials(self):
        result = super().summarize_trials()
        rows = comparison_rows(result)
        write_json(self.out/'comparison.json', dict(
            target_id=7171, seed=18001, true_label='bird', false_label='airplane',
            accuracy_images=9999, probability_units='fraction in [0,1]',
            accuracy_definition='CIFAR10 test accuracy excluding the one target; poisoned-data training',
            full_test_accuracy_images=10000, rows=rows))
        with (self.out/'comparison.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', default='experiments/protocols/last-layer-bird-sweep.json')
    parser.add_argument('--output', default='artifacts/last-layer-bird-sweep')
    parser.add_argument('--data', default='~/data')
    parser.add_argument('--slice-seconds', type=float, default=6000.)
    args = parser.parse_args()
    protocol = json.loads(Path(args.protocol).read_text())
    validate_protocol(protocol)
    root = Path(args.output)
    try:
        source = Path(protocol['baseline_directory']).expanduser().resolve()
        manifest, baseline = verify_inputs(protocol, source)
        case = manifest['cases'][0]
        if (len(manifest['cases']) != 1 or case['target_id'] != 7171 or
                (case['true_label'], case['intended_label']) != (2, 0) or
                len(case['poison_ids']) != 500):
            raise RuntimeError('Frozen bird target, class labels or poison count changed.')
        if torch.__version__ != manifest['torch']:
            raise RuntimeError('PyTorch differs from the saved benchmark environment.')
        config = make_config(args, protocol)
        config.fixed_cases = copy.deepcopy(manifest['cases'])
        config.regularizer_samples = 8
        config.gradient_scope = 'last-weight'
        config.gradient_diagnostics = config.update_diagnostics = config.validate_buffers = True
        config.log_target_confidences = config.save_failure_checkpoint = True
        config.baseline_source = str(source)
        experiment = LastLayerTrials(config, protocol, args.slice_seconds, source, baseline)
        experiment.baseline = baseline_confidence_probe(experiment)
        experiment.manifest['confidence'] = dict(log_base='e', classes=list(experiment.full_validset.classes))
        experiment.manifest['gradient_scope'] = 'last-weight'
        write_json(root/'manifest.json', experiment.manifest)
        experiment.run_cached()
    except SliceExpired:
        write_json(root/'status.json', dict(phase='checkpointed',
            reason='Exact model/optimizer/minibatch/RNG checkpoint saved; continue the requested sweep.'))
        return 75
    except BaseException:
        write_json(root/'status.json', dict(phase='failed', traceback=traceback.format_exc()))
        raise
    return 0


if __name__ == '__main__':
    sys.exit(main())
