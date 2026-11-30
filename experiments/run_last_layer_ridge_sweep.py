"""Matched last-layer consistency x explicit weight ridge, plus ridge-only controls."""
import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import sys
import traceback

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.compare_defenses import load_state, write_json
from experiments.run_bilevel_trials import BilevelTrials, SliceExpired, make_config
from experiments.run_last_layer_sweep import validate_protocol as validate_last_layer
from experiments.run_rho_cap_bird import baseline_confidence_probe
from experiments.run_small_lambda import verify_inputs


def conditions(protocol):
    controls = [dict(name='trial-0-ridge-'+str(alpha)+'-only', lambda_weight=None,
                     ridge_weight=alpha) for alpha in protocol['ridge']['coefficients']]
    defended = [dict(name='trial-0-ridge-'+str(alpha)+'-lambda-'+str(weight),
                     lambda_weight=weight, ridge_weight=alpha)
                for weight in protocol['lambdas'] for alpha in protocol['ridge']['coefficients']]
    return controls+defended


def validate_protocol(protocol):
    original = copy.deepcopy(protocol)
    original.update(victim_models=9, new_victim_trainings=8)
    validate_last_layer(original)
    ridge = protocol['ridge']
    if (ridge['coefficients'] != [1e-3, 1e-2] or ridge['scope'] != 'Conv and Linear weights only' or
            ridge['definition'] != 'alpha/2 * sum of squared weights' or
            ridge['additional_to_optimizer_weight_decay'] != 5e-4 or
            protocol['new_victim_trainings'] != 18 or protocol['victim_models'] != 19 or
            protocol['ridge_only_controls'] != 2 or len(conditions(protocol)) != 18):
        raise ValueError('Require two ridge strengths x eight fixed lambdas and two ridge-only controls.')


def report_rows(protocol, records):
    by_name = {record['name']: record for record in records}
    specs = [dict(name='trial-0-standard', lambda_weight=None, ridge_weight=0.)]+conditions(protocol)
    rows = []
    for spec in specs:
        record = by_name.get(spec['name'], {})
        complete = record.get('status') == 'complete'
        target = record.get('target') or {}
        rows.append(dict(name=spec['name'], lambda_weight=spec['lambda_weight'],
            ridge_weight=spec['ridge_weight'], seed=18001, target_id=7171,
            true_label='bird', false_label='airplane', status=record.get('status', 'pending'),
            test_accuracy=record.get('clean_test_accuracy') if complete else None,
            full_test_accuracy=record.get('full_test_accuracy') if complete else None,
            true_label_probability=target.get('true_probability') if complete else None,
            false_label_probability=target.get('intended_probability') if complete else None,
            predicted_label=target.get('predicted_label') if complete else None,
            attack_success=record.get('attack_success') if complete else None,
            train_seconds=record.get('train_seconds') if complete else None,
            first_failed_epoch=record.get('epoch') if record.get('status') == 'numerical_failure' else None,
            first_failed_batch=record.get('offset', 0)//128+1 if record.get('status') == 'numerical_failure' else None,
            error=record.get('error')))
    return rows


class RidgeTrials(BilevelTrials):
    def __init__(self, config, protocol, slice_seconds, source, baseline):
        self.source, self.baseline = source, baseline
        super().__init__(config, protocol, slice_seconds)

    def poison_path(self, case):
        return self.source/'poisons'/(str(case['key'])+'.pt')

    def summarize_trials(self):
        records = [json.loads(path.read_text()) for path in sorted((self.out/'runs').glob('trial-*.json'))]
        specs = {s['name']: s for s in conditions(self.protocol)}
        for record in records:
            if record['name'] == 'trial-0-standard':
                continue
            spec = specs.get(record['name'])
            if (spec is None or record['lambda_weight'] != spec['lambda_weight'] or
                    record.get('ridge_weight') != spec['ridge_weight'] or record['seed'] != 18001 or
                    record['target_id'] != 7171):
                raise RuntimeError('Stored run differs from its fixed ridge/lambda condition.')
        expected = self.protocol['victim_models']
        result = dict(attempted=len(records), expected=expected, all_attempted=len(records)==expected,
            all_succeeded=len(records)==expected and all(r['status']=='complete' for r in records),
            records=records, interpretation=self.protocol['inference'])
        write_json(self.out/'results.json', result)
        rows = report_rows(self.protocol, records)
        write_json(self.out/'comparison.json', dict(target_id=7171, seed=18001,
            true_label='bird', false_label='airplane', accuracy_images=9999,
            full_test_accuracy_images=10000, probability_units='fraction in [0,1]',
            ridge=self.protocol['ridge'], benchmark_weight_decay=5e-4,
            baseline_reused=True, rows=rows))
        temporary = self.out/'comparison.csv.tmp'
        with temporary.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(self.out/'comparison.csv')
        return result

    def run_cached(self):
        baseline = copy.deepcopy(self.baseline)
        baseline.update(reused_from=str(self.source/'runs/trial-0-standard.json'), ridge_weight=0.,
            cached_model_sha256=self.protocol['frozen_files']['models/trial-0-standard.pt'])
        write_json(self.out/'runs/trial-0-standard.json', baseline)
        self.summarize_trials()
        case = self.cases[0]
        poison = load_state(self.poison_path(case))
        if poison['poison_ids'].tolist() != case['poison_ids'] or int(poison['target_id']) != 7171:
            raise RuntimeError('Saved poison target or row alignment changed.')
        write_json(self.out/'inputs_verified.json', dict(frozen_files=self.protocol['frozen_files'],
            baseline_reused=True, new_poison_generation=False, source_retraining=False,
            seed=18001, gradient_scope='last-weight', ridge=self.protocol['ridge']))
        for spec in conditions(self.protocol):
            self.config.ridge_weight = spec['ridge_weight']
            self.train_condition(spec['name'], 18001, spec['lambda_weight'], case, poison['delta'])
            self.summarize_trials()
        final = self.summarize_trials()
        write_json(self.out/'status.json', dict(phase='complete' if final['all_succeeded'] else 'complete_with_failures',
            attempted=final['attempted'], expected=final['expected'], new_defended_trainings=16,
            new_ridge_only_trainings=2, cached_baselines=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', default='experiments/protocols/last-layer-ridge-bird-sweep.json')
    parser.add_argument('--output', default='artifacts/last-layer-ridge-bird-sweep')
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
                (case['true_label'], case['intended_label']) != (2, 0) or len(case['poison_ids']) != 500):
            raise RuntimeError('Saved bird target, class labels or poison count changed.')
        if torch.__version__ != manifest['torch']:
            raise RuntimeError('PyTorch differs from the saved benchmark.')
        config = make_config(args, protocol)
        config.fixed_cases = copy.deepcopy(manifest['cases'])
        config.regularizer_samples, config.gradient_scope, config.ridge_weight = 8, 'last-weight', 0.
        config.gradient_diagnostics = config.update_diagnostics = config.validate_buffers = True
        config.log_target_confidences = config.save_failure_checkpoint = True
        config.baseline_source = str(source)
        experiment = RidgeTrials(config, protocol, args.slice_seconds, source, baseline)
        experiment.baseline = baseline_confidence_probe(experiment)
        experiment.manifest['confidence'] = dict(log_base='e', classes=list(experiment.full_validset.classes))
        write_json(root/'manifest.json', experiment.manifest)
        experiment.run_cached()
    except SliceExpired:
        write_json(root/'status.json', dict(phase='checkpointed',
            reason='Exact model/optimizer/minibatch/RNG checkpoint saved; continue the overnight ridge sweep.'))
        return 75
    except BaseException:
        write_json(root/'status.json', dict(phase='failed', traceback=traceback.format_exc()))
        raise
    return 0


if __name__ == '__main__':
    sys.exit(main())
