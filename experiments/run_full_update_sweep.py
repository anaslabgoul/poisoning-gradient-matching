"""Cap CE+lambda*last-weight-consistency SGD updates; no separate penalty cap."""
import argparse
import copy
import csv
import json
import math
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
    caps = protocol['optimizer_update_control']['caps']
    controls = [dict(name='trial-0-update-'+str(cap)+'-ce-only', lambda_weight=None,
                     update_cap=cap) for cap in caps]
    defended = [dict(name='trial-0-update-'+str(cap)+'-lambda-'+str(weight),
                     lambda_weight=weight, update_cap=cap)
                for weight in protocol['lambdas'] for cap in caps]
    return defended+controls


def validate_protocol(protocol):
    original = copy.deepcopy(protocol)
    original.update(victim_models=9, new_victim_trainings=8)
    original['optimizer']['update_rescaling'] = False
    validate_last_layer(original)
    control = protocol['optimizer_update_control']
    if (control['caps'] != [.1, 1., 10.] or
            control['bound'] != 'Global L2 norm of actual stored parameter displacement' or
            control['scope'] != 'Complete CE + lambda*R update including Nesterov momentum and weight decay' or
            control['momentum_policy'] != 'Unscaled standard SGD recurrence in FP64; cap the parameter displacement only' or
            protocol['optimizer']['update_rescaling'] is not True or
            protocol['new_victim_trainings'] != 27 or protocol['victim_models'] != 28 or
            protocol['capped_ce_controls'] != 3 or len(conditions(protocol)) != 27):
        raise ValueError('Require eight lambdas x three complete-update caps, three CE controls and one cached baseline.')


def audit_updates(path, cap, complete=False):
    count, clipped, zero = 0, 0, 0
    maximum, nominal, minimum_scale = 0., 0., 1.
    for line in path.read_text().splitlines():
        row = json.loads(line)
        count += 1
        if row['global_step'] != count:
            raise RuntimeError('Missing or duplicated applied-update journal step.')
        metrics = row['metrics']
        if (any(not math.isfinite(v) for v in metrics.values() if isinstance(v,(int,float))) or
                metrics['update_cap'] != cap or not 0 <= metrics['update_applied_norm'] <= cap or
                not 0 <= metrics['update_scale'] <= 1):
            raise RuntimeError('Complete-update journal contains a nonfinite value or cap violation.')
        maximum = max(maximum, metrics['update_applied_norm'])
        nominal = max(nominal, metrics['update_proposed_norm'])
        minimum_scale = min(minimum_scale, metrics['update_scale'])
        clipped += int(metrics['update_cap_active'])
        zero += int(metrics['update_applied_norm']==0.)
    if complete and count != 40*391:
        raise RuntimeError('Completed model must have all 15,640 bounded optimizer updates.')
    return dict(updates=count, maximum_applied_update=maximum, maximum_proposed_update=nominal,
        capped_updates=clipped, cap_fraction=clipped/max(1,count), minimum_scale=minimum_scale,
        zero_updates=zero, bound_violations=0)


def comparison_rows(protocol, records):
    by_name = {record['name']:record for record in records}
    specs = [dict(name='trial-0-standard',lambda_weight=None,update_cap=None)]+conditions(protocol)
    rows = []
    for spec in specs:
        record = by_name.get(spec['name'], {})
        complete = record.get('status')=='complete'
        target, audit = record.get('target') or {}, record.get('update_audit') or {}
        rows.append(dict(name=spec['name'],lambda_weight=spec['lambda_weight'],update_cap=spec['update_cap'],
            seed=18001,target_id=7171,true_label='bird',false_label='airplane',status=record.get('status','pending'),
            test_accuracy=record.get('clean_test_accuracy') if complete else None,
            full_test_accuracy=record.get('full_test_accuracy') if complete else None,
            true_label_probability=target.get('true_probability') if complete else None,
            false_label_probability=target.get('intended_probability') if complete else None,
            predicted_label=target.get('predicted_label') if complete else None,
            attack_success=record.get('attack_success') if complete else None,
            train_seconds=record.get('train_seconds') if complete else None,
            max_applied_update=audit.get('maximum_applied_update'),cap_fraction=audit.get('cap_fraction'),
            minimum_update_scale=audit.get('minimum_scale'),zero_updates=audit.get('zero_updates'),
            journal_updates=audit.get('updates'),error=record.get('error'),
            first_failed_epoch=record.get('epoch') if record.get('status')=='numerical_failure' else None,
            first_failed_batch=record.get('offset',0)//128+1 if record.get('status')=='numerical_failure' else None))
    return rows


class FullUpdateTrials(BilevelTrials):
    def __init__(self, config, protocol, slice_seconds, source, baseline):
        self.source, self.baseline = source, baseline
        super().__init__(config, protocol, slice_seconds)

    def poison_path(self, case):
        return self.source/'poisons'/(str(case['key'])+'.pt')

    def summarize_trials(self):
        records = [json.loads(path.read_text()) for path in sorted((self.out/'runs').glob('trial-*.json'))]
        specs = {spec['name']:spec for spec in conditions(self.protocol)}
        for record in records:
            if record['name']=='trial-0-standard':
                continue
            spec = specs.get(record['name'])
            if (spec is None or record['lambda_weight'] != spec['lambda_weight'] or
                    record.get('optimizer_update_cap') != spec['update_cap'] or
                    record['seed'] != 18001 or record['target_id'] != 7171):
                raise RuntimeError('Stored result does not match its fixed cap/lambda identity.')
        expected = self.protocol['victim_models']
        result = dict(attempted=len(records),expected=expected,all_attempted=len(records)==expected,
            all_succeeded=len(records)==expected and all(r['status']=='complete' for r in records),
            records=records,interpretation=self.protocol['inference'])
        write_json(self.out/'results.json',result)
        rows = comparison_rows(self.protocol,records)
        write_json(self.out/'comparison.json',dict(target_id=7171,seed=18001,true_label='bird',false_label='airplane',
            accuracy_images=9999,full_test_accuracy_images=10000,probability_units='fraction in [0,1]',
            control=self.protocol['optimizer_update_control'],rows=rows))
        temporary = self.out/'comparison.csv.tmp'
        with temporary.open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        temporary.replace(self.out/'comparison.csv')
        return result

    def run_cached(self):
        baseline=copy.deepcopy(self.baseline)
        baseline.update(reused_from=str(self.source/'runs/trial-0-standard.json'),
            cached_model_sha256=self.protocol['frozen_files']['models/trial-0-standard.pt'])
        write_json(self.out/'runs/trial-0-standard.json',baseline)
        self.summarize_trials()
        case=self.cases[0];poison=load_state(self.poison_path(case))
        if poison['poison_ids'].tolist()!=case['poison_ids'] or int(poison['target_id'])!=7171:
            raise RuntimeError('Frozen poison target or training row alignment changed.')
        write_json(self.out/'inputs_verified.json',dict(frozen_files=self.protocol['frozen_files'],
            baseline_reused=True,new_poison_generation=False,source_retraining=False,
            optimizer_update_control=self.protocol['optimizer_update_control']))
        for spec in conditions(self.protocol):
            self.config.optimizer_update_cap=spec['update_cap']
            record=self.train_condition(spec['name'],18001,spec['lambda_weight'],case,poison['delta'])
            journal=self.out/'gradients'/(spec['name']+'.jsonl')
            audit=audit_updates(journal,spec['update_cap'],record['status']=='complete')
            record['update_audit']=audit
            write_json(self.out/'runs'/(spec['name']+'.json'),record)
            self.summarize_trials()
        final=self.summarize_trials()
        write_json(self.out/'status.json',dict(phase='complete' if final['all_succeeded'] else 'complete_with_failures',
            attempted=final['attempted'],expected=final['expected'],new_defended_trainings=24,
            new_capped_ce_trainings=3,cached_baselines=1))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol',default='experiments/protocols/full-update-bird-sweep.json')
    parser.add_argument('--output',default='artifacts/full-update-bird-sweep')
    parser.add_argument('--data',default='~/data')
    parser.add_argument('--slice-seconds',type=float,default=6000.)
    args=parser.parse_args();protocol=json.loads(Path(args.protocol).read_text());validate_protocol(protocol)
    root=Path(args.output)
    try:
        source=Path(protocol['baseline_directory']).expanduser().resolve()
        manifest,baseline=verify_inputs(protocol,source);case=manifest['cases'][0]
        if (len(manifest['cases'])!=1 or case['target_id']!=7171 or
                (case['true_label'],case['intended_label'])!=(2,0) or len(case['poison_ids'])!=500):
            raise RuntimeError('Frozen bird target, labels or poison count changed.')
        if torch.__version__!=manifest['torch']:
            raise RuntimeError('PyTorch differs from the saved benchmark.')
        config=make_config(args,protocol)
        config.fixed_cases=copy.deepcopy(manifest['cases'])
        config.regularizer_samples,config.gradient_scope=8,'last-weight'
        config.optimizer_update_cap=None
        config.gradient_diagnostics=config.update_diagnostics=config.validate_buffers=True
        config.log_target_confidences=config.save_failure_checkpoint=config.log_gradient_every_batch=True
        experiment=FullUpdateTrials(config,protocol,args.slice_seconds,source,baseline)
        experiment.baseline=baseline_confidence_probe(experiment)
        experiment.manifest['confidence']=dict(log_base='e',classes=list(experiment.full_validset.classes))
        write_json(root/'manifest.json',experiment.manifest)
        experiment.run_cached()
    except SliceExpired:
        write_json(root/'status.json',dict(phase='checkpointed',
            reason='Exact model, FP64 momentum, scheduler, minibatch and RNG checkpoint saved.'))
        return 75
    except BaseException:
        write_json(root/'status.json',dict(phase='failed',traceback=traceback.format_exc()))
        raise
    return 0


if __name__=='__main__':
    sys.exit(main())
