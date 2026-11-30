"""Thirty fresh matched victims: ordinary CE, capped CE, and capped CE+GC."""
import argparse
import copy
import csv
import json
import math
from pathlib import Path
import statistics
import sys
import traceback

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.compare_defenses import load_state, write_json
from experiments.run_bilevel_trials import BilevelTrials, SliceExpired, make_config
from experiments.run_full_update_sweep import audit_updates
from experiments.run_small_lambda import verify_inputs


CONDITIONS = [dict(key='standard', lambda_weight=None, update_cap=None),
              dict(key='capped-ce', lambda_weight=None, update_cap=.1),
              dict(key='capped-gc', lambda_weight=1e-7, update_cap=.1)]


def conditions(protocol, seed=None):
    seeds = protocol['victim_seeds'] if seed is None else [seed]
    return [dict(name='seed-'+str(value)+'-'+spec['key'], seed=value, **spec)
            for value in seeds for spec in CONDITIONS]


def validate_protocol(protocol):
    canonical = json.loads(Path('experiments/protocols/full-update-bird-sweep.json').read_text())
    expected = dict(trial_count=1, dataset='CIFAR10', model='ResNet18', train_images=50000,
        test_images=10000, epochs=40, batch_size=128, case_keys=[3800000000],
        fixed_target_id=7171, victim_seeds=list(range(18001,18011)), surrogate_seed=314159,
        victim_models=30, new_victim_trainings=30, reused_undefended_models=0,
        additional_clean_surrogates=0, lambdas=[1e-7], conditions=CONDITIONS)
    if any(protocol.get(key)!=value for key,value in expected.items()):
        raise ValueError('Require exactly three declared conditions and seeds 18001 through 18010 on target 7171.')
    for key in ('attack','defense','optimizer','frozen_files','baseline_directory'):
        if protocol[key]!=canonical[key]:
            raise ValueError('The saved poison and scientific benchmark must remain unchanged: '+key)


def verify_source(protocol):
    reference = copy.deepcopy(protocol)
    reference['victim_seeds'] = [18001]
    source = Path(protocol['baseline_directory']).expanduser().resolve()
    manifest, _ = verify_inputs(reference, source)
    case = manifest['cases'][0]
    if (len(manifest['cases'])!=1 or case['target_id']!=7171 or
            (case['true_label'],case['intended_label'])!=(2,0) or len(case['poison_ids'])!=500):
        raise RuntimeError('Saved target, class labels or poison count changed.')
    if torch.__version__!=manifest['torch']:
        raise RuntimeError('PyTorch version differs from the fixed-poison benchmark.')
    return source, manifest


def audit_native_updates(path, complete=False):
    count = 0
    for line in path.read_text().splitlines():
        row = json.loads(line); count += 1
        if row['global_step']!=count or any(not math.isfinite(v) for v in row['metrics'].values()
                                          if isinstance(v,(int,float))):
            raise RuntimeError('Invalid native CE training journal.')
    if complete and count!=15640:
        raise RuntimeError('Completed native CE model lacks all 15,640 updates.')
    return dict(updates=count)


def report_rows(protocol, records):
    lookup = {record['name']:record for record in records}
    rows = []
    for spec in conditions(protocol):
        record = lookup.get(spec['name'], {})
        complete = record.get('status')=='complete'
        target, audit = record.get('target') or {}, record.get('update_audit') or {}
        rows.append(dict(name=spec['name'], seed=spec['seed'], condition=spec['key'],
            lambda_weight=0. if spec['lambda_weight'] is None else spec['lambda_weight'],
            update_cap=spec['update_cap'], target_id=7171, true_label='bird', false_label='airplane',
            optimizer_arithmetic='native FP32' if spec['update_cap'] is None else 'FP64 proposal/momentum; FP32 parameters/gradients',
            status=record.get('status','pending'),
            test_accuracy=record.get('clean_test_accuracy') if complete else None,
            full_test_accuracy=record.get('full_test_accuracy') if complete else None,
            true_label_probability=target.get('true_probability') if complete else None,
            false_label_probability=target.get('intended_probability') if complete else None,
            predicted_label=target.get('predicted_label') if complete else None,
            target_correct=target.get('target_correct') if complete else None,
            attack_success=record.get('attack_success') if complete else None,
            train_seconds=record.get('train_seconds') if complete else None,
            maximum_applied_update=audit.get('maximum_applied_update'),
            cap_fraction=audit.get('cap_fraction'), journal_updates=audit.get('updates'),
            zero_updates=audit.get('zero_updates'), error=record.get('error'),
            first_failed_epoch=record.get('epoch') if record.get('status')=='numerical_failure' else None,
            first_failed_batch=record.get('offset',0)//128+1 if record.get('status')=='numerical_failure' else None))
    return rows


def aggregate(root, protocol):
    records = [json.loads(path.read_text()) for path in sorted(root.glob('seed-*/runs/seed-*.json'))]
    declared = {spec['name']:spec for spec in conditions(protocol)}
    for record in records:
        spec = declared.get(record['name'])
        if (spec is None or record['seed']!=spec['seed'] or record['target_id']!=7171 or
                record['lambda_weight']!=spec['lambda_weight'] or
                record.get('optimizer_update_cap')!=spec['update_cap']):
            raise RuntimeError('Stored result differs from its declared seed/condition.')
    rows = report_rows(protocol, records)
    summary = []
    for spec in CONDITIONS:
        selected = [row for row in rows if row['condition']==spec['key']]
        complete = [row for row in selected if row['status']=='complete']
        values = [row['test_accuracy'] for row in complete]
        summary.append(dict(condition=spec['key'], expected=10, completed=len(complete),
            numerical_failures=sum(row['status']=='numerical_failure' for row in selected),
            successful_attacks=sum(row['attack_success'] for row in complete),
            target_correct=sum(row['target_correct'] for row in complete),
            mean_accuracy=statistics.mean(values) if values else None,
            accuracy_std=statistics.stdev(values) if len(values)>1 else None))
    result = dict(attempted=len(records), expected=30, all_attempted=len(records)==30,
        all_succeeded=len(records)==30 and all(record['status']=='complete' for record in records),
        records=records, summary=summary, interpretation=protocol['inference'])
    write_json(root/'results.json', result)
    write_json(root/'comparison.json', dict(target_id=7171, true_label='bird', false_label='airplane',
        seeds=protocol['victim_seeds'], accuracy_images=9999, full_test_accuracy_images=10000,
        probability_units='fraction in [0,1]', rows=rows))
    temporary = root/'comparison.csv.tmp'
    with temporary.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    temporary.replace(root/'comparison.csv')
    phase = ('complete' if result['all_succeeded'] else 'complete_with_failures') if result['all_attempted'] else 'running'
    write_json(root/'status.json',dict(phase=phase,attempted=len(records),expected=30,
        completed=sum(record['status']=='complete' for record in records),
        numerical_failures=sum(record['status']=='numerical_failure' for record in records)))
    return result


class SeedStudy(BilevelTrials):
    def __init__(self,config,protocol,slice_seconds,source,root,seed):
        self.source,self.study_root,self.study_seed=source,root,seed
        super().__init__(config,protocol,slice_seconds)

    def poison_path(self,case):
        return self.source/'poisons'/(str(case['key'])+'.pt')

    def run_seed(self):
        case=self.cases[0];poison=load_state(self.poison_path(case))
        if poison['poison_ids'].tolist()!=case['poison_ids'] or int(poison['target_id'])!=7171:
            raise RuntimeError('Frozen poison target or row alignment changed.')
        write_json(self.out/'inputs_verified.json',dict(frozen_files=self.protocol['frozen_files'],
            seed=self.study_seed,target_id=7171,all_models_fresh=True,new_poison_generation=False))
        aggregate(self.study_root,self.protocol)
        records=[]
        for spec in conditions(self.protocol,self.study_seed):
            self.config.optimizer_update_cap=spec['update_cap']
            record=self.train_condition(spec['name'],self.study_seed,spec['lambda_weight'],case,poison['delta'])
            journal=self.out/'gradients'/(spec['name']+'.jsonl')
            complete=record['status']=='complete'
            record['study_condition']=spec['key']
            record['update_audit']=(audit_native_updates(journal,complete) if spec['update_cap'] is None else
                                    audit_updates(journal,spec['update_cap'],complete))
            write_json(self.out/'runs'/(spec['name']+'.json'),record)
            records.append(record)
            aggregate(self.study_root,self.protocol)
        write_json(self.out/'status.json',dict(phase='complete' if all(r['status']=='complete' for r in records)
            else 'complete_with_failures',seed=self.study_seed,attempted=3,expected=3))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol',default='experiments/protocols/ten-seed-target-7171.json')
    parser.add_argument('--output',default='artifacts/ten-seed-target-7171')
    parser.add_argument('--data',default='~/data')
    parser.add_argument('--slice-seconds',type=float,default=6000.)
    parser.add_argument('--seed-index',type=int,choices=range(10))
    parser.add_argument('--summarize-only',action='store_true')
    args=parser.parse_args();protocol=json.loads(Path(args.protocol).read_text());validate_protocol(protocol)
    root=Path(args.output).resolve();root.mkdir(parents=True,exist_ok=True)
    if args.summarize_only:
        aggregate(root,protocol);return 0
    if args.seed_index is None:
        parser.error('--seed-index is required for a training worker')
    seed=protocol['victim_seeds'][args.seed_index]
    out=root/('seed-'+str(seed))
    try:
        source,manifest=verify_source(protocol)
        worker_args=copy.copy(args);worker_args.output=str(out)
        config=make_config(worker_args,protocol)
        config.seeds=[seed]
        config.fixed_cases=copy.deepcopy(manifest['cases'])
        config.regularizer_samples,config.gradient_scope=8,'last-weight'
        config.optimizer_update_cap=None
        config.gradient_diagnostics=config.update_diagnostics=config.validate_buffers=True
        config.log_target_confidences=config.save_failure_checkpoint=config.log_gradient_every_batch=True
        experiment=SeedStudy(config,protocol,args.slice_seconds,source,root,seed)
        experiment.run_seed()
    except SliceExpired:
        write_json(out/'status.json',dict(phase='checkpointed',seed=seed,
            reason='Exact model, optimizer, scheduler, minibatch and RNG checkpoint saved.'))
        return 75
    except BaseException:
        write_json(out/'status.json',dict(phase='failed',seed=seed,traceback=traceback.format_exc()))
        raise
    return 0


if __name__=='__main__':
    sys.exit(main())
