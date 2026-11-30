"""Exact paired scope, fresh models, and per-seed reports for the overnight study."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

import torch

from experiments.run_ten_seed_study import (CONDITIONS,SeedStudy,conditions,validate_protocol,
                                           aggregate,report_rows,audit_native_updates)
from experiments.run_bilevel_trials import BilevelTrials


class TenSeedTests(unittest.TestCase):
    def setUp(self):
        self.protocol=json.loads(Path('experiments/protocols/ten-seed-target-7171.json').read_text())

    def test_exact_thirty_fresh_models_and_fixed_parameters(self):
        validate_protocol(self.protocol)
        specs=conditions(self.protocol)
        self.assertEqual(len(specs),30)
        self.assertEqual(len({spec['name'] for spec in specs}),30)
        for seed in range(18001,18011):
            self.assertEqual([s['key'] for s in conditions(self.protocol,seed)],
                             ['standard','capped-ce','capped-gc'])
        self.assertEqual(sum(s['lambda_weight'] is None and s['update_cap'] is None for s in specs),10)
        self.assertEqual(sum(s['update_cap']==.1 for s in specs),20)
        self.assertEqual(self.protocol['reused_undefended_models'],0)
        changed=copy.deepcopy(self.protocol);changed['victim_seeds'][-1]=99999
        with self.assertRaises(ValueError):
            validate_protocol(changed)

    def test_every_seed_trains_its_own_three_models(self):
        with tempfile.TemporaryDirectory() as directory:
            trial=object.__new__(SeedStudy)
            trial.out=Path(directory)/'seed-18005';trial.source=Path(directory)/'saved'
            trial.study_root=Path(directory);trial.study_seed=18005;trial.protocol=self.protocol
            trial.config=SimpleNamespace(optimizer_update_cap=None)
            trial.cases=[dict(key=3800000000,target_id=7171,poison_ids=[1,2])]
            trial.train_condition=Mock(side_effect=lambda name,seed,weight,*args:
                dict(name=name,seed=seed,lambda_weight=weight,status='complete'))
            with patch('experiments.run_ten_seed_study.load_state',return_value=dict(
                    poison_ids=torch.tensor([1,2]),target_id=7171,delta=torch.zeros(2))), \
                 patch('experiments.run_ten_seed_study.aggregate'), \
                 patch('experiments.run_ten_seed_study.audit_native_updates',return_value=dict(updates=15640)), \
                 patch('experiments.run_ten_seed_study.audit_updates',return_value=dict(updates=15640)):
                trial.run_seed()
            self.assertEqual([(call.args[1],call.args[2]) for call in trial.train_condition.call_args_list],
                             [(18005,None),(18005,None),(18005,1e-7)])
            self.assertEqual([call.args[0] for call in trial.train_condition.call_args_list],
                             ['seed-18005-standard','seed-18005-capped-ce','seed-18005-capped-gc'])
            self.assertEqual(len(list((trial.out/'runs').glob('*.json'))),3)

    def test_pending_and_failed_models_are_not_reported_as_successful_defenses(self):
        failure=dict(name='seed-18001-standard',seed=18001,target_id=7171,lambda_weight=None,
            status='numerical_failure',epoch=1,offset=256,error='nonfinite')
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);path=root/'seed-18001/runs';path.mkdir(parents=True)
            (path/'seed-18001-standard.json').write_text(json.dumps(failure))
            result=aggregate(root,self.protocol)
            rows=json.loads((root/'comparison.json').read_text())['rows']
            self.assertEqual(len(rows),30)
            self.assertEqual(result['summary'][0]['numerical_failures'],1)
            self.assertEqual(result['summary'][0]['completed'],0)
            self.assertIsNone(result['summary'][0]['mean_accuracy'])
            self.assertIsNone(rows[0]['attack_success'])
            self.assertIsNone(rows[0]['true_label_probability'])
            self.assertEqual(rows[0]['first_failed_batch'],3)
            self.assertEqual(rows[1]['status'],'pending')

    def test_native_journal_is_audited_without_claiming_a_cap(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'journal.jsonl'
            path.write_text(json.dumps(dict(global_step=1,metrics=dict(classification=2.)))+'\n')
            self.assertEqual(audit_native_updates(path),dict(updates=1))
            with self.assertRaises(RuntimeError):
                audit_native_updates(path,complete=True)

    def test_real_training_modes_share_initialization_batches_and_augmentation_draws(self):
        x=torch.linspace(0.,1.,24).reshape(8,3);y=torch.arange(8)%2
        initials=[];all_draws=[]
        def make_model(*args):
            model=torch.nn.Sequential(torch.nn.Linear(3,4),torch.nn.Tanh(),torch.nn.Linear(4,2))
            initials.append({k:v.detach().clone() for k,v in model.state_dict().items()})
            return model
        with tempfile.TemporaryDirectory() as directory, \
             patch('experiments.run_bilevel_trials.get_model',side_effect=make_model), \
             patch('torch.cuda.reset_peak_memory_stats'), \
             patch('torch.cuda.max_memory_allocated',return_value=0), \
             patch('torch.cuda.get_rng_state_all',return_value=[]), \
             patch('torch.cuda.manual_seed_all'):
            for index,spec in enumerate(CONDITIONS+[CONDITIONS[0]]):
                instance=object.__new__(BilevelTrials)
                instance.out=Path(directory)/str(index);instance.device=torch.device('cpu')
                instance.model_name='toy';instance.images=x;instance.labels=y;instance.dm=0.;instance.ds=1.
                instance.config=SimpleNamespace(epochs=1,batch_size=4,radius=16.,inner_steps=1,
                    gradient_chunk_size=2,inner_step_size=16.,checkpoint_seconds=100000.,eps=16.,
                    regularizer_samples=2,precision='fp32',gradient_scope='last-weight',
                    optimizer_update_cap=spec['update_cap'])
                instance.args=SimpleNamespace(dataset='CIFAR10',epochs=1,noaugment=False,
                    data_aug='default',optimization='conservative')
                draws=[]
                def augment(images,randgen):
                    draws.append((images.clone(),randgen.clone()))
                    return (images+.01*randgen[:,:3]).clamp(0,1)
                instance.kettle=SimpleNamespace(augment=augment)
                instance.out_of_time=lambda *args,**kwargs:False
                instance.evaluate=lambda model:dict(clean_test_accuracy=float((model(x).argmax(1)==y).float().mean()))
                instance.train_condition('toy',18005 if index<3 else 18006,spec['lambda_weight'])
                all_draws.append(draws)
        for other in (1,2):
            for key in initials[0]:
                torch.testing.assert_close(initials[0][key],initials[other][key],rtol=0,atol=0)
            for first,second in zip(all_draws[0],all_draws[other]):
                for a,b in zip(first,second):
                    torch.testing.assert_close(a,b,rtol=0,atol=0)
        self.assertFalse(torch.equal(initials[0]['0.weight'],initials[3]['0.weight']))
        self.assertFalse(torch.equal(all_draws[0][0][1],all_draws[3][0][1]))


if __name__=='__main__':
    unittest.main()
