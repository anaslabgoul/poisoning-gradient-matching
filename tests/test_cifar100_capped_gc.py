"""Guard the requested experiment scope, target selection, and complete rho logs."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.run_bilevel_trials import BilevelTrials
from experiments.run_cifar100_capped_gc import PROTOCOL, aggregate, select_cases, validate_protocol
from forest.victims.models import get_model


class Cifar100StudyTests(unittest.TestCase):
    def setUp(self):
        self.protocol = json.loads(Path(PROTOCOL).read_text())

    def test_protocol_only_allows_the_requested_resnet18_gc_condition(self):
        validate_protocol(self.protocol)
        for key,value in [('conditions',['capped-gc','capped-ce']),('dataset','CIFAR10'),
                          ('model','ResNet34'),('victim_models',30)]:
            changed=copy.deepcopy(self.protocol);changed[key]=value
            with self.assertRaises(ValueError): validate_protocol(changed)
        changed=copy.deepcopy(self.protocol);changed['defense']['gradient_scope']='all'
        with self.assertRaises(ValueError): validate_protocol(changed)

    def test_target_draw_is_reproducible_distinct_and_has_500_clean_label_poisons(self):
        train=np.repeat(np.arange(100),500);test=np.repeat(np.arange(100),100)
        names=['class-'+str(i) for i in range(100)]
        cases=select_cases(train,test,names,self.protocol)
        self.assertEqual(cases,select_cases(train,test,names,self.protocol))
        self.assertEqual(len({c['target_id'] for c in cases}),10)
        for case in cases:
            self.assertEqual(case['true_label'],test[case['target_id']])
            self.assertNotEqual(case['true_label'],case['intended_label'])
            self.assertEqual(len(set(case['poison_ids'])),500)
            self.assertTrue((train[case['poison_ids']]==case['intended_label']).all())

    def test_reporting_preserves_unfinished_rows_and_distinguishes_other_wrong_classes(self):
        cases=select_cases(np.repeat(np.arange(100),500),np.arange(10000)%100,
                           [str(i) for i in range(100)],self.protocol)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'cases.json').write_text(json.dumps(dict(cases=cases)))
            first=aggregate(root,self.protocol)
            self.assertEqual(first['summary']['completed'],0)
            self.assertIsNone(first['rows'][0]['attack_success'])
            case=cases[0];path=root/'target-00/runs';path.mkdir(parents=True)
            record=dict(name='target-00-capped-gc',seed=18001,case_key=case['key'],
                target_id=case['target_id'],lambda_weight=1e-7,optimizer_update_cap=.1,
                status='complete',clean_test_accuracy=.7,attack_success=0,
                target=dict(target_correct=0,true_probability=.1,intended_probability=.2,predicted_label=999))
            (path/'target-00-capped-gc.json').write_text(json.dumps(record))
            result=aggregate(root,self.protocol)
            self.assertEqual(result['summary']['completed'],1)
            self.assertEqual(result['summary']['successful_attacks'],0)
            self.assertEqual(result['summary']['target_correct'],0)
            self.assertEqual(len(result['rows']),10)
            self.assertIsNone(result['rows'][1]['accuracy'])

    def test_resnet18_has_100_class_logits(self):
        previous=torch.get_num_threads();torch.set_num_threads(1)
        try:
            model=get_model('ResNet18','CIFAR100').eval()
            with torch.no_grad(): self.assertEqual(model(torch.randn(2,3,32,32)).shape,(2,100))
        finally: torch.set_num_threads(previous)

    def test_continuous_rho_survives_epoch_boundary_with_100_class_head(self):
        with tempfile.TemporaryDirectory() as directory:
            instance=object.__new__(BilevelTrials)
            instance.out=Path(directory);instance.device=torch.device('cpu');instance.model_name='toy'
            instance.images=torch.rand(8,3);instance.labels=torch.arange(8)
            instance.dm,instance.ds=0.,1.;instance.cases=[]
            instance.args=SimpleNamespace(dataset='CIFAR100',epochs=2,noaugment=False,data_aug='default',
                optimization='conservative')
            instance.config=SimpleNamespace(epochs=2,batch_size=4,radius=16.,inner_steps=1,
                gradient_chunk_size=2,inner_step_size=16.,checkpoint_seconds=100000.,eps=16.,
                regularizer_samples=2,precision='fp32',gradient_diagnostics=True,
                gradient_diagnostics_every_batch=True,gradient_scope='last-weight',
                log_gradient_every_batch=True,optimizer_update_cap=.1,validate_buffers=True)
            instance.kettle=SimpleNamespace(augment=lambda x,randgen:x)
            instance.out_of_time=lambda *args,**kwargs:False
            instance.evaluate=lambda model:dict(clean_test_accuracy=.7,full_test_accuracy=.7,targets=[])
            def model(*args):
                return torch.nn.Sequential(torch.nn.Linear(3,5),torch.nn.Tanh(),torch.nn.Linear(5,100))
            with patch('experiments.run_bilevel_trials.get_model',side_effect=model), \
                 patch('torch.cuda.reset_peak_memory_stats'),patch('torch.cuda.max_memory_allocated',return_value=0), \
                 patch('torch.cuda.get_rng_state_all',return_value=[]),patch('torch.cuda.manual_seed_all'):
                instance.train_condition('continuous',18001,1e-7)
            rows=[json.loads(line) for line in (instance.out/'gradients/continuous.jsonl').read_text().splitlines()]
            self.assertEqual([r['epoch'] for r in rows],[1,1,2,2])
            self.assertTrue(all('regularizer_to_ce_gradient_ratio' in r['metrics'] for r in rows))
            self.assertTrue(all(r['metrics']['update_applied_norm']<=.1 for r in rows))


if __name__=='__main__': unittest.main()
