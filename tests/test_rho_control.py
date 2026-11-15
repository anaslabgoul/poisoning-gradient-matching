"""Finite gradient caps, exact objective derivative, and experiment scope."""
import copy
import json
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from forest.victims.bilevel import cap_gradient_ratio, bilevel_backward, gradient_penalties
from experiments.run_bilevel_trials import prepare_gradient_journal
from experiments.run_rho_cap_bird import validate_protocol, audit_gradient_journal


class RhoControlTests(unittest.TestCase):
    def test_cap_preserves_ce_and_shrinks_only_the_penalty(self):
        ce, penalty = [torch.tensor([1.,0.])], [torch.tensor([0.,100.])]
        combined, m = cap_gradient_ratio(ce, penalty)
        self.assertLessEqual(m['rho_applied'], 1.)
        self.assertGreater(m['rho_applied'], .999)
        self.assertLessEqual(m['scale'], .01)
        self.assertEqual(float(combined[0][0]), 1.)
        actual = float((combined[0].double()-ce[0].double()).norm()/ce[0].double().norm())
        self.assertEqual(actual, m['rho_applied'])
        combined, m = cap_gradient_ratio(ce, [torch.tensor([0.,.25])])
        self.assertEqual(m['scale'], 1.)
        torch.testing.assert_close(combined[0], torch.tensor([1.,.25]), rtol=0, atol=0)

    def test_limit_ten_and_its_audit_use_the_requested_bound(self):
        ce, penalty = [torch.tensor([1.,0.])], [torch.tensor([0.,100.])]
        one, first = cap_gradient_ratio(ce, penalty, limit=1.)
        ten, second = cap_gradient_ratio(ce, penalty, limit=10.)
        self.assertLessEqual(second['rho_applied'],10.)
        self.assertGreater(second['rho_applied'],9.999)
        self.assertEqual(float(ten[0][0]),float(one[0][0]))
        self.assertGreater(second['scale'],first['scale'])
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'gradient.jsonl'
            row=dict(global_step=1,epoch=1,metrics=dict(rho_applied=9.5,
                rho_uncontrolled=100.,lambda_effective=9.5e-9,rho_cap_active=1.))
            path.write_text(json.dumps(row)+'\n')
            self.assertEqual(audit_gradient_journal(path,limit=10.)['maximum_rho'],9.5)
            with self.assertRaises(RuntimeError): audit_gradient_journal(path,limit=1.)

    def test_rho_ten_protocol_changes_only_the_bound(self):
        original=json.loads(Path('experiments/protocols/bilevel-rho-cap-bird.json').read_text())
        ten=json.loads(Path('experiments/protocols/bilevel-rho-cap-10-bird.json').read_text())
        validate_protocol(ten,expected_limit=10.)
        for key in ['dataset','model','epochs','batch_size','case_keys','victim_seeds',
                    'lambdas','frozen_files','attack','defense','optimizer','fixed_failure_reference']:
            self.assertEqual(original[key],ten[key])
        with self.assertRaises(ValueError): validate_protocol(ten,expected_limit=1.)

    def test_extreme_scales_zero_gradients_and_nonfinite_detection(self):
        for magnitude in [1e-20, 1e-6, 1., 1e6, 1e20]:
            ce = [torch.tensor([magnitude,0.])]
            combined, m = cap_gradient_ratio(ce, [torch.tensor([0.,1e30])])
            self.assertLessEqual(m['rho_applied'], 1.)
            self.assertGreater(m['rho_applied'], .99)
            self.assertTrue(torch.isfinite(combined[0]).all())
        combined, m = cap_gradient_ratio([torch.zeros(2)], [torch.ones(2)])
        self.assertEqual(m['rho_applied'], 0.)
        self.assertEqual(m['scale'], 0.)
        self.assertEqual(float(combined[0].norm()), 0.)
        with self.assertRaises(FloatingPointError):
            cap_gradient_ratio([torch.ones(2)], [torch.tensor([float('inf'),0.])])

    def test_outer_update_matches_explicit_gradients_with_detached_lambda(self):
        torch.manual_seed(7)
        model = torch.nn.Sequential(torch.nn.Linear(3,4), torch.nn.Tanh(), torch.nn.Linear(4,2))
        other = copy.deepcopy(model)
        x, y = torch.rand(3,3), torch.tensor([0,1,0])
        delta = torch.full_like(x,.02)
        ce = F.cross_entropy(other(x),y)
        nominal = 1e6*gradient_penalties(other,x,y,delta).sum()/len(x)
        gc = torch.autograd.grad(ce,tuple(other.parameters()))
        gr = torch.autograd.grad(nominal,tuple(other.parameters()))
        with patch('forest.victims.bilevel.maximize_gradient_difference',return_value=(
                delta,dict(initial=torch.zeros(3),maximized=torch.zeros(3)))):
            _, metrics = bilevel_backward(model,x,y,1e6,chunk_size=3,rho_limit=1.)
        self.assertGreater(metrics['rho_uncontrolled'],1.)
        self.assertLessEqual(metrics['rho_applied'],1.)
        self.assertLess(metrics['lambda_effective'],1e6)
        for p, g, h in zip(model.parameters(),gc,gr):
            expected = (g.double()+(metrics['lambda_effective']/1e6)*h.double()).float()
            torch.testing.assert_close(p.grad,expected,rtol=1e-6,atol=1e-8)

    @unittest.skipUnless(torch.cuda.is_available() and sys.platform != 'win32', 'managed Linux GPU check')
    def test_cuda_actual_resnet_cap_and_bn_isolation(self):
        from forest.victims.models import get_model
        torch.set_num_threads(4)
        torch.manual_seed(123)
        model=get_model('ResNet18','CIFAR10').cuda().train()
        x=torch.rand(2,3,32,32,device='cuda')
        y=torch.tensor([0,1],device='cuda')
        _, m=bilevel_backward(model,x,y,1e3,steps=1,chunk_size=2,
            regularizer_samples=2,rho_limit=1.,generator=torch.Generator(device='cuda').manual_seed(43))
        self.assertGreater(m['rho_uncontrolled'],1.)
        self.assertLessEqual(m['rho_applied'],1.)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertGreater(float(model.conv1.weight.grad.norm()),0.)
        self.assertTrue(all(int(m.num_batches_tracked)==1 for m in model.modules()
                            if isinstance(m,torch.nn.BatchNorm2d)))
        torch.optim.SGD(model.parameters(),lr=.1,momentum=.9,nesterov=True).step()
        self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))

    def test_journal_discards_uncommitted_tail_and_audits_cap(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'gradients.jsonl'
            def row(step):
                return dict(global_step=step,epoch=1,metrics=dict(rho_applied=.9,
                    rho_uncontrolled=5.,lambda_effective=2e-8,rho_cap_active=1.))
            path.write_text(''.join(json.dumps(row(i))+'\n' for i in [1,2,3]))
            with prepare_gradient_journal(path,1) as journal:
                journal.write(json.dumps(row(2))+'\n')
            summary=audit_gradient_journal(path)
            self.assertEqual(summary['updates'],2)
            self.assertEqual(summary['cap_fraction'],1.)
            bad=row(3); bad['metrics']['rho_applied']=1.01
            with path.open('a') as f: f.write(json.dumps(bad)+'\n')
            with self.assertRaises(RuntimeError): audit_gradient_journal(path)

    def test_single_failed_bird_condition_and_limit_are_frozen(self):
        p=json.loads(Path('experiments/protocols/bilevel-rho-cap-bird.json').read_text())
        validate_protocol(p)
        p['rho_control']['limit']=.3
        with self.assertRaises(ValueError): validate_protocol(p)


if __name__=='__main__':
    unittest.main()
