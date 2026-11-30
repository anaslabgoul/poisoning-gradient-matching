"""Last-weight objective, full-backbone derivatives, and requested sweep reporting."""
import copy
import json
from pathlib import Path
import unittest

import torch
import torch.nn.functional as F

from forest.victims.bilevel import (example_gradients, gradient_penalties,
    maximize_gradient_difference, bilevel_backward, fixed_statistics)
from experiments.run_last_layer_sweep import validate_protocol, comparison_rows


class LastLayerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(71)
        self.model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Tanh(), torch.nn.Linear(4, 2))
        self.x, self.y = torch.rand(3, 3), torch.tensor([0, 1, 0])

    def test_weight_only_equals_closed_form_and_outer_derivative_reaches_backbone(self):
        delta = torch.full_like(self.x, .02)
        gradients = example_gradients(self.model, self.x, self.y, 'last-weight')
        self.assertEqual(set(gradients), {'2.weight'})
        def closed_form(x):
            features = self.model[:2](x)
            residual = self.model[2](features).softmax(1)-F.one_hot(self.y, 2)
            return residual[:, :, None]*features[:, None, :]
        torch.testing.assert_close(gradients['2.weight'], closed_form(self.x))
        penalty = gradient_penalties(self.model, self.x, self.y, delta, gradient_scope='last-weight').mean()
        expected = (closed_form(self.x)-closed_form(self.x+delta)).square().sum((1, 2)).mean()
        torch.testing.assert_close(penalty, expected)
        actual_grads = torch.autograd.grad(penalty, tuple(self.model.parameters()))
        expected_grads = torch.autograd.grad(expected, tuple(self.model.parameters()))
        for actual, reference in zip(actual_grads, expected_grads):
            torch.testing.assert_close(actual, reference, atol=1e-7, rtol=1e-5)
        self.assertGreater(float(actual_grads[0].norm()), 0.)

    def test_ascent_and_outer_use_the_same_weight_only_objective(self):
        delta, diagnostics = maximize_gradient_difference(self.model, self.x, self.y,
            steps=3, generator=torch.Generator().manual_seed(23), gradient_scope='last-weight')
        actual = gradient_penalties(self.model, self.x, self.y, delta, gradient_scope='last-weight')
        torch.testing.assert_close(actual.detach(), diagnostics['maximized'])
        self.assertTrue(bool((actual.detach() >= diagnostics['initial']).all()))
        self.assertLessEqual(float(delta.abs().max()), 16/255+1e-7)
        self.assertFalse(delta.requires_grad)

    def test_bn_updates_once_and_early_layer_penalty_gradient_is_not_detached(self):
        model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.BatchNorm1d(4),
                                    torch.nn.Tanh(), torch.nn.Linear(4, 2))
        baseline = copy.deepcopy(model)
        F.cross_entropy(baseline(self.x), self.y).backward()
        bilevel_backward(model, self.x, self.y, .1, steps=1,
            gradient_scope='last-weight', regularizer_samples=2,
            generator=torch.Generator().manual_seed(83))
        self.assertEqual(int(model[1].num_batches_tracked), 1)
        self.assertTrue(all(module.training for module in model.modules()))
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertGreater(float((model[0].weight.grad-baseline[0].weight.grad).norm()), 0.)

    def test_scope_and_failure_reporting(self):
        protocol = json.loads(Path('experiments/protocols/last-layer-bird-sweep.json').read_text())
        validate_protocol(protocol)
        changed = copy.deepcopy(protocol)
        changed['optimizer']['adaptive_lambda'] = True
        with self.assertRaises(ValueError):
            validate_protocol(changed)
        result = dict(records=[dict(lambda_weight=None, status='complete', clean_test_accuracy=.91,
            attack_success=1, target=dict(true_probability=.04, intended_probability=.96)),
            dict(lambda_weight=1e-3, status='numerical_failure', error='nonfinite')])
        rows = comparison_rows(result)
        self.assertEqual(len(rows), 9)
        self.assertEqual(rows[0]['false_label_probability'], .96)
        self.assertEqual(rows[1]['status'], 'numerical_failure')
        self.assertIsNone(rows[1]['attack_success'])
        self.assertIsNone(rows[1]['false_label_probability'])
        self.assertEqual(rows[-1]['status'], 'pending')


if __name__ == '__main__':
    unittest.main()
