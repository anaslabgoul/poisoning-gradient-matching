"""Ridge derivatives, scopes, requested condition grid, and failure-safe reports."""
import copy
import json
from pathlib import Path
import unittest

import torch
import torch.nn.functional as F

from forest.victims.bilevel import gradient_penalties
from forest.victims.ridge import ridge_backward
from experiments.run_last_layer_ridge_sweep import conditions, report_rows, validate_protocol


class RidgeTests(unittest.TestCase):
    def test_additional_ridge_derivative_equals_explicit_total_objective(self):
        torch.manual_seed(29)
        model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Tanh(), torch.nn.Linear(4, 2))
        reference = copy.deepcopy(model)
        x, y, delta = torch.rand(3, 3), torch.tensor([0, 1, 0]), torch.full((3, 3), .02)
        def objective(network):
            return F.cross_entropy(network(x), y)+.001*gradient_penalties(
                network, x, y, delta, gradient_scope='last-weight').mean()
        objective(model).backward()
        metrics = ridge_backward(model, .01)
        explicit = objective(reference)+.01/2*(reference[0].weight.square().sum()+reference[2].weight.square().sum())
        explicit.backward()
        for actual, expected in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(actual.grad, expected.grad)
        self.assertGreater(float(metrics['weighted_ridge']), 0.)

    def test_ridge_excludes_bias_and_normalization_and_reaches_conv_and_head(self):
        model = torch.nn.Sequential(torch.nn.Conv2d(1, 2, 3), torch.nn.BatchNorm2d(2),
                                    torch.nn.Flatten(), torch.nn.Linear(8, 2))
        ridge_backward(model, .01)
        torch.testing.assert_close(model[0].weight.grad, .01*model[0].weight)
        torch.testing.assert_close(model[3].weight.grad, .01*model[3].weight)
        for parameter in (model[0].bias, model[1].weight, model[1].bias, model[3].bias):
            self.assertIsNone(parameter.grad)

    def test_grid_and_reports_distinguish_ridge_controls_and_failed_training(self):
        protocol = json.loads(Path('experiments/protocols/last-layer-ridge-bird-sweep.json').read_text())
        validate_protocol(protocol)
        specs = conditions(protocol)
        self.assertEqual(len(specs), 18)
        self.assertEqual(len({spec['name'] for spec in specs}), 18)
        self.assertEqual(sum(spec['lambda_weight'] is None for spec in specs), 2)
        for alpha in (1e-3, 1e-2):
            self.assertEqual([s['lambda_weight'] for s in specs if s['ridge_weight']==alpha and
                              s['lambda_weight'] is not None], protocol['lambdas'])
        rows = report_rows(protocol, [dict(name=specs[2]['name'], status='numerical_failure',
            epoch=1, offset=768, error='nonfinite')])
        failed = next(row for row in rows if row['name']==specs[2]['name'])
        self.assertEqual(len(rows), 19)
        self.assertIsNone(failed['attack_success'])
        self.assertIsNone(failed['false_label_probability'])
        self.assertEqual(failed['first_failed_batch'], 7)
        changed = copy.deepcopy(protocol)
        changed['ridge']['coefficients'].append(.1)
        with self.assertRaises(ValueError):
            validate_protocol(changed)


if __name__ == '__main__':
    unittest.main()
