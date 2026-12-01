"""Guard the requested cap-1 experiment's scientific settings and actual updates."""
import json
from pathlib import Path
import unittest

import torch

from experiments.imagenette_fullgc20_lambda_schedule import lambda_at
from forest.victims.bounded_sgd import BoundedSGD,tensor_norm


class HighLambdaCapTests(unittest.TestCase):
    def test_plan_covers_every_case_once_per_requested_setting(self):
        plan=json.loads(Path('experiments/protocols/imagenette-lastgc20-cap1-highlambda/plan.json').read_text())
        combinations=[]
        for host,assignment in plan['assignments'].items():
            self.assertEqual(assignment['update_cap'],1. if assignment['method']=='capped-gc' else None)
            combinations.extend((i,assignment['method'],assignment['lambda_max']) for i in assignment['case_ids'])
        self.assertEqual(len(combinations),80)
        self.assertEqual(set(combinations),{(i,m,w) for i in range(20) for m in ['capped-gc','delayed-gc'] for w in [1e-2,1e-1]})

    def test_cap_one_is_applied_to_actual_stored_parameters(self):
        parameter=torch.nn.Parameter(torch.zeros(4))
        optimizer=BoundedSGD([parameter],lr=.1,momentum=.9,nesterov=True,weight_decay=.0005,max_update_norm=1.)
        for _ in range(3):
            before=parameter.detach().clone();parameter.grad=torch.full_like(parameter,1e15)
            optimizer.step();actual=tensor_norm([parameter.detach().double()-before.double()])
            self.assertLessEqual(actual,1.);self.assertGreater(actual,.99)
            self.assertEqual(actual,optimizer.last_step_metrics['update_applied_norm'])

    def test_delayed_coefficients_are_not_clipped_to_previous_lambda(self):
        for weight in [1e-2,1e-1]:
            self.assertEqual(lambda_at('delayed-gc',30,weight),0.)
            self.assertAlmostEqual(lambda_at('delayed-gc',31,weight),weight/10)
            self.assertEqual(lambda_at('delayed-gc',40,weight),weight)
            self.assertEqual(lambda_at('delayed-gc',60,weight),weight)


if __name__=='__main__':unittest.main()
