import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.run_imagenette_budget5 import (Budget5Experiment,attack_options,
    make_optimizer,poison_ids_for,validate_protocol)


class Budget5Tests(unittest.TestCase):
    def test_budget_rounding_class_and_repeatable_selection(self):
        labels=np.arange(9469)%10
        first=poison_ids_for(labels,6,2026112501)
        self.assertEqual(len(first),474)
        self.assertEqual(len(set(first)),474)
        self.assertTrue(bool((labels[first]==6).all()))
        self.assertEqual(first,poison_ids_for(labels,6,2026112501))

    def test_actual_optimizer_and_epoch_drops(self):
        model=torch.nn.Linear(2,2)
        optimizer,scheduler=make_optimizer(model)
        group=optimizer.param_groups[0]
        self.assertEqual((group['lr'],group['momentum'],group['weight_decay'],group['nesterov']),(.1,.9,.0005,True))
        rates={0:group['lr']}
        for epoch in range(1,41):
            optimizer.zero_grad(); model(torch.ones(1,2)).sum().backward(); optimizer.step(); scheduler.step()
            rates[epoch]=group['lr']
        for epoch,expected in [(13,.1),(14,.01),(23,.01),(24,.001),(34,.001),(35,.0001),(40,.0001)]:
            self.assertAlmostEqual(rates[epoch],expected)

    def test_no_pretrained_weights_or_extra_seeds(self):
        worker=object.__new__(Budget5Experiment); worker.device=torch.device('cpu')
        with patch('torchvision.models.resnet18',side_effect=lambda **kwargs: torch.nn.Linear(1,1)) as factory:
            worker.model(314159); worker.model(18001)
            self.assertEqual(factory.call_count,2)
            for call in factory.call_args_list:
                self.assertIsNone(call.kwargs['weights'])
                self.assertEqual(call.kwargs['num_classes'],10)
        with self.assertRaises(ValueError): worker.train_ce('standard',18002)

    def test_protocol_rejects_any_changed_hyperparameter(self):
        protocol=json.loads(Path('experiments/protocols/imagenette-budget5-user-settings.json').read_text())
        validate_protocol(protocol)
        changed=copy.deepcopy(protocol); changed['optimizer']['lr']=.05
        with self.assertRaises(ValueError): validate_protocol(changed)
        changed=copy.deepcopy(protocol); changed['attack']['ensemble']=2
        with self.assertRaises(ValueError): validate_protocol(changed)
        options=attack_options()
        self.assertEqual((options.pbatch,options.restarts,options.attackiter,options.ensemble,options.tau),(128,8,250,1,.1))
        self.assertEqual(options.tau*(options.pbatch/512)/options.ensemble,.025)


if __name__=='__main__': unittest.main()
