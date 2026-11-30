import unittest
import torch
import torch.nn.functional as F

from experiments.run_imagenette_ensemble import MeanEnsembleVictim,MeanEnsembleWitch,EnsembleExperiment,attack_options


class EnsembleAttackTests(unittest.TestCase):
    def test_extra_victim_seeds_and_defenses_are_rejected(self):
        worker=object.__new__(EnsembleExperiment)
        for condition,seed in [('standard',18002),('gc',18001),('surrogate-314160',18001)]:
            with self.assertRaises(ValueError):
                worker.train_ce(condition,seed)

    def test_actual_attack_learning_rate_is_preserved(self):
        options=attack_options()
        self.assertEqual(options.ensemble,2)
        self.assertEqual(options.pbatch,64)
        self.assertEqual(options.attackiter,250)
        self.assertEqual(options.restarts,8)
        self.assertEqual(options.tau*(options.pbatch/512)/options.ensemble,.0125)

    def test_pixel_gradient_equals_mean_of_two_model_losses(self):
        torch.manual_seed(77)
        models=[torch.nn.Sequential(torch.nn.Linear(4,7),torch.nn.Tanh(),torch.nn.Linear(7,3))
                for _ in range(2)]
        adapter=MeanEnsembleVictim(models)
        target=torch.randn(1,4); intended=torch.tensor([2])
        target_grad,target_norm=adapter.gradient(target,intended)
        self.assertEqual(len(target_grad),2)
        self.assertTrue(all(len(g)==len(list(m.parameters())) for g,m in zip(target_grad,models)))
        options=attack_options()
        witch=MeanEnsembleWitch(options,dict(device=torch.device('cpu'),dtype=torch.float32))
        base=torch.randn(3,4); labels=torch.tensor([2,2,2])
        perturbation=torch.zeros_like(base,requires_grad=True)
        transformed=(base+perturbation)*1.3
        closure=witch._define_objective(transformed,labels,target,intended,intended)
        observed,_=adapter.compute(closure,target_grad,None,target_norm)
        actual=perturbation.grad.clone()
        independent=torch.zeros_like(base,requires_grad=True)
        losses=[]
        for model,g,norm in zip(models,target_grad,target_norm):
            gradients=torch.autograd.grad(F.cross_entropy(model((base+independent)*1.3),labels),
                tuple(model.parameters()),create_graph=True)
            losses.append(witch._passenger_loss(gradients,g,None,norm))
        expected_loss=torch.stack(losses).mean()
        expected=torch.autograd.grad(expected_loss,independent)[0]
        torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-7)
        torch.testing.assert_close(observed,expected_loss.detach())
        self.assertGreater(float(actual.abs().sum()),0.)


if __name__=='__main__':
    unittest.main()
