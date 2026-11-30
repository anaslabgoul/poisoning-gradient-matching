import unittest

import torch
import torch.nn.functional as F

from experiments.run_imagenette_warmup import CropAugment, lambda_at, BrewingVictim


class ImagenetteWarmupTests(unittest.TestCase):
    def test_warmup_boundaries(self):
        self.assertEqual(lambda_at('warmup-gc', 30), 0.)
        self.assertAlmostEqual(lambda_at('warmup-gc', 31), 1e-8)
        self.assertAlmostEqual(lambda_at('warmup-gc', 35), 5e-8)
        self.assertEqual(lambda_at('warmup-gc', 40), 1e-7)
        self.assertEqual(lambda_at('warmup-gc', 80), 1e-7)
        self.assertEqual(lambda_at('standard', 80), 0.)
        self.assertEqual(lambda_at('gc', 1), 1e-7)

    def test_crop_replay_and_pixel_derivative(self):
        transform=CropAugment(12)
        x=torch.rand(3,3,20,20,requires_grad=True)
        generator=torch.Generator().manual_seed(18001)
        draws=torch.rand(3,41,generator=generator)
        first=transform(x,draws)
        torch.rand(100)  # Unrelated RNG consumption must not affect common crops.
        second=transform(x,draws)
        torch.testing.assert_close(first,second,rtol=0,atol=0)
        self.assertEqual(first.shape,(3,3,12,12))
        first.square().mean().backward()
        self.assertGreater(float(x.grad.abs().sum()),0.)
        self.assertTrue(bool(torch.isfinite(x.grad).all()))
        self.assertGreaterEqual(float(first.detach().min()),0.)
        self.assertLessEqual(float(first.detach().max()),1.)

    def test_brewing_adapter_uses_every_parameter(self):
        model=torch.nn.Sequential(torch.nn.Linear(4,6),torch.nn.Tanh(),torch.nn.Linear(6,3))
        victim=BrewingVictim(model)
        x=torch.randn(2,4); y=torch.tensor([0,2])
        actual,norm=victim.gradient(x,y)
        expected=torch.autograd.grad(F.cross_entropy(model(x),y),tuple(model.parameters()))
        self.assertEqual(len(actual),len(list(model.parameters())))
        for a,b in zip(actual,expected):
            torch.testing.assert_close(a,b)
        self.assertGreater(float(norm),0.)


if __name__=='__main__':
    unittest.main()
