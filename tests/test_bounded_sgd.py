"""Complete-update caps, optimizer semantics, bad proposals and exact resumption."""
import copy
import io
import unittest

import torch

from forest.victims.bounded_sgd import BoundedSGD, tensor_norm


class BoundedSGDTests(unittest.TestCase):
    def test_inactive_cap_matches_native_sgd_with_decay_and_nesterov(self):
        torch.manual_seed(12)
        p = torch.nn.Parameter(torch.randn(7, dtype=torch.float64))
        q = torch.nn.Parameter(p.detach().clone())
        native = torch.optim.SGD([p], lr=.1, momentum=.9, weight_decay=.0005, nesterov=True)
        bounded = BoundedSGD([q], lr=.1, momentum=.9, weight_decay=.0005,
                             nesterov=True, max_update_norm=1e4)
        for _ in range(12):
            gradient = torch.randn_like(p)
            p.grad, q.grad = gradient.clone(), gradient.clone()
            native.step(); bounded.step()
            torch.testing.assert_close(p, q, rtol=1e-14, atol=1e-14)
            torch.testing.assert_close(native.state[p]['momentum_buffer'], bounded.state[q]['momentum_buffer'],
                                       rtol=1e-14, atol=1e-14)
            self.assertFalse(bounded.last_step_metrics['update_cap_active'])

    def test_cap_covers_both_terms_momentum_and_weight_decay(self):
        parameter = torch.nn.Parameter(torch.tensor([3., 4.]))
        optimizer = BoundedSGD([parameter], lr=.1, momentum=.9,
            weight_decay=.5, nesterov=True, max_update_norm=.25)
        optimizer.state[parameter]['momentum_buffer'] = torch.tensor([100., -20.], dtype=torch.float64)
        ce, regularizer = torch.tensor([2., -3.]), torch.tensor([500., 900.])
        parameter.grad = ce+regularizer
        before = parameter.detach().double().clone()
        direction = parameter.grad.double()+.5*before
        expected_buffer = .9*optimizer.state[parameter]['momentum_buffer']+direction
        expected_update = -.1*(direction+.9*expected_buffer)
        optimizer.step()
        self.assertAlmostEqual(optimizer.last_step_metrics['update_proposed_norm'], float(expected_update.norm()))
        actual = parameter.detach().double()-before
        self.assertLessEqual(float(actual.norm()), .25)
        torch.testing.assert_close(actual, expected_update*(.25/float(expected_update.norm())), rtol=1e-5, atol=5e-7)
        torch.testing.assert_close(optimizer.state[parameter]['momentum_buffer'], expected_buffer)

    def test_random_spikes_obey_actual_cap_without_destroying_gradients(self):
        for seed in range(5):
            generator = torch.Generator().manual_seed(seed)
            parameters = [torch.nn.Parameter(torch.randn(11, generator=generator)),
                          torch.nn.Parameter(torch.randn(5, generator=generator))]
            optimizer = BoundedSGD(parameters, max_update_norm=.1)
            for index in range(60):
                before = [p.detach().clone() for p in parameters]
                gradients = []
                for p in parameters:
                    p.grad = torch.randn(p.shape, generator=generator)*(10.**(index%31))
                    gradients.append(p.grad.clone())
                optimizer.step()
                change = tensor_norm([p.detach().double()-old.double() for p,old in zip(parameters,before)])
                self.assertLessEqual(change, .1)
                self.assertEqual(change, optimizer.last_step_metrics['update_applied_norm'])
                for p,g in zip(parameters,gradients):
                    self.assertTrue(torch.isfinite(p).all())
                    torch.testing.assert_close(p.grad,g,rtol=0,atol=0)
                    self.assertEqual(optimizer.state[p]['momentum_buffer'].dtype, torch.float64)

    def test_rejects_nonfinite_gradient_without_partial_parameter_or_momentum_changes(self):
        a, b = torch.nn.Parameter(torch.ones(3)), torch.nn.Parameter(torch.ones(3))
        optimizer = BoundedSGD([a,b], max_update_norm=1.)
        a.grad = torch.ones_like(a); b.grad = torch.ones_like(b)
        optimizer.step()
        before = [a.detach().clone(),b.detach().clone()]
        buffers = [optimizer.state[p]['momentum_buffer'].clone() for p in (a,b)]
        b.grad[0] = float('inf')
        with self.assertRaises(FloatingPointError):
            optimizer.step()
        for p,old,buffer in zip((a,b),before,buffers):
            torch.testing.assert_close(p,old,rtol=0,atol=0)
            torch.testing.assert_close(optimizer.state[p]['momentum_buffer'],buffer,rtol=0,atol=0)

    def test_huge_finite_gradients_and_momentum_do_not_overflow_the_controller(self):
        parameter = torch.nn.Parameter(torch.zeros(3))
        optimizer = BoundedSGD([parameter], max_update_norm=.1)
        parameter.grad = torch.full_like(parameter, 3e38)
        for _ in range(5):
            before = parameter.detach().clone()
            optimizer.step()
            self.assertLessEqual(tensor_norm([parameter.detach().double()-before.double()]), .1)
            self.assertTrue(torch.isfinite(parameter).all())
        self.assertGreater(float(optimizer.state[parameter]['momentum_buffer'].abs().max()), torch.finfo(torch.float32).max)

    def test_checkpoint_preserves_fp64_momentum_and_exact_next_update(self):
        torch.manual_seed(27)
        a = torch.nn.Parameter(torch.randn(13))
        optimizer = BoundedSGD([a], max_update_norm=.3)
        for _ in range(4):
            a.grad = torch.randn_like(a)*1e9
            optimizer.step()
        payload = io.BytesIO()
        torch.save(optimizer.state_dict(),payload); payload.seek(0)
        saved = torch.load(payload,weights_only=True)
        b = torch.nn.Parameter(a.detach().clone())
        resumed = BoundedSGD([b],max_update_norm=.3)
        resumed.load_state_dict(saved)
        torch.testing.assert_close(optimizer.state[a]['momentum_buffer'],resumed.state[b]['momentum_buffer'],rtol=0,atol=0)
        a.grad, b.grad = torch.ones_like(a),torch.ones_like(b)
        optimizer.step();resumed.step()
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        self.assertEqual(optimizer.last_step_metrics,resumed.last_step_metrics)
        with self.assertRaises(ValueError):
            BoundedSGD([b],max_update_norm=.1).load_state_dict(saved)


if __name__ == '__main__':
    unittest.main()
