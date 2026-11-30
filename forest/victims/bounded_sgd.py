"""Clip the complete SGD/Nesterov parameter displacement, not one loss term."""
import math

import torch


def tensor_norm(values):
    """Overflow-resistant global L2 reduction over real tensors in FP64."""
    if not values:
        return 0.
    maximum = max((float(value.detach().abs().max()) for value in values if value.numel()), default=0.)
    if maximum == 0.:
        return 0.
    if not math.isfinite(maximum):
        raise FloatingPointError('Nonfinite tensor in optimizer update control.')
    squares = sum((value.detach().double()/maximum).square().sum() for value in values)
    result = maximum*float(squares.sqrt())
    if not math.isfinite(result):
        raise FloatingPointError('Nonfinite norm in optimizer update control.')
    return result


class BoundedSGD(torch.optim.SGD):
    """SGD with a global cap on the actual, stored parameter displacement.

    Incoming .grad already contains CE + lambda*R. Weight decay and Nesterov
    momentum enter the proposal BEFORE its norm is capped. A common scale
    rescales that complete proposal. The ordinary momentum recurrence is kept
    (it is not clipped separately), in FP64 to avoid overflowing its storage.
    Model parameters and derivatives stay in their original dtype. This changes
    optimizer arithmetic relative to native FP32 SGD, including uncapped steps.

    All proposals are staged before mutation. Nonfinite gradients fail visibly;
    no bad step is silently skipped, and no projection/ridge/fallback is added.
    """
    def __init__(self, params, lr=.1, momentum=.9, dampening=0., weight_decay=5e-4,
                 nesterov=True, *, max_update_norm):
        if not math.isfinite(max_update_norm) or max_update_norm <= 0:
            raise ValueError('Require a finite positive full-update norm cap.')
        super().__init__(params, lr=lr, momentum=momentum, dampening=dampening,
                         weight_decay=weight_decay, nesterov=nesterov)
        self.max_update_norm = float(max_update_norm)
        self.last_step_metrics = {}

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        proposals = []
        for group in self.param_groups:
            lr, mu, damp, decay = (float(group[k]) for k in ('lr', 'momentum', 'dampening', 'weight_decay'))
            if (not all(math.isfinite(v) for v in (lr, mu, damp, decay)) or
                    lr < 0 or not 0 <= mu < 1 or not 0 <= damp <= 1 or decay < 0):
                raise ValueError('Require finite benchmark SGD settings and momentum below one.')
            for parameter in group['params']:
                if parameter.grad is None:
                    continue
                if parameter.is_complex() or parameter.grad.is_sparse:
                    raise ValueError('Full-update control supports real dense gradients.')
                if not torch.isfinite(parameter).all() or not torch.isfinite(parameter.grad).all():
                    raise FloatingPointError('Nonfinite parameter or combined gradient before bounded SGD.')
                original = parameter.detach().double()
                direction = parameter.grad.detach().double()
                if decay:
                    direction = direction.add(original, alpha=decay)
                buffer = None
                if mu:
                    previous = self.state.get(parameter, {}).get('momentum_buffer')
                    buffer = (direction.clone() if previous is None else
                              previous.detach().double().mul(mu).add(direction, alpha=1-damp))
                    direction = direction.add(buffer, alpha=mu) if group['nesterov'] else buffer
                displacement = direction.mul(-lr)
                if not torch.isfinite(displacement).all() or (buffer is not None and not torch.isfinite(buffer).all()):
                    raise FloatingPointError('Nonfinite complete SGD proposal.')
                proposals.append((parameter, original, displacement, buffer))
        proposed_norm = tensor_norm([row[2] for row in proposals])
        scale = min(1., self.max_update_norm/proposed_norm) if proposed_norm else 1.
        precision = max((torch.finfo(row[0].dtype).eps for row in proposals), default=0.)
        candidates, applied_norm = [], 0.
        # Check the displacement after model-dtype rounding, not just in FP64.
        for _ in range(12):
            candidates = [(original+displacement*scale).to(parameter.dtype)
                          for parameter, original, displacement, _ in proposals]
            if not all(torch.isfinite(value).all() for value in candidates):
                raise FloatingPointError('Nonfinite rounded parameter proposal.')
            applied_norm = tensor_norm([value.double()-row[1] for value, row in zip(candidates, proposals)])
            if applied_norm <= self.max_update_norm:
                break
            scale *= (self.max_update_norm/applied_norm)*max(0., 1-8*precision)
        else:
            raise FloatingPointError('Could not enforce the actual stored optimizer-update cap.')
        momentum_norm = tensor_norm([row[3] for row in proposals if row[3] is not None])
        # No parameter or momentum state is changed until every check passes.
        for value, (parameter, _, _, buffer) in zip(candidates, proposals):
            parameter.copy_(value)
            if buffer is not None:
                self.state[parameter]['momentum_buffer'] = buffer
        self.last_step_metrics = dict(update_proposed_norm=proposed_norm,
            update_applied_norm=applied_norm, update_cap=self.max_update_norm,
            update_scale=scale, update_cap_active=float(scale < 1.),
            optimizer_momentum_norm=momentum_norm)
        return loss

    def state_dict(self):
        result = super().state_dict()
        result['bounded_update'] = dict(version=1, max_update_norm=self.max_update_norm,
                                        momentum_dtype='float64')
        return result

    def load_state_dict(self, state_dict):
        expected = dict(version=1, max_update_norm=self.max_update_norm, momentum_dtype='float64')
        if state_dict.get('bounded_update') != expected:
            raise ValueError('Bounded SGD checkpoint belongs to a different update cap or implementation.')
        super().load_state_dict(state_dict)
        # Optimizer.load_state_dict normally casts momentum to parameter dtype.
        # Restore the saved FP64 tensors explicitly for exact continuation.
        for saved_group, group in zip(state_dict['param_groups'], self.param_groups):
            for identifier, parameter in zip(saved_group['params'], group['params']):
                previous = state_dict['state'].get(identifier, {}).get('momentum_buffer')
                if previous is not None:
                    self.state[parameter]['momentum_buffer'] = previous.detach().to(
                        device=parameter.device, dtype=torch.float64).clone()
