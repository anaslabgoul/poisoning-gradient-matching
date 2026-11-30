"""Exact per-example, full-network gradient-consistency min-max training.

The norm is a SUM over every trainable parameter (including biases and BN
affine parameters), then a MEAN over examples. No parameter subsampling,
last-layer approximation, finite differences, or parameter-count normalization.
The inner solver is projected ascent, not a guaranteed global maximizer.
"""

from contextlib import contextmanager
import math

import torch
import torch.nn.functional as F
from torch.func import functional_call, grad, vmap


@contextmanager
def fixed_statistics(model):
    """Define per-example gradients with fixed BN statistics and no dropout.

Restore every module's flag, including deliberately mixed train/eval states.
The ordinary classification forward alone updates BN running statistics.
"""
    flags = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        yield
    finally:
        for module, training in flags:
            module.training = training


def example_gradients(model, inputs, labels, gradient_scope='all'):
    """Differentiable per-example CE gradients, retaining the backbone graph.

    ``last-weight`` selects only the last Linear weight for the comparison.
    Other parameters are functional-call constants, not detached tensors: the
    outer derivative still reaches the feature extractor and classifier bias.
    """
    if gradient_scope not in ('all', 'last-weight'):
        raise ValueError('Unknown gradient comparison scope: '+gradient_scope)
    parameters = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if gradient_scope == 'last-weight':
        heads = [(name, layer) for name, layer in model.named_modules()
                 if isinstance(layer, torch.nn.Linear)]
        if not heads or not heads[-1][1].weight.requires_grad:
            raise ValueError('Last-weight consistency requires a trainable Linear head.')
        name = (heads[-1][0]+'.' if heads[-1][0] else '')+'weight'
        parameters = {name: parameters[name]}
    if not parameters:
        raise ValueError('Gradient consistency needs trainable parameters.')
    constants = {k: p for k, p in model.named_parameters() if k not in parameters}
    constants.update(dict(model.named_buffers()))

    def loss(params, image, label):
        logits = functional_call(model, (params, constants), (image.unsqueeze(0),))
        return F.cross_entropy(logits, label.unsqueeze(0))

    with fixed_statistics(model):
        return vmap(grad(loss), in_dims=(None, 0, 0), randomness='error')(
            parameters, inputs, labels)


def squared_difference(first, second):
    return sum((first[key] - second[key]).flatten(1).square().sum(1) for key in first)


@torch.no_grad()
def cap_gradient_ratio(ce_gradients, nominal_penalty_gradients, limit=1.):
    """Shrink only the nominal penalty gradient, checking the applied FP32 ratio.

    The input penalty already includes lambda_max. Detached norm reductions use
    FP64. Recheck after FP32 mixing because rounding can slightly exceed a cap.
    This controls the current gradient contribution, not optimizer momentum.
    """
    if not math.isfinite(limit) or limit <= 0 or len(ce_gradients) != len(nominal_penalty_gradients):
        raise ValueError('Require aligned gradients and a finite positive rho limit.')
    if not ce_gradients or not all(torch.isfinite(v).all() for v in
                                   (*ce_gradients, *nominal_penalty_gradients)):
        raise FloatingPointError('Nonfinite separate CE or regularizer gradient before rho control.')
    def norm(values):
        return float(sum(v.double().square().sum() for v in values).sqrt())
    ce_norm, nominal_norm = norm(ce_gradients), norm(nominal_penalty_gradients)
    bound = limit*ce_norm
    scale = min(1., bound/(nominal_norm+1e-30)) if nominal_norm else 1.
    precision = max(torch.finfo(v.dtype).eps for v in ce_gradients)
    for _ in range(8):
        # Rescale in FP64 so a tiny coefficient does not round to zero before
        # multiplying a large but finite FP32 penalty gradient.
        combined = [(g.double()+h.double()*scale).to(g.dtype)
                    for g, h in zip(ce_gradients, nominal_penalty_gradients)]
        if not all(torch.isfinite(v).all() for v in combined):
            raise FloatingPointError('Nonfinite combined gradient during rho control.')
        # This is the actual stored increment, including FP32 rounding.
        applied = [a.double()-g.double() for a, g in zip(combined, ce_gradients)]
        applied_norm = norm(applied)
        if applied_norm <= bound:
            dot = float(sum((g.double()*h).sum() for g, h in zip(ce_gradients, applied)))
            return combined, dict(scale=scale, ce_gradient_norm=ce_norm,
                nominal_penalty_gradient_norm=nominal_norm,
                weighted_regularizer_gradient_norm=applied_norm,
                rho_uncontrolled=nominal_norm/(ce_norm+1e-30),
                rho_applied=applied_norm/(ce_norm+1e-30),
                gradient_cosine=dot/(ce_norm*applied_norm+1e-30))
        scale *= bound/(applied_norm+1e-30)*max(0., 1-8*precision)
    raise FloatingPointError('Could not enforce the requested rho bound after rounding.')


def gradient_penalties(model, inputs, labels, pixel_delta, dm=0., ds=1.,
                       gradient_scope='all'):
    """One squared gradient difference per example over the selected weights."""
    changed = (inputs * ds + dm + pixel_delta).clamp(0, 1)
    changed = (changed - dm) / ds
    return squared_difference(example_gradients(model, inputs, labels, gradient_scope),
                              example_gradients(model, changed, labels, gradient_scope))


def maximize_gradient_difference(model, inputs, labels, radius=16., steps=3,
                                 step_size=None, dm=0., ds=1., generator=None,
                                 initial_delta=None, gradient_scope='all'):
    """Best-of-trajectory per-example projected sign ascent in pixel space.

Model parameters remain fixed. Autograd computes mixed input/parameter
derivatives without writing to parameter .grad fields. A nonzero random start
avoids the stationary point at delta=0. Return a detached perturbation: outer
training uses a Danskin-style update, without unrolling the ascent trajectory.
"""
    if not math.isfinite(radius) or radius < 0 or steps < 0:
        raise ValueError('Require a finite nonnegative radius and nonnegative steps.')
    if step_size is None:
        step_size = radius / max(steps, 1) * 2
    if not math.isfinite(step_size) or step_size < 0:
        raise ValueError('Step size must be finite and nonnegative (pixel units).')
    pixels = (inputs.detach() * ds + dm).clamp(0, 1)
    lower = torch.maximum(torch.full_like(pixels, -radius / 255), -pixels)
    upper = torch.minimum(torch.full_like(pixels, radius / 255), 1 - pixels)
    if initial_delta is None:
        delta = torch.rand(inputs.shape, device=inputs.device, dtype=inputs.dtype,
                           generator=generator) * (2 * radius / 255) - radius / 255
    else:
        delta = initial_delta.detach().clone()
    delta = torch.maximum(torch.minimum(delta, upper), lower).detach()
    original = {key: value.detach() for key, value in
                example_gradients(model, inputs.detach(), labels, gradient_scope).items()}
    best_delta = delta.clone()
    best_score = inputs.new_full((len(inputs),), -float('inf'))
    initial_score = None
    for iteration in range(steps + 1):
        delta.requires_grad_(iteration < steps)
        changed = (pixels + delta - dm) / ds
        scores = squared_difference(original, example_gradients(model, changed, labels, gradient_scope))
        if not torch.isfinite(scores).all():
            raise FloatingPointError('Nonfinite full-network inner penalty.')
        if initial_score is None:
            initial_score = scores.detach().clone()
        improve = scores.detach() > best_score
        best_delta = torch.where(improve.reshape(-1, *([1] * (inputs.ndim - 1))),
                                 delta.detach(), best_delta)
        best_score = torch.maximum(best_score, scores.detach())
        if iteration < steps:
            direction = torch.autograd.grad(scores.sum(), delta)[0]
            if not torch.isfinite(direction).all():
                raise FloatingPointError('Nonfinite inner ascent derivative.')
            delta = delta.detach() + step_size / 255 * direction.sign()
            delta = torch.maximum(torch.minimum(delta, upper), lower).detach()
    return best_delta.detach(), dict(initial=initial_score, maximized=best_score)


def bilevel_backward(model, inputs, labels, weight, radius=16., steps=3,
                     chunk_size=2, dm=0., ds=1., generator=None, step_size=None,
                     classification_bf16=False, regularizer_samples=None,
                     gradient_diagnostics=False, rho_limit=None, gradient_scope='all'):
    """Accumulate exact outer CE + lambda * mean(full-gradient penalty) grads.

Chunking changes memory use only, not the per-example objective. Classification
uses the ordinary training-mode batch; penalty branches use fixed BN buffers.
    Caller zeros gradients and steps the optimizer. Penalties use FP32. Optional
    BF16 classification preserves the previous benchmark's baseline precision.
    An optional uniform subset of images provides an unbiased Monte Carlo
    estimate of the batch's per-example penalty; it never subsets parameters.
"""
    if not math.isfinite(weight) or weight < 0 or chunk_size < 1:
        raise ValueError('Require a finite nonnegative lambda and positive chunk size.')
    if rho_limit is not None and (not math.isfinite(rho_limit) or rho_limit <= 0):
        raise ValueError('Require a finite positive rho limit.')
    if inputs.dtype != torch.float32:
        raise ValueError('Full-network training requires FP32 inputs.')
    with torch.autocast(device_type=inputs.device.type, dtype=torch.bfloat16,
                        enabled=classification_bf16):
        logits = model(inputs)
        classification = F.cross_entropy(logits.float(), labels)
    if not torch.isfinite(classification):
        raise FloatingPointError('Nonfinite classification loss.')
    classification.backward()
    parameters = (tuple(p for p in model.parameters() if p.requires_grad) if rho_limit is not None
                  else tuple(p for p in model.parameters() if p.grad is not None) if gradient_diagnostics else ())
    ce_gradients = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in parameters]
    if rho_limit is not None:
        # Isolate the penalty before mixing, so cancellation against CE does not
        # contaminate its norm. The fixed-lambda path above stays unchanged.
        for parameter in parameters:
            parameter.grad = None
    total, initial, maximized = inputs.new_zeros(()), inputs.new_zeros(()), inputs.new_zeros(())
    if weight and radius:
        if regularizer_samples is not None:
            if regularizer_samples < 1:
                raise ValueError('Regularizer sample count must be positive.')
            selected = torch.randperm(len(inputs), device=inputs.device, generator=generator)[:regularizer_samples]
            penalty_inputs, penalty_labels = inputs[selected], labels[selected]
        else:
            penalty_inputs, penalty_labels = inputs, labels
        count = len(penalty_inputs)
        for start in range(0, count, chunk_size):
            x, y = penalty_inputs[start:start+chunk_size], penalty_labels[start:start+chunk_size]
            delta, diagnostics = maximize_gradient_difference(
                model, x, y, radius, steps, step_size, dm, ds, generator,
                gradient_scope=gradient_scope)
            penalties = gradient_penalties(model, x, y, delta, dm, ds, gradient_scope)
            if not torch.isfinite(penalties).all():
                raise FloatingPointError('Nonfinite outer full-network penalty.')
            (weight * penalties.sum() / count).backward()
            total += penalties.detach().sum() / count
            initial += diagnostics['initial'].sum() / count
            maximized += diagnostics['maximized'].sum() / count
    metrics = dict(classification=classification.detach(), regularizer=total,
                   loss=classification.detach() + weight * total,
                   inner_initial=initial, inner_maximized=maximized)
    if rho_limit is not None:
        penalty_gradients = [p.grad.detach() if p.grad is not None else torch.zeros_like(p)
                             for p in parameters]
        combined, control = cap_gradient_ratio(ce_gradients, penalty_gradients, rho_limit)
        for parameter, gradient in zip(parameters, combined):
            parameter.grad = gradient
        effective = weight*control['scale']
        metrics.update(loss=classification.detach()+effective*total,
            lambda_effective=effective, rho_limit=rho_limit,
            rho_cap_active=float(control['scale'] < 1.),
            regularizer_to_ce_gradient_ratio=control['rho_applied'],
            **{k: v for k, v in control.items() if k != 'scale'})
    elif gradient_diagnostics:
        penalty_gradients = [p.grad.detach()-g for p,g in zip(parameters,ce_gradients)]
        ce_squared = sum(g.double().square().sum() for g in ce_gradients)
        penalty_squared = sum(g.double().square().sum() for g in penalty_gradients)
        dot = sum((a.double()*b.double()).sum() for a,b in zip(ce_gradients,penalty_gradients))
        metrics.update(ce_gradient_norm=ce_squared.sqrt(),
            weighted_regularizer_gradient_norm=penalty_squared.sqrt(),
            regularizer_to_ce_gradient_ratio=(penalty_squared/(ce_squared+1e-60)).sqrt(),
            gradient_cosine=dot/((ce_squared*penalty_squared).sqrt()+1e-30))
    return logits.detach(), metrics
