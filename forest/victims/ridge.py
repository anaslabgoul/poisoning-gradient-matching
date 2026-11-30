"""Explicit weight ridge, additional to the benchmark optimizer's weight decay."""
import math

import torch


def ridge_backward(model, coefficient):
    """Add grad[coefficient/2 * sum Conv/Linear weight^2] without detaching.

    Biases and normalization affine parameters are excluded. Shared weights are
    counted once. This does not clip gradients or guarantee finite training.
    """
    if not math.isfinite(coefficient) or coefficient <= 0:
        raise ValueError('Require a finite positive ridge coefficient.')
    weights = {id(layer.weight): layer.weight for layer in model.modules()
               if isinstance(layer, (torch.nn.modules.conv._ConvNd, torch.nn.Linear))
               and layer.weight.requires_grad}
    if not weights:
        raise ValueError('Weight ridge requires trainable convolution or Linear weights.')
    penalty = .5*sum(weight.square().sum() for weight in weights.values())
    weighted = coefficient*penalty
    if not torch.isfinite(weighted):
        raise FloatingPointError('Nonfinite weight ridge penalty.')
    weighted.backward()
    return dict(ridge_regularizer=penalty.detach(), weighted_ridge=weighted.detach(),
                ridge_gradient_norm=coefficient*(2*penalty.detach()).sqrt())
