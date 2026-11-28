"""Preserve cross-entropy terms, using a separate deterministic reduction."""
from contextlib import contextmanager

import torch
import torch.nn.functional as F


@contextmanager
def installed():
    original = F.cross_entropy

    def cross_entropy(input, target, weight=None, size_average=None, ignore_index=-100,
                      reduce=None, reduction='mean', label_smoothing=0.0):
        if (input.ndim <= 2 or target.dtype != torch.long or reduction == 'none'
                or size_average is not None or reduce is not None):
            return original(input, target, weight, size_average, ignore_index,
                            reduce, reduction, label_smoothing)
        losses = original(input, target, weight=weight, ignore_index=ignore_index,
                          reduction='none', label_smoothing=label_smoothing)
        if reduction == 'sum':
            return losses.sum()
        if reduction != 'mean':
            raise ValueError('Unsupported cross-entropy reduction')
        valid = target != ignore_index
        denominator = valid.sum().to(losses.dtype) if weight is None else weight[target[valid]].sum()
        return losses.sum() / denominator

    F.cross_entropy = cross_entropy
    try:
        yield
    finally:
        F.cross_entropy = original


def check(device):
    generator = torch.Generator(device=device).manual_seed(43)
    logits = torch.randn(2, 5, 4, 7, device=device, generator=generator, requires_grad=True)
    targets = torch.randint(0, 5, (2, 4, 7), device=device, generator=generator)
    targets[:, 0] = -100
    weights = torch.rand(5, device=device, generator=generator)
    for reduction in ('sum', 'mean', 'none'):
        for weight in (None, weights):
            for smoothing in (0., .1):
                kwargs = dict(weight=weight, reduction=reduction, label_smoothing=smoothing)
                expected = F.cross_entropy(logits, targets, **kwargs)
                reference = torch.autograd.grad(expected.sum(), logits)[0]
                with installed():
                    actual = F.cross_entropy(logits, targets, **kwargs)
                    gradient = torch.autograd.grad(actual.sum(), logits)[0]
                torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
                torch.testing.assert_close(gradient, reference, rtol=1e-4, atol=1e-5)
    return {'status': 'passed', 'loss_and_gradient': True}
