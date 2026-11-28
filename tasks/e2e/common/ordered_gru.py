"""Use the native ATen GRU path instead of the fused backend RNN backward."""
from contextlib import contextmanager

import torch


def _without_fused_backend(original):
    def forward(*args, **kwargs):
        with torch.backends.cudnn.flags(enabled=False):
            return original(*args, **kwargs)
    return forward


@contextmanager
def installed(model):
    changed = []
    try:
        for module in model.modules():
            if not isinstance(module, torch.nn.GRU):
                continue
            if module.dropout:
                raise ValueError('GRU dropout stream changes are not qualified')
            changed.append((module, 'forward' in module.__dict__, module.__dict__.get('forward')))
            module.forward = _without_fused_backend(module.forward)
        if not changed:
            raise ValueError('Expected a GRU module')
        yield
    finally:
        for module, had_override, previous in changed:
            if had_override:
                module.forward = previous
            else:
                del module.forward


def check(device):
    generator = torch.Generator(device=device).manual_seed(43)
    layer = torch.nn.GRU(32, 32, num_layers=4).to(device)
    x = torch.randn(6, 9, 32, generator=generator, device=device, requires_grad=True)
    h = torch.randn(4, 9, 32, generator=generator, device=device, requires_grad=True)
    dy = torch.randn(6, 9, 32, generator=generator, device=device)
    dh = torch.randn(4, 9, 32, generator=generator, device=device)
    inputs = (x, h, *layer.parameters())
    expected = layer(x, h)
    native_grad = torch.autograd.grad(expected, inputs, (dy, dh))
    with installed(layer):
        actual = layer(x, h)
        ordered_grad = torch.autograd.grad(actual, inputs, (dy, dh))
        repeat_grad = torch.autograd.grad(layer(x, h), inputs, (dy, dh))
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)
    for a, b, c in zip(ordered_grad, native_grad, repeat_grad):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(a, c, rtol=0, atol=0)
    return dict(status='passed', native_formula_and_gradients=True, repeated_backward_bitwise=True)
