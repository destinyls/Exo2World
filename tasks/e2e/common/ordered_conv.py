"""Scoped Conv2d bias reduction; preserve native forward and weight derivatives."""
from contextlib import contextmanager
from types import MethodType

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable


class _Conv2d(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, stride, padding, dilation, groups):
        ctx.save_for_backward(x, weight)
        ctx.options = stride, padding, dilation, groups
        return F.conv2d(x, weight, bias, stride, padding, dilation, groups)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        stride, padding, dilation, groups = ctx.options
        dx, dw, _ = torch.ops.aten.convolution_backward(
            grad, x, weight, [weight.shape[0]], stride, padding, dilation,
            False, [0, 0], groups, [ctx.needs_input_grad[0], ctx.needs_input_grad[1], False])
        # One contiguous reduction per channel, instead of backend bias atomics.
        db = grad.movedim(1, 0).contiguous().flatten(1).sum(1) if ctx.needs_input_grad[2] else None
        return dx, dw, db, None, None, None, None


def forward(module, x):
    if module.padding_mode != 'zeros' or isinstance(module.padding, str):
        raise ValueError('Ordered bias requires numeric, zero-padded Conv2d')
    return _Conv2d.apply(x, module.weight, module.bias, module.stride,
                         module.padding, module.dilation, module.groups)


@contextmanager
def installed(model):
    """Patch only biased convolutions; state_dict and optimizer identities stay intact."""
    changed = []
    try:
        for module in model.modules():
            if isinstance(module, torch.nn.Conv2d) and module.bias is not None:
                had_override = 'forward' in module.__dict__
                previous = module.__dict__.get('forward')
                changed.append((module, had_override, previous))
                module.forward = MethodType(forward, module)
        yield
    finally:
        for module, had_override, previous in changed:
            if had_override:
                module.forward = previous
            else:
                del module.forward


def check(device):
    generator = torch.Generator(device=device).manual_seed(43)
    layer = torch.nn.Conv2d(4, 6, 3, padding=1, groups=2).to(device)
    x = torch.randn((2, 4, 5, 7), generator=generator, device=device, requires_grad=True)
    expected = layer(x)
    incoming = torch.randn(expected.shape, generator=generator, device=device)
    reference = torch.autograd.grad(expected, (x, layer.weight, layer.bias), incoming)
    with installed(layer):
        actual = layer(x)
        gradients = torch.autograd.grad(actual, (x, layer.weight, layer.bias), incoming)
        repeated = torch.autograd.grad(layer(x), (x, layer.weight, layer.bias), incoming)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for a, b in zip(gradients, reference):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(gradients[2], repeated[2], rtol=0, atol=0)
    return {'status': 'passed', 'native_forward_bitwise': True, 'repeat_bias_bitwise': True}
