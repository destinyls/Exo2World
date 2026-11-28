"""Diagnostic-only deformable attention backward using ordered grid sums."""
import importlib
from contextlib import contextmanager

import torch
from torch.autograd.function import once_differentiable

from .ordered_grid import grid_sample


def reference(value, shapes, locations, weights):
    """The upstream PyTorch MSDA formula, with ordered sampling derivatives."""
    batch, _, heads, channels = value.shape
    queries, points = locations.shape[1], locations.shape[4]
    shapes = shapes.tolist()
    levels = value.split([height*width for height, width in shapes], dim=1)
    grids = 2 * locations - 1
    samples = []
    for level, (height, width) in enumerate(shapes):
        feature = levels[level].flatten(2).transpose(1, 2).reshape(batch*heads, channels, height, width)
        grid = grids[:, :, :, level].transpose(1, 2).flatten(0, 1)
        samples.append(grid_sample(feature, grid, align_corners=False))
    attention = weights.transpose(1, 2).reshape(batch*heads, 1, queries, len(shapes)*points)
    output = (torch.stack(samples, dim=-2).flatten(-2)*attention).sum(-1)
    return output.view(batch, heads*channels, queries).transpose(1, 2).contiguous()


@once_differentiable
def backward(ctx, grad_output):
    value, shapes, starts, locations, weights = ctx.saved_tensors
    if value.dtype != torch.float32:
        raise ValueError('Ordered deform diagnostic supports native FP32 only')
    with torch.enable_grad():
        variables = [item.detach().requires_grad_() for item in (value, locations, weights)]
        result = reference(variables[0], shapes, variables[1], variables[2])
        grads = torch.autograd.grad(result, variables, grad_output)
    return grads[0], None, None, grads[1], grads[2], None


@contextmanager
def installed(device):
    module = importlib.import_module(
        'projects.mmdet3d_plugin.GenAD.modules.multi_scale_deformable_attn_function')
    function = module.MultiScaleDeformableAttnFunction_fp32
    original = function.backward
    generator = torch.Generator(device=device).manual_seed(43)
    shapes = torch.tensor([[5, 7], [3, 4]], dtype=torch.long, device=device)
    starts = torch.tensor([0, 35], dtype=torch.long, device=device)
    value = torch.randn(2, 47, 2, 8, device=device, generator=generator, requires_grad=True)
    locations = torch.rand(2, 11, 2, 2, 4, 2, device=device, generator=generator, requires_grad=True)
    weights = torch.rand(2, 11, 2, 2, 4, device=device, generator=generator, requires_grad=True)
    incoming = torch.randn(2, 11, 16, device=device, generator=generator)
    expected = function.apply(value, shapes, starts, locations, weights, 64)
    grads = torch.autograd.grad(expected, (value, locations, weights), incoming)
    torch.testing.assert_close(reference(value, shapes, locations, weights), expected, rtol=1e-4, atol=1e-5)
    function.backward = staticmethod(backward)
    try:
        actual = function.apply(value, shapes, starts, locations, weights, 64)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        actual_grads = torch.autograd.grad(actual, (value, locations, weights), incoming)
        for a, b in zip(actual_grads, grads):
            torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)
        yield
    finally:
        function.backward = staticmethod(original)
