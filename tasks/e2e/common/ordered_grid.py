"""Opt-in diagnostic grid backward with ordered gradient accumulation.

Keep the ATen forward and bilinear derivative formula, without atomic sums.
No optimizer, precision, interpolation or padding change.
Not installed by any training entry point.
"""
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable


class OrderedGrid(torch.autograd.Function):
    @staticmethod
    def forward(ctx, source, grid, padding, align):
        ctx.save_for_backward(source, grid)
        ctx.padding, ctx.align = padding, align
        return torch.ops.aten.grid_sampler_2d(source, grid, 0, padding, align)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        source, grid = ctx.saved_tensors
        grad_source = grad_grid = None
        if any(ctx.needs_input_grad[:2]):
            n, channels, height, width = source.shape
            xy = grid.reshape(n, -1, 2)
            x, y = xy.unbind(-1)
            if ctx.align:
                x, y = ((x + 1) / 2) * (width - 1), ((y + 1) / 2) * (height - 1)
            else:
                x, y = ((x + 1) * width - 1) / 2, ((y + 1) * height - 1) / 2
            scale_x, scale_y = ((width-1)/2, (height-1)/2) if ctx.align else (width/2, height/2)
            multiplier_x = torch.full_like(x, scale_x)
            multiplier_y = torch.full_like(y, scale_y)
            if ctx.padding == 1:
                multiplier_x = multiplier_x * ((x > 0) & (x < width-1))
                multiplier_y = multiplier_y * ((y > 0) & (y < height-1))
                x, y = x.clamp(0, width - 1), y.clamp(0, height - 1)
            x0, y0 = x.floor(), y.floor()
            neighbors = [(x0, y0, (x0+1-x)*(y0+1-y)),
                         (x0+1, y0, (x-x0)*(y0+1-y)),
                         (x0, y0+1, (x0+1-x)*(y-y0)),
                         (x0+1, y0+1, (x-x0)*(y-y0))]
            batch = torch.arange(n, device=source.device)[:, None] * height * width
            indices, weights, validities = [], [], []
            for ix, iy, weight in neighbors:
                valid = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
                indices.append(batch + iy.clamp(0, height-1).long()*width + ix.clamp(0, width-1).long())
                weights.append(torch.where(valid, weight, 0))
                validities.append(valid)
            incoming = grad_output.reshape(n, channels, -1).transpose(1, 2)
            if ctx.needs_input_grad[1]:
                derivatives = [(-(y0+1-y), -(x0+1-x)), (y0+1-y, -(x-x0)),
                               (-(y-y0), x0+1-x), (y-y0, x-x0)]
                source_flat = source.permute(0, 2, 3, 1).reshape(-1, channels)
                dx, dy = torch.zeros_like(incoming), torch.zeros_like(incoming)
                for index, valid, (wx, wy) in zip(indices, validities, derivatives):
                    values = source_flat[index] * incoming * valid[..., None]
                    dx = dx + values * wx[..., None]
                    dy = dy + values * wy[..., None]
                grad_grid = torch.stack((dx.sum(-1)*multiplier_x, dy.sum(-1)*multiplier_y), -1).reshape_as(grid)
        if ctx.needs_input_grad[0]:
            indices = torch.stack(indices, -1).reshape(-1)
            weights = torch.stack(weights, -1)
            order = indices.argsort(stable=True)
            lengths = torch.bincount(indices, minlength=n*height*width)
            result = source.new_empty((n*height*width, channels))
            # Bound temporary storage for wide history BEV tensors.
            for start in range(0, channels, 32):
                values = (incoming[..., start:start+32, None] * weights[..., None, :])
                values = values.transpose(-1, -2).reshape(-1, min(32, channels-start))
                result[:, start:start+32] = torch.segment_reduce(values[order], 'sum', lengths=lengths)
            grad_source = result.reshape(n, height, width, channels).permute(0, 3, 1, 2)
        return grad_source, grad_grid, None, None


def grid_sample(source, grid, mode='bilinear', padding_mode='zeros', align_corners=None):
    if source.ndim != 4 or mode != 'bilinear' or padding_mode not in ('zeros', 'border'):
        raise ValueError('Ordered diagnostic grid supports 2D bilinear zeros/border only')
    if source.dtype not in (torch.float32, torch.float64) or grid.dtype != source.dtype:
        raise ValueError('Ordered diagnostic grid requires matching FP32 or FP64 tensors')
    if not torch.isfinite(grid).all():
        raise ValueError('Nonfinite sampling grid')
    return OrderedGrid.apply(source, grid, int(padding_mode == 'border'), bool(align_corners))


@contextmanager
def installed():
    """Process-local, scoped replacement used only in independent probes."""
    original = F.grid_sample

    def training_only(source, grid, mode='bilinear', padding_mode='zeros', align_corners=None):
        if not torch.is_grad_enabled() or not (source.requires_grad or grid.requires_grad):
            return original(source, grid, mode=mode, padding_mode=padding_mode, align_corners=align_corners)
        return grid_sample(source, grid, mode=mode, padding_mode=padding_mode, align_corners=align_corners)

    F.grid_sample = training_only
    try:
        yield
    finally:
        F.grid_sample = original


def check(device):
    """New operator check on the actual probe device, not a full model audit."""
    generator = torch.Generator(device=device).manual_seed(43)
    for padding in ('zeros', 'border'):
        for align in (False, True):
            source = torch.randn(2, 5, 7, 9, generator=generator, device=device, requires_grad=True)
            grid = (torch.rand(2, 6, 8, 2, generator=generator, device=device)*3-1.5).requires_grad_()
            weight = torch.randn(2, 5, 6, 8, generator=generator, device=device)
            expected = F.grid_sample(source, grid, padding_mode=padding, align_corners=align)
            actual = grid_sample(source, grid, padding_mode=padding, align_corners=align)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            a = torch.autograd.grad(actual, (source, grid), weight)
            b = torch.autograd.grad(expected, (source, grid), weight)
            for x, y in zip(a, b):
                torch.testing.assert_close(x, y, rtol=1e-4, atol=1e-5)
            again = grid_sample(source, grid, padding_mode=padding, align_corners=align)
            c = torch.autograd.grad(again, (source, grid), weight)
            for x, y in zip(a, c):
                torch.testing.assert_close(x, y, rtol=0, atol=0)
