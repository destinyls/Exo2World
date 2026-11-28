"""Native DCNv2 forward with a differentiable, ordered bilinear backward."""
from contextlib import contextmanager

import torch
from torch.autograd.function import once_differentiable
from torch.nn.modules.utils import _pair

from .ordered_grid import grid_sample


def reference(x, offset, weight, bias, mask, stride, padding, dilation):
    batch, channels, height, width = x.shape
    out_channels, per_group, kh, kw = weight.shape
    oh, ow = offset.shape[-2:]
    points = kh * kw
    groups = channels // per_group
    offset_groups = offset.shape[1] // (2 * points)
    if channels % offset_groups or out_channels % groups:
        raise ValueError('DCNv2 groups mismatch')
    sy, sx = _pair(stride)
    py, px = _pair(padding)
    dy, dx = _pair(dilation)
    options = dict(device=x.device, dtype=x.dtype)
    ky, kx = torch.meshgrid(torch.arange(kh, **options), torch.arange(kw, **options), indexing='ij')
    oy, ox = torch.meshgrid(torch.arange(oh, **options), torch.arange(ow, **options), indexing='ij')
    base_y = oy[None] * sy - py + ky.reshape(-1, 1, 1) * dy
    base_x = ox[None] * sx - px + kx.reshape(-1, 1, 1) * dx
    offsets = offset.reshape(batch, offset_groups, points, 2, oh, ow)
    samples = []
    per_offset = channels // offset_groups
    for group in range(offset_groups):
        y = base_y + offsets[:, group, :, 0]
        xx = base_x + offsets[:, group, :, 1]
        grid = torch.stack(((xx+.5)*2/width-1, (y+.5)*2/height-1), -1)
        grid = grid.permute(0, 2, 3, 1, 4).reshape(batch, oh, ow*points, 2)
        feature = x[:, group*per_offset:(group+1)*per_offset]
        sampled = grid_sample(feature, grid, align_corners=False)
        sampled = sampled.reshape(batch, per_offset, oh, ow, points).permute(0, 1, 4, 2, 3)
        if mask is not None:
            sampled = sampled * mask[:, group*points:(group+1)*points, None].transpose(1, 2)
        samples.append(sampled)
    sampled = torch.cat(samples, dim=1)
    result = []
    for group in range(groups):
        w = weight[group*(out_channels//groups):(group+1)*(out_channels//groups)].flatten(1)
        values = sampled[:, group*per_group:(group+1)*per_group].flatten(1, 2).flatten(2)
        result.append(torch.matmul(w, values).reshape(batch, out_channels//groups, oh, ow))
    output = torch.cat(result, dim=1)
    return output if bias is None else output + bias[None, :, None, None]


class _DCN(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, offset, weight, bias, mask, stride, padding, dilation, native):
        ctx.save_for_backward(x, offset, weight, bias, mask)
        ctx.options = stride, padding, dilation
        return native(x, offset, weight, bias, stride, padding, dilation, mask)

    @staticmethod
    @once_differentiable
    def backward(ctx, incoming):
        variables = [value.detach().requires_grad_() if value is not None else None for value in ctx.saved_tensors]
        with torch.enable_grad():
            output = reference(*variables, *ctx.options)
            gradients = iter(torch.autograd.grad(output, [v for v in variables if v is not None], incoming))
        return tuple(next(gradients) if v is not None else None for v in variables) + (None,)*4


@contextmanager
def installed(device):
    import torchvision.ops as ops
    original = ops.deform_conv2d
    generator = torch.Generator(device=device).manual_seed(43)
    for groups, offset_groups in ((1, 1), (2, 2)):
        x = torch.randn(2, 4, 5, 7, device=device, generator=generator, requires_grad=True)
        offset = (torch.randn(2, 18*offset_groups, 5, 7, device=device, generator=generator)*.15).requires_grad_()
        weight = torch.randn(6, 4//groups, 3, 3, device=device, generator=generator, requires_grad=True)
        bias = torch.randn(6, device=device, generator=generator, requires_grad=True)
        mask = torch.rand(2, 9*offset_groups, 5, 7, device=device, generator=generator, requires_grad=True)
        expected = original(x, offset, weight, bias, padding=1, mask=mask)
        actual = reference(x, offset, weight, bias, mask, 1, 1, 1)
        incoming = torch.randn(expected.shape, device=device, generator=generator)
        a = torch.autograd.grad(expected, (x, offset, weight, bias, mask), incoming)
        b = torch.autograd.grad(actual, (x, offset, weight, bias, mask), incoming)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
        for first, second in zip(a, b):
            torch.testing.assert_close(first, second, rtol=1e-4, atol=1e-5)

    def ordered(x, offset, weight, bias=None, stride=(1, 1), padding=(0, 0), dilation=(1, 1), mask=None):
        return _DCN.apply(x, offset, weight, bias, mask, stride, padding, dilation, original)

    ops.deform_conv2d = ordered
    try:
        yield
    finally:
        ops.deform_conv2d = original
