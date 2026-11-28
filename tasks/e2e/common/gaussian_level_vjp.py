"""FP32 Gaussian level VJP with the qualified sequential summation order.

Only the independent ordered Gaussian profile imports this module. Pointwise
arithmetic is unfused; channel reductions and the sampling forward stay ATen.
"""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['Q'])
def _points(source, grid, incoming, group_weights, indices, coefficients, dx_out, dy_out,
            Q, C: tl.constexpr, G: tl.constexpr,
            H: tl.constexpr, W: tl.constexpr,
            SC: tl.constexpr, SH: tl.constexpr, SW: tl.constexpr,
            BQ: tl.constexpr, BC: tl.constexpr):
    q = tl.program_id(0) * BQ + tl.arange(0, BQ)
    c = tl.arange(0, BC)
    gx = tl.load(grid + q * 2, q < Q, other=0)
    gy = tl.load(grid + q * 2 + 1, q < Q, other=0)
    x = ((gx + 1.) * W - 1.) / 2.
    y = ((gy + 1.) * H - 1.) / 2.
    x0, y0 = tl.floor(x), tl.floor(y)
    g = tl.load(incoming + q[:, None] * C + c[None, :],
                (q[:, None] < Q) & (c[None, :] < C), other=0)
    w = tl.load(group_weights + q[:, None] * G + c[None, :] // (C // G),
                (q[:, None] < Q) & (c[None, :] < C), other=0)
    g = g * w
    dx = tl.full((BQ, BC), 0, tl.float32)
    dy = tl.full((BQ, BC), 0, tl.float32)
    for k in tl.static_range(4):
        ix, iy = x0 + (k % 2), y0 + (k // 2)
        valid = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
        cx, cy = tl.minimum(tl.maximum(ix, 0), W-1).to(tl.int32), tl.minimum(tl.maximum(iy, 0), H-1).to(tl.int32)
        wx = (x-x0) if k % 2 else (x0+1.-x)
        wy = (y-y0) if k // 2 else (y0+1.-y)
        tl.store(indices + q * 4 + k, cy * W + cx, q < Q)
        tl.store(coefficients + q * 4 + k, tl.where(valid, wx * wy, 0.), q < Q)
        value = tl.load(source + c[None, :] * SC + cy[:, None] * SH + cx[:, None] * SW,
                        (q[:, None] < Q) & (c[None, :] < C), other=0)
        value = (value * g) * valid[:, None].to(tl.float32)
        derivative_x = wy if k % 2 else -wy
        derivative_y = wx if k // 2 else -wx
        dx = dx + value * derivative_x[:, None]
        dy = dy + value * derivative_y[:, None]
    mask = (q[:, None] < Q) & (c[None, :] < C)
    tl.store(dx_out + q[:, None] * C + c[None, :], dx, mask)
    tl.store(dy_out + q[:, None] * C + c[None, :], dy, mask)


@triton.jit
def _segments(incoming, weights, coefficients, order, offsets, output,
              C: tl.constexpr, G: tl.constexpr, BC: tl.constexpr):
    pixel = tl.program_id(0)
    c = tl.arange(0, BC)
    begin = tl.load(offsets + pixel)
    end = tl.load(offsets + pixel + 1)
    acc = tl.full((BC,), 0, tl.float32)
    # No tree reduction or atomics: this is the reference segment_reduce loop.
    for pos in range(begin, end):
        edge = tl.load(order + pos)
        q = edge // 4
        grad = tl.load(incoming + q * C + c, c < C, other=0)
        weight = tl.load(weights + q * G + c // (C // G), c < C, other=0)
        coef = tl.load(coefficients + edge)
        contribution = (grad * weight) * coef
        acc = acc + contribution
    tl.store(output + pixel * C + c, acc, c < C)


def level_vjp(feature, locations, weights, incoming):
    """Equivalent to autograd(level_output), restricted to compact B=1 FP32."""
    if feature.device.type != 'cuda' or feature.dtype != torch.float32 or feature.shape[0] != 1:
        raise ValueError('Fused Gaussian level VJP requires accelerator FP32 and batch one')
    _, channels, height, width = feature.shape
    queries, groups = locations.shape[1], weights.shape[-1]
    if not queries or channels % groups:
        raise ValueError('Nonempty compact queries and divisible groups required')
    grid = (2 * locations - 1).contiguous()
    incoming, weights = incoming.contiguous(), weights.contiguous()
    indices = torch.empty((queries, 4), device=feature.device, dtype=torch.int64)
    coefficients = torch.empty((queries, 4), device=feature.device, dtype=torch.float32)
    dx = torch.empty((queries, channels), device=feature.device, dtype=torch.float32)
    dy = torch.empty_like(dx)
    block_c = triton.next_power_of_2(channels)
    _points[(triton.cdiv(queries, 16),)](
        feature, grid, incoming, weights, indices, coefficients, dx, dy,
        queries, channels, groups, height, width, *feature.stride()[1:],
        16, block_c, num_warps=4, enable_fp_fusion=False)
    flat = indices.flatten()
    order = flat.argsort(stable=True)
    lengths = torch.bincount(flat, minlength=height * width)
    offsets = torch.cat((lengths.new_zeros(1), lengths.cumsum(0)))
    feature_grad = torch.empty((height * width, channels), device=feature.device, dtype=torch.float32)
    _segments[(height * width,)](incoming, weights, coefficients, order, offsets, feature_grad,
                                channels, groups, block_c, num_warps=4, enable_fp_fusion=False)
    # Preserve ATen's exact channel reduction and normalized-coordinate chain.
    location_grad = torch.stack((dx.sum(-1) * (width / 2), dy.sum(-1) * (height / 2)), -1) * 2
    sampled = torch.ops.aten.grid_sampler_2d(feature, grid.unsqueeze(2), 0, 0, False)
    sampled = sampled.squeeze(-1).transpose(1, 2).reshape(1, queries, groups, channels // groups)
    weight_grad = (incoming.reshape_as(sampled) * sampled).sum(-1)
    return (feature_grad.T.reshape_as(feature), location_grad.unsqueeze(0), weight_grad)
