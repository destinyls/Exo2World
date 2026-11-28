"""Experimental FP32 ordered VJPs, imported only by the isolated diagnostic opt-in."""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _axis(coord, SIZE: tl.constexpr, BORDER: tl.constexpr, ALIGN: tl.constexpr,
          UNIT: tl.constexpr):
    if UNIT == 2:
        x = coord
    elif UNIT:
        x = coord * SIZE - .5
    elif ALIGN:
        x = (coord + 1.) / 2. * (SIZE - 1)
    else:
        x = ((coord + 1.) * SIZE - 1.) / 2.
    if BORDER:
        x = tl.minimum(tl.maximum(x, 0.), SIZE - 1.)
    else:
        x = tl.minimum(tl.maximum(x, -2.), SIZE + 1.)
    low = tl.floor(x)
    return low.to(tl.int32), x - low


@triton.jit(do_not_specialize=["POINTS"])
def _edges(grid, keys, weights, POINTS, N: tl.constexpr, D: tl.constexpr,
           W: tl.constexpr, H: tl.constexpr, Z: tl.constexpr, BORDER: tl.constexpr,
           ALIGN: tl.constexpr, UNIT: tl.constexpr, BLOCK: tl.constexpr):
    K: tl.constexpr = 2 ** D
    V: tl.constexpr = W * H * Z
    edge = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    q, corner = edge // K, edge % K
    gx = tl.load(grid + q * D, q < N * POINTS, other=0.)
    gy = tl.load(grid + q * D + 1, q < N * POINTS, other=0.)
    x, fx = _axis(gx, W, BORDER, ALIGN, UNIT)
    y, fy = _axis(gy, H, BORDER, ALIGN, UNIT)
    ox, oy = (corner >> (D - 1)) & 1, (corner >> (D - 2)) & 1
    x, y = x + ox, y + oy
    index = q // POINTS * V + x + y * W
    weight = tl.where(ox == 1, fx, 1. - fx) * tl.where(oy == 1, fy, 1. - fy)
    valid = (q < N * POINTS) & (x >= 0) & (x < W) & (y >= 0) & (y < H)
    if D == 3:
        gz = tl.load(grid + q * D + 2, q < N * POINTS, other=0.)
        z, fz = _axis(gz, Z, BORDER, ALIGN, UNIT)
        oz = corner & 1
        z = z + oz
        index = index + z * W * H
        weight = weight * tl.where(oz == 1, fz, 1. - fz)
        valid = valid & (z >= 0) & (z < Z)
    tl.store(keys + edge, tl.where(valid, index, N * V), edge < N * POINTS * K)
    tl.store(weights + edge, tl.where(valid, weight, 0.), edge < N * POINTS * K)


def input_gradient(grad, grid, shape, padding, align, unit_coordinates=False):
    dims, points = len(shape) - 2, grid.numel() // (shape[0] * (len(shape) - 2))
    if shape[0] * math.prod(shape[2:]) >= 2 ** 31:
        raise ValueError("Fused grid index exceeds the qualified int32 range")
    count = shape[0] * points * 2 ** dims
    keys = torch.empty(count, device=grad.device, dtype=torch.int32)
    weights = torch.empty(count, device=grad.device, dtype=torch.float32)
    _edges[(triton.cdiv(count, 256),)](grid.contiguous(), keys, weights, points, shape[0], dims,
                                     shape[-1], shape[-2], shape[-3] if dims == 3 else 1,
                                     padding == "border", align, unit_coordinates,
                                     256, enable_fp_fusion=False)
    return segment_input_gradient(grad, keys, weights, shape)


@triton.jit
def _resize_axis(source, dest, TOTAL: tl.constexpr, INNER: tl.constexpr,
                 NI: tl.constexpr, NO: tl.constexpr, R: tl.constexpr,
                 ALIGN: tl.constexpr, SPAN: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    i = idx // INNER % NI
    outer = idx // (INNER * NI)
    inner = idx % INNER
    if ALIGN:
        start = tl.floor((i - 1).to(tl.float32) / R).to(tl.int32)
    else:
        start = tl.floor((i - .5) / R - .5).to(tl.int32)
    start = tl.maximum(start, 0)
    acc = tl.full((BLOCK,), 0, tl.float32)
    for k in range(SPAN):
        j = start + k
        if ALIGN:
            coord = j.to(tl.float32) * R
        else:
            coord = tl.maximum((j + .5) * R - .5, 0.)
        low = tl.floor(coord).to(tl.int32)
        high = tl.minimum(low + 1, NI - 1)
        weight = coord - low
        coef = tl.where(low == i, 1. - weight, 0.) + tl.where(high == i, weight, 0.)
        value = tl.load(source + (outer * NO + j) * INNER + inner,
                        (idx < TOTAL) & (j < NO), other=0.)
        acc = acc + value * coef
    tl.store(dest + idx, acc, idx < TOTAL)


def interpolate_backward(grad, input_size, scales, align):
    """Separable sparse gather: one writer per input element, no atomic reduction."""
    for axis in reversed(range(len(input_size))):
        ni, no = input_size[axis], grad.shape[axis + 2]
        ratio = ((ni - 1) / (no - 1) if no > 1 else 0.) if align else (
            1 / scales[axis] if scales[axis] is not None else ni / no)
        if ratio == 0.:
            # Degenerate axes are uncommon; retain the small reference operation.
            from .deterministic_resampling import _interpolation_matrix
            matrix = _interpolation_matrix(ni, no, scales[axis], align, grad)
            grad = (grad.movedim(axis + 2, -1) @ matrix.T).movedim(-1, axis + 2)
            continue
        shape = list(grad.shape)
        shape[axis + 2] = ni
        output = grad.new_empty(shape)
        inner = math.prod(shape[axis + 3:])
        _resize_axis[(triton.cdiv(output.numel(), 256),)](
            grad.contiguous(), output, output.numel(), inner, ni, no, ratio, align,
            math.ceil(2 / ratio) + 3, 256, enable_fp_fusion=False)
        grad = output
    return grad.contiguous()


@triton.jit
def _segments(grad, coefficients, order, offsets, unique, output,
              C: tl.constexpr, CORNERS: tl.constexpr, VOLUME: tl.constexpr, BC: tl.constexpr,
              CHUNK: tl.constexpr):
    seg = tl.program_id(0)
    key = tl.load(unique + seg)
    c = tl.arange(0, BC)
    start = tl.load(offsets + seg)
    end = tl.load(offsets + seg + 1)
    # Invalid corners share a sentinel; never walk its potentially huge segment.
    end = tl.where(key < VOLUME, end, start)
    acc = tl.full((BC,), 0., tl.float32)
    for pos in range(start, end, CHUNK):
        slots = pos + tl.arange(0, CHUNK)
        edge = tl.load(order + slots, slots < end, other=0)
        value = tl.load(grad + (edge[:, None] // CORNERS) * C + c[None, :],
                        (slots[:, None] < end) & (c[None, :] < C), other=0.)
        coefficient = tl.load(coefficients + edge, slots < end, other=0.)
        acc = acc + tl.sum(value * coefficient[:, None], axis=0)
    tl.store(output + key * C + c, acc, (c < C) & (key < VOLUME))


def segment_input_gradient(grad, keys, weights, shape):
    """Fuse gather/multiply/ordered reduction, without materializing contributions."""
    dims = len(shape) - 2
    order = keys.argsort(stable=True)
    unique, lengths = torch.unique_consecutive(keys[order], return_counts=True)
    offsets = torch.cat((lengths.new_zeros(1), lengths.cumsum(0)))
    channels = shape[1]
    source = grad.flatten(2).transpose(1, 2).contiguous()
    volume = shape[0] * math.prod(shape[2:])
    output = grad.new_zeros((volume, channels))
    if unique.numel():
        _segments[(unique.numel(),)](source, weights, order, offsets, unique, output,
                                    channels, 2 ** dims, volume, triton.next_power_of_2(channels), 16,
                                    num_warps=4, enable_fp_fusion=False)
    return output.reshape(shape[0], *shape[2:], channels).movedim(-1, 1).contiguous()


@triton.jit(do_not_specialize=["POINTS"])
def _coordinates(image, grad, grid, output, POINTS, N: tl.constexpr, C: tl.constexpr,
                 D: tl.constexpr, W: tl.constexpr, H: tl.constexpr, Z: tl.constexpr,
                 BORDER: tl.constexpr, ALIGN: tl.constexpr, BC: tl.constexpr, BP: tl.constexpr):
    q = tl.program_id(0) * BP + tl.arange(0, BP)
    c = tl.arange(0, BC)
    gx = tl.load(grid + q * D, q < N * POINTS, other=0.)
    gy = tl.load(grid + q * D + 1, q < N * POINTS, other=0.)
    x, fx = _axis(gx, W, BORDER, ALIGN, False)
    y, fy = _axis(gy, H, BORDER, ALIGN, False)
    sx = (W - 1.) / 2. if ALIGN else W / 2.
    sy = (H - 1.) / 2. if ALIGN else H / 2.
    dx = tl.full((BP,), sx, tl.float32)
    dy = tl.full((BP,), sy, tl.float32)
    if BORDER:
        px = (gx + 1.) / 2. * (W - 1.) if ALIGN else ((gx + 1.) * W - 1.) / 2.
        py = (gy + 1.) / 2. * (H - 1.) if ALIGN else ((gy + 1.) * H - 1.) / 2.
        dx = tl.where((px > 0.) & (px < W - 1.), dx, 0.)
        dy = tl.where((py > 0.) & (py < H - 1.), dy, 0.)
    if D == 3:
        gz = tl.load(grid + q * D + 2, q < N * POINTS, other=0.)
        z, fz = _axis(gz, Z, BORDER, ALIGN, False)
        sz = (Z - 1.) / 2. if ALIGN else Z / 2.
        dz = tl.full((BP,), sz, tl.float32)
        if BORDER:
            pz = (gz + 1.) / 2. * (Z - 1.) if ALIGN else ((gz + 1.) * Z - 1.) / 2.
            dz = tl.where((pz > 0.) & (pz < Z - 1.), dz, 0.)
    incoming = tl.load(grad + q[:, None] * C + c[None, :],
                       (q[:, None] < N * POINTS) & (c[None, :] < C), other=0.)
    rx = tl.full((BP,), 0., tl.float32)
    ry = tl.full((BP,), 0., tl.float32)
    rz = tl.full((BP,), 0., tl.float32)
    for corner in tl.static_range(2 ** D):
        ox, oy = (corner >> (D - 1)) & 1, (corner >> (D - 2)) & 1
        ix, iy = x + ox, y + oy
        index = q // POINTS * (W * H * Z) + ix + iy * W
        valid = (q < N * POINTS) & (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
        wx = fx if ox else 1. - fx
        wy = fy if oy else 1. - fy
        cx = dx * (1. if ox else -1.) * wy
        cy = dy * (1. if oy else -1.) * wx
        if D == 3:
            oz = corner & 1
            iz = z + oz
            index += iz * W * H
            valid = valid & (iz >= 0) & (iz < Z)
            wz = fz if oz else 1. - fz
            cx *= wz
            cy *= wz
            cz = dz * (1. if oz else -1.) * wx * wy
        feature = tl.load(image + index[:, None] * C + c[None, :],
                          valid[:, None] & (c[None, :] < C), other=0.)
        dot = tl.sum(feature * incoming, axis=1)
        rx += dot * cx
        ry += dot * cy
        if D == 3:
            rz += dot * cz
    tl.store(output + q * D, rx, q < N * POINTS)
    tl.store(output + q * D + 1, ry, q < N * POINTS)
    if D == 3:
        tl.store(output + q * D + 2, rz, q < N * POINTS)


def coordinate_gradient(grad, image, grid, padding, align):
    dims = image.ndim - 2
    n, c = image.shape[:2]
    points = grid.numel() // (n * dims)
    features = image.flatten(2).transpose(1, 2).contiguous()
    incoming = grad.flatten(2).transpose(1, 2).contiguous()
    output = torch.empty_like(grid, memory_format=torch.contiguous_format)
    _coordinates[(triton.cdiv(n * points, 8),)](
        features, incoming, grid.contiguous(), output, points, n, c, dims,
        image.shape[-1], image.shape[-2], image.shape[-3] if dims == 3 else 1,
        padding == "border", align, triton.next_power_of_2(c), 8,
        num_warps=4, enable_fp_fusion=False)
    return output
