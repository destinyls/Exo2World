"""Diagnostic C64 stride VJP with the qualified HCU reduction tree explicit."""

import torch
import triton
import triton.language as tl

from .fused_resampling import _axis
from .fused_resampling import coordinate_gradient as installed_coordinate_gradient


@triton.jit
def _fold_halves(value, BP: tl.constexpr, WIDTH: tl.constexpr):
    halves = tl.permute(tl.reshape(value, (BP, 2, WIDTH // 2)), (0, 2, 1))
    low, high = tl.split(halves)
    return low + high


@triton.jit
def _sum64(value, BP: tl.constexpr):
    # v11 gfx936: adjacent channel pairs, then lane XOR 16, 8, 4, 2, 1.
    pair = tl.sum(tl.reshape(value, (BP, 32, 2)), axis=2)
    pair = _fold_halves(pair, BP, 32)
    pair = _fold_halves(pair, BP, 16)
    pair = _fold_halves(pair, BP, 8)
    pair = _fold_halves(pair, BP, 4)
    pair = _fold_halves(pair, BP, 2)
    return tl.sum(pair, axis=1)


@triton.jit(do_not_specialize=["POINTS"])
def _coordinates64(image, grad, grid, output, POINTS, N: tl.constexpr,
                   W: tl.constexpr, H: tl.constexpr, Z: tl.constexpr,
                   IB: tl.constexpr, IC: tl.constexpr, IV: tl.constexpr,
                   GB: tl.constexpr, GC: tl.constexpr, GP: tl.constexpr,
                   BORDER: tl.constexpr, ALIGN: tl.constexpr, BP: tl.constexpr):
    q = tl.program_id(0) * BP + tl.arange(0, BP)
    c = tl.arange(0, 64)
    gx = tl.load(grid + q * 3, q < N * POINTS, other=0.)
    gy = tl.load(grid + q * 3 + 1, q < N * POINTS, other=0.)
    gz = tl.load(grid + q * 3 + 2, q < N * POINTS, other=0.)
    x, fx = _axis(gx, W, BORDER, ALIGN, False)
    y, fy = _axis(gy, H, BORDER, ALIGN, False)
    z, fz = _axis(gz, Z, BORDER, ALIGN, False)
    dx = tl.full((BP,), (W - 1.) / 2. if ALIGN else W / 2., tl.float32)
    dy = tl.full((BP,), (H - 1.) / 2. if ALIGN else H / 2., tl.float32)
    dz = tl.full((BP,), (Z - 1.) / 2. if ALIGN else Z / 2., tl.float32)
    if BORDER:
        px = (gx + 1.) / 2. * (W - 1.) if ALIGN else ((gx + 1.) * W - 1.) / 2.
        py = (gy + 1.) / 2. * (H - 1.) if ALIGN else ((gy + 1.) * H - 1.) / 2.
        pz = (gz + 1.) / 2. * (Z - 1.) if ALIGN else ((gz + 1.) * Z - 1.) / 2.
        dx = tl.where((px > 0.) & (px < W - 1.), dx, 0.)
        dy = tl.where((py > 0.) & (py < H - 1.), dy, 0.)
        dz = tl.where((pz > 0.) & (pz < Z - 1.), dz, 0.)
    incoming = tl.load(grad + (q[:, None] // POINTS) * GB + c[None, :] * GC
                       + (q[:, None] % POINTS) * GP, q[:, None] < N * POINTS, other=0.)
    rx = tl.full((BP,), 0., tl.float32)
    ry = tl.full((BP,), 0., tl.float32)
    rz = tl.full((BP,), 0., tl.float32)
    for corner in tl.static_range(8):
        ox, oy, oz = (corner >> 2) & 1, (corner >> 1) & 1, corner & 1
        ix, iy, iz = x + ox, y + oy, z + oz
        index = ix + iy * W + iz * W * H
        valid = ((q < N * POINTS) & (ix >= 0) & (ix < W)
                 & (iy >= 0) & (iy < H) & (iz >= 0) & (iz < Z))
        wx = fx if ox else 1. - fx
        wy = fy if oy else 1. - fy
        wz = fz if oz else 1. - fz
        cx = dx * (1. if ox else -1.) * wy
        cy = dy * (1. if oy else -1.) * wx
        cx *= wz
        cy *= wz
        cz = dz * (1. if oz else -1.) * wx * wy
        feature = tl.load(image + (q[:, None] // POINTS) * IB + c[None, :] * IC
                          + index[:, None] * IV, valid[:, None], other=0.)
        dot = _sum64(feature * incoming, BP)
        rx += dot * cx
        ry += dot * cy
        rz += dot * cz
    tl.store(output + q * 3, rx, q < N * POINTS)
    tl.store(output + q * 3 + 1, ry, q < N * POINTS)
    tl.store(output + q * 3 + 2, rz, q < N * POINTS)


def coordinate_gradient(grad, image, grid, padding, align):
    """Only the observed HIP FP32 C64 3D path changes; all other paths fall back."""
    if (not torch.version.hip or image.ndim != 5 or image.shape[1] != 64
            or image.dtype != torch.float32 or image.device.type != "cuda"):
        return installed_coordinate_gradient(grad, image, grid, padding, align)
    features, incoming = image.flatten(2), grad.flatten(2)
    n = image.shape[0]
    points = grid.numel() // (n * 3)
    output = torch.empty_like(grid, memory_format=torch.contiguous_format)
    _coordinates64[(triton.cdiv(n * points, 8),)](
        features, incoming, grid.contiguous(), output, points, n,
        image.shape[-1], image.shape[-2], image.shape[-3],
        *features.stride(), *incoming.stride(), padding == "border", align, 8,
        num_warps=4, enable_fp_fusion=False)
    return output
