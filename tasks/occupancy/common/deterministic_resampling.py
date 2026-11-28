"""Opt-in, process-local resampling diagnosis with native forwards and ordered backwards."""

import contextlib
import itertools
import math
from collections import Counter

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

_GRID = F.grid_sample
_INTERPOLATE = F.interpolate
_EVENTS = None
_FUSED = False


@contextlib.contextmanager
def _timed(name):
    if _EVENTS is None:
        yield
        return
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    try:
        yield
    finally:
        end.record()
        _EVENTS.append((name, start, end))


def _native_interpolate(image, size=None, scale=None, mode="nearest", align=None, recompute=None, antialias=False):
    if mode != "bilinear" or image.ndim != 4 or antialias:
        return _INTERPOLATE(image, size, scale, mode, align, recompute, antialias)
    if (size is None) == (scale is None) or (recompute and size is not None):
        return _INTERPOLATE(image, size, scale, mode, align, recompute, antialias)
    output_size = (size, size) if isinstance(size, int) else size
    scales = (float(scale), float(scale)) if isinstance(scale, (int, float)) else scale
    if recompute:
        output_size = tuple(math.floor(n * s) for n, s in zip(image.shape[2:], scales))
        scales = None
    # F.interpolate selects a different forward decomposition in strict mode.
    # Retain its original ATen forward; our autograd function owns the backward.
    return torch.ops.aten.upsample_bilinear2d.vec(image, output_size, bool(align), scales)


def _ordered_input_gradient(grad, grid, shape, padding, align):
    if _FUSED:
        if grad.device.type != "cuda" or grad.dtype != torch.float32:
            raise ValueError("Fused resampling requires accelerator FP32")
        from .fused_resampling import input_gradient
        return input_gradient(grad, grid, shape, padding, align)
    dimensions = len(shape) - 2
    sizes = tuple(reversed(shape[2:]))
    coords = grid.reshape(shape[0], -1, dimensions)
    low, fraction = [], []
    for axis, size in enumerate(sizes):
        x = ((coords[..., axis] + 1) / 2 * (size - 1) if align
             else ((coords[..., axis] + 1) * size - 1) / 2)
        x = x.clamp(0, size - 1) if padding == "border" else x.clamp(-2, size + 1)
        base = x.floor()
        low.append(base.long())
        fraction.append(x - base)
    points = coords.shape[1]
    volume = 1
    for size in sizes:
        volume *= size
    batch = torch.arange(shape[0], device=grid.device)[:, None]
    indices, weights = [], []
    for corner in itertools.product((0, 1), repeat=dimensions):
        index = batch * volume
        weight = torch.ones_like(fraction[0])
        valid = torch.ones_like(fraction[0], dtype=torch.bool)
        stride = 1
        for axis, (offset, size) in enumerate(zip(corner, sizes)):
            location = low[axis] + offset
            valid = valid & (location >= 0) & (location < size)
            index = index + location * stride
            weight = weight * (fraction[axis] if offset else 1 - fraction[axis])
            stride *= size
        indices.append(torch.where(valid, index, shape[0] * volume))
        weights.append(torch.where(valid, weight, 0))
    keys = torch.stack(indices, -1).flatten()
    values = torch.stack(weights, -1).flatten()
    order = keys.argsort(stable=True)
    unique, lengths = torch.unique_consecutive(keys[order], return_counts=True)
    point_ids = torch.div(order, 2 ** dimensions, rounding_mode="floor")
    ordered_weights = values[order, None]
    source = grad.reshape(shape[0], shape[1], points).transpose(1, 2).reshape(-1, shape[1])
    output = grad.new_zeros((shape[0] * volume + 1, shape[1]))
    # Stable key order and one reduction per segment replace colliding atomic adds.
    # Bound the contribution buffer independently of the model's channel count.
    for start in range(0, shape[1], 32):
        contribution = source[:, start:start + 32][point_ids] * ordered_weights
        reduced = torch.segment_reduce(contribution, "sum", lengths=lengths, axis=0)
        output[:, start:start + 32].index_copy_(0, unique, reduced)
    return output[:-1].reshape(shape[0], *shape[2:], shape[1]).movedim(-1, 1).contiguous()


def _grid_gradient(grad, image, grid, padding, align):
    if _FUSED:
        from .fused_resampling import coordinate_gradient
        return coordinate_gradient(grad, image, grid, padding, align)
    sizes = tuple(reversed(image.shape[2:]))
    dims = len(sizes)
    coords = grid.reshape(image.shape[0], -1, dims)
    low, fraction, chain = [], [], []
    for axis, size in enumerate(sizes):
        x = ((coords[..., axis] + 1) / 2 * (size - 1) if align
             else ((coords[..., axis] + 1) * size - 1) / 2)
        derivative = torch.full_like(x, (size - 1) / 2 if align else size / 2)
        if padding == "border":
            derivative = derivative * ((x > 0) & (x < size - 1))
            x = x.clamp(0, size - 1)
        else:
            x = x.clamp(-2, size + 1)
        low.append(x.floor().long())
        fraction.append(x - x.floor())
        chain.append(derivative)
    features = image.flatten(2).transpose(1, 2)
    output_grad = grad.flatten(2).transpose(1, 2)
    result = torch.zeros_like(coords)
    batch = torch.arange(image.shape[0], device=image.device)[:, None]
    for corner in itertools.product((0, 1), repeat=dims):
        index = torch.zeros_like(low[0])
        valid = torch.ones_like(index, dtype=torch.bool)
        stride = 1
        for axis, (offset, size) in enumerate(zip(corner, sizes)):
            location = low[axis] + offset
            valid = valid & (location >= 0) & (location < size)
            index = index + location.clamp(0, size - 1) * stride
            stride *= size
        channel_product = (features[batch, index] * output_grad).sum(-1) * valid
        for axis in range(dims):
            weight = chain[axis] * (1 if corner[axis] else -1)
            for other in range(dims):
                if other != axis:
                    weight = weight * (fraction[other] if corner[other] else 1 - fraction[other])
            result[..., axis] += channel_product * weight
    return result.reshape_as(grid)


class _GridSample(torch.autograd.Function):
    @staticmethod
    def forward(ctx, image, grid, padding, align):
        ctx.save_for_backward(image, grid)
        ctx.padding, ctx.align = padding, align
        return _GRID(image, grid, mode="bilinear", padding_mode=padding, align_corners=align)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        image, grid = ctx.saved_tensors
        with _timed("grid_input_backward"):
            image_grad = (_ordered_input_gradient(grad, grid, image.shape, ctx.padding, ctx.align)
                          if ctx.needs_input_grad[0] else None)
        with _timed("grid_coordinate_backward"):
            grid_grad = (_grid_gradient(grad, image, grid, ctx.padding, ctx.align)
                         if ctx.needs_input_grad[1] else None)
        return image_grad, grid_grad, None, None


def grid_sample(image, grid, mode="bilinear", padding_mode="zeros", align_corners=None):
    if not torch.is_grad_enabled() or not (image.requires_grad or grid.requires_grad):
        return _GRID(image, grid, mode, padding_mode, align_corners)
    if image.ndim not in (4, 5) or mode != "bilinear" or padding_mode not in ("zeros", "border"):
        raise ValueError("Ordered resampling supports 2D/3D bilinear sampling with zeros/border padding only")
    if image.dtype not in (torch.float32, torch.float64) or grid.dtype != image.dtype:
        raise ValueError("Ordered resampling diagnosis requires matching FP32/FP64 tensors")
    if not torch.isfinite(grid).all():
        raise ValueError("Non-finite sampling coordinates")
    return _GridSample.apply(image, grid, padding_mode, bool(align_corners))


def _interpolation_matrix(size_in, size_out, scale, align, reference):
    ratio = ((size_in - 1) / (size_out - 1) if size_out > 1 else 0) if align else (
        1 / scale if scale is not None else size_in / size_out)
    coordinate = torch.arange(size_out, dtype=reference.dtype, device=reference.device)
    coordinate = coordinate * ratio if align else ((coordinate + .5) * ratio - .5).clamp_min(0)
    low = coordinate.floor().long()
    high = (low + 1).clamp_max(size_in - 1)
    weight = coordinate - low
    row = torch.arange(size_in, device=reference.device)[:, None]
    return (row == low[None]) * (1 - weight[None]) + (row == high[None]) * weight[None]


class _Interpolate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, image, size, scale, mode, align, recompute):
        result = _native_interpolate(image, size, scale, mode, align, recompute)
        ctx.input_size, ctx.output_size, ctx.align = image.shape[2:], result.shape[2:], align
        scale = (scale,) * len(ctx.input_size) if isinstance(scale, (float, int)) else scale
        ctx.scales = (None,) * len(ctx.input_size) if scale is None or recompute else tuple(scale)
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        with _timed("interpolate_backward"):
            if _FUSED:
                if grad.device.type != "cuda" or grad.dtype != torch.float32:
                    raise ValueError("Fused resampling requires accelerator FP32")
                from .fused_resampling import interpolate_backward
                grad = interpolate_backward(grad, ctx.input_size, ctx.scales, ctx.align)
                return grad, None, None, None, None, None
            for i in reversed(range(len(ctx.input_size))):
                matrix = _interpolation_matrix(ctx.input_size[i], ctx.output_size[i],
                                               ctx.scales[i], ctx.align, grad)
                grad = (grad.movedim(i + 2, -1) @ matrix.T).movedim(-1, i + 2)
        return grad.contiguous(), None, None, None, None, None


def interpolate(image, size=None, scale_factor=None, mode="nearest", align_corners=None,
                recompute_scale_factor=None, antialias=False):
    if mode not in ("bilinear", "trilinear") or not torch.is_grad_enabled() or not image.requires_grad:
        return _native_interpolate(image, size, scale_factor, mode, align_corners, recompute_scale_factor, antialias)
    if antialias or image.dtype not in (torch.float32, torch.float64):
        raise ValueError("Ordered interpolation diagnosis requires FP32/FP64 and no antialiasing")
    return _Interpolate.apply(image, size, scale_factor, mode, bool(align_corners), recompute_scale_factor)


@contextlib.contextmanager
def resampling_diagnosis(enabled=False, events=None, fused=False):
    """Scoped substitution inside a dedicated process, including checkpoint recomputation."""
    global _EVENTS, _FUSED
    counts = Counter()
    if fused and not enabled:
        raise ValueError("Fused VJPs require explicit resampling diagnosis")
    if not enabled:
        yield counts
        return
    if F.grid_sample is not _GRID or F.interpolate is not _INTERPOLATE:
        raise RuntimeError("Resampling hooks already installed; use an isolated process")
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()

    def sampled(*args, **kwargs):
        counts["grid_sample"] += 1
        return grid_sample(*args, **kwargs)

    def resized(*args, **kwargs):
        counts["interpolate"] += 1
        return interpolate(*args, **kwargs)

    F.grid_sample, F.interpolate = sampled, resized
    _EVENTS = events
    _FUSED = fused
    # Use PyTorch's deterministic indexing/reduction kernels where available.
    # Unsupported operations must raise, rather than silently running atomics.
    torch.use_deterministic_algorithms(True)
    try:
        yield counts
    finally:
        F.grid_sample, F.interpolate = _GRID, _INTERPOLATE
        _EVENTS = None
        _FUSED = False
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
