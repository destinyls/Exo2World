"""Diagnostic-only MMCV MSDeformAttn value VJP; native forward/other VJPs stay intact."""

from contextlib import contextmanager

import torch


def value_gradient(value, spatial_shapes, locations, attention, incoming):
    from .fused_resampling import input_gradient

    if value.device.type != "cuda" or value.dtype != torch.float32:
        raise ValueError("Ordered attention diagnosis requires accelerator FP32")
    batch, size, heads, channels = value.shape
    _, queries, _, levels, points, _ = locations.shape
    sizes = spatial_shapes.tolist()
    if len(sizes) != levels or sum(h * w for h, w in sizes) != size:
        raise ValueError("MSDeformAttn level layout mismatch")
    result = torch.empty_like(value)
    upstream = incoming.reshape(batch, queries, heads, channels).permute(0, 2, 3, 1)
    start = 0
    for level, (height, width) in enumerate(sizes):
        grid = locations[:, :, :, level].permute(0, 2, 1, 3, 4).reshape(batch * heads, queries, points, 2)
        weight = attention[:, :, :, level].permute(0, 2, 1, 3)
        grad = (upstream[..., None] * weight[:, :, None]).reshape(batch * heads, channels, queries, points)
        dx = input_gradient(grad, grid, (batch * heads, channels, height, width),
                            "zeros", False, unit_coordinates=True)
        dx = dx.reshape(batch, heads, channels, height * width).permute(0, 3, 1, 2)
        result[:, start:start + height * width].copy_(dx)
        start += height * width
    return result


@contextmanager
def attention_value_diagnosis(enabled=False):
    if not enabled:
        yield
        return
    from mmcv import _ext

    from .deterministic_resampling import _timed

    native = _ext.ms_deform_attn_backward

    def backward(value, shapes, starts, locations, attention, incoming,
                 grad_value, grad_locations, grad_attention, **kwargs):
        with _timed("attention_native_backward"):
            native(value, shapes, starts, locations, attention, incoming,
                   grad_value, grad_locations, grad_attention, **kwargs)
        with _timed("attention_ordered_value_backward"):
            grad_value.copy_(value_gradient(value, shapes, locations, attention, incoming))

    _ext.ms_deform_attn_backward = backward
    try:
        yield
    finally:
        _ext.ms_deform_attn_backward = native
