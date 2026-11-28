"""Diagnostic output-layout candidate; the installed FP32 reduction is unchanged."""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _segments_channel_first(grad, coefficients, order, offsets, unique, output,
                            C: tl.constexpr, CORNERS: tl.constexpr, VOLUME: tl.constexpr,
                            BC: tl.constexpr, CHUNK: tl.constexpr, SPATIAL: tl.constexpr):
    seg = tl.program_id(0)
    key = tl.load(unique + seg)
    c = tl.arange(0, BC)
    start = tl.load(offsets + seg)
    end = tl.load(offsets + seg + 1)
    end = tl.where(key < VOLUME, end, start)
    acc = tl.full((BC,), 0., tl.float32)
    for pos in range(start, end, CHUNK):
        slots = pos + tl.arange(0, CHUNK)
        edge = tl.load(order + slots, slots < end, other=0)
        value = tl.load(grad + (edge[:, None] // CORNERS) * C + c[None, :],
                        (slots[:, None] < end) & (c[None, :] < C), other=0.)
        coefficient = tl.load(coefficients + edge, slots < end, other=0.)
        acc = acc + tl.sum(value * coefficient[:, None], axis=0)
    address = (key // SPATIAL * C + c) * SPATIAL + key % SPATIAL
    tl.store(output + address, acc, (c < C) & (key < VOLUME))


def segment_input_gradient(grad, keys, weights, shape):
    """Keep stable edges and CHUNK16; write NCHW/NCDHW without a dense copy."""
    dims = len(shape) - 2
    if dims not in (2, 3) or shape[1] < 1 or any(size < 1 for size in shape[2:]):
        raise ValueError("Expected a nonempty 2D/3D spatial shape")
    order = keys.argsort(stable=True)
    unique, lengths = torch.unique_consecutive(keys[order], return_counts=True)
    offsets = torch.cat((lengths.new_zeros(1), lengths.cumsum(0)))
    channels = shape[1]
    source = grad.flatten(2).transpose(1, 2).contiguous()
    spatial = math.prod(shape[2:])
    volume = shape[0] * spatial
    output = grad.new_zeros(shape)
    if unique.numel():
        _segments_channel_first[(unique.numel(),)](
            source, weights, order, offsets, unique, output, channels, 2 ** dims, volume,
            triton.next_power_of_2(channels), 16, spatial, num_warps=4, enable_fp_fusion=False)
    return output
