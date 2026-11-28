"""Unqualified candidates; reachable only through the bounded diagnostic context."""

import math

import triton

from .fused_resampling import _segments
from .kernel_diagnosis import fixed_segment_plan


def fixed_segment_input_gradient(grad, keys, weights, shape):
    """Avoid dynamic unique/counts and keep the existing CHUNK16 summation order."""
    channels = shape[1]
    volume = shape[0] * math.prod(shape[2:])
    order, offsets, unique = fixed_segment_plan(keys, volume)
    source = grad.flatten(2).transpose(1, 2).contiguous()
    output = grad.new_empty((volume, channels))
    if volume:
        # Every output voxel, including empty segments, has exactly one writer.
        _segments[(volume,)](source, weights, order, offsets, unique, output,
                            channels, 2 ** (len(shape) - 2), volume,
                            triton.next_power_of_2(channels), 16,
                            num_warps=4, enable_fp_fusion=False)
    return output.reshape(shape[0], *shape[2:], channels).movedim(-1, 1).contiguous()
