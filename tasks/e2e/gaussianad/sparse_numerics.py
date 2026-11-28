"""Opt-in fixed-order duplicate-voxel sums for isolated numerical validation."""
import os

import torch


def coalesce_sum(features, inverse, size, *, ordered=None):
    if ordered is None:
        ordered = os.environ.get('GAUSSIANAD_ORDERED_COALESCE', '0') == '1'
    if not ordered:
        return features.new_zeros((size, features.shape[-1])).index_add(0, inverse, features)
    # Stable sorting preserves anchor order inside each voxel. Each segment
    # reduction has its own output, unlike floating-point atomic index_add.
    order = torch.argsort(inverse, stable=True)
    counts = torch.bincount(inverse, minlength=size)
    return torch.segment_reduce(features[order], 'sum', lengths=counts)
