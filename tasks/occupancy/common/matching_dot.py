"""Diagnostic-only fixed-chunk dot products for detached matching costs."""

import torch


def _validate(left, right):
    if (left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[1]
            or not left.shape[1] or not left.shape[0] or not right.shape[0]):
        raise ValueError("Nonempty matching matrices with a shared reduction axis required")
    if left.requires_grad or right.requires_grad:
        raise ValueError("Matching-only candidate requires detached cost inputs")
    if left.dtype != torch.float32 or right.dtype != torch.float32:
        raise ValueError("FP32 matching costs required")
    if not left.is_cuda or right.device != left.device or not torch.version.hip:
        raise ValueError("This unqualified candidate requires one HCU device")


def matching_dot(left, right):
    """Return [queries, targets]; no atomics, no autograd, no formal hook."""
    _validate(left, right)
    from .matching_dot_kernel import launch
    return launch(left, right)


def matching_dot_ordered(left, right, *, blocked=False):
    """Diagnostic binary-mask path retaining voxel-order FP32 additions."""
    _validate(left, right)
    if not torch.isfinite(left).all() or not ((right == 0) | (right == 1)).all():
        raise ValueError("Ordered matching requires finite costs and binary masks")
    from .matching_dot_ordered_kernel import launch
    return launch(left, right, blocked=blocked)
