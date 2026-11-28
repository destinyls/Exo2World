"""Fail-closed clipping without a device-to-host wait for every parameter."""

from collections.abc import Iterable

import torch


def checked_clip_grad_norm(parameters: Iterable[torch.Tensor], max_norm: float = 35.) -> torch.Tensor:
    # An L2 norm cannot be finite if any participating gradient contains NaN/Inf.
    # Keep PyTorch's existing reduction/scaling; reject before scaling non-finite gradients.
    norm = torch.nn.utils.clip_grad_norm_(parameters, max_norm, error_if_nonfinite=True)
    if not norm > 0:
        raise RuntimeError("Missing gradients or zero gradient norm")
    return norm
