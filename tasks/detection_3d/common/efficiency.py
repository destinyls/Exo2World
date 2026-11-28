"""Opt-in execution changes that leave the local training objective unchanged."""

from collections import OrderedDict

import torch


def local_loss(losses):
    """Match MMDetection's differentiable sum, without unused logging reductions."""
    values = OrderedDict()
    for name, value in losses.items():
        if isinstance(value, torch.Tensor):
            values[name] = value.mean()
        elif isinstance(value, list):
            values[name] = sum(item.mean() for item in value)
        else:
            raise TypeError(f"{name} is not a tensor or list of tensors")
    selected = [value for name, value in values.items() if "loss" in name]
    if not selected:
        raise ValueError("No training losses")
    return sum(selected)


def coalesce_adamw_groups(optimizer):
    """Merge identical hyperparameters while retaining the existing per-parameter state."""
    if not isinstance(optimizer, torch.optim.AdamW):
        raise TypeError("Only the qualified AdamW optimizer is supported")
    groups = OrderedDict()
    for group in optimizer.param_groups:
        key = tuple(sorted((k, v) for k, v in group.items() if k != "params"))
        if key not in groups:
            groups[key] = dict(group, params=[])
        groups[key]["params"].extend(group["params"])
    optimizer.param_groups = list(groups.values())
