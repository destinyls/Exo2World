"""Rank-local state missing from ordinary MMCV model checkpoints."""

import copy
import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from mmcv.runner.hooks.lr_updater import LrUpdaterHook

from ..models.instance_bank import InstanceBank
from ..models.motion.instance_queue import InstanceQueue


BANK_FIELDS = (
    "cached_feature", "cached_anchor", "metas", "mask", "confidence",
    "temp_confidence", "instance_id", "prev_id",
)
QUEUE_FIELDS = (
    "metas", "prev_instance_id", "prev_confidence", "period",
    "instance_feature_queue", "anchor_queue", "prev_ego_status", "ego_period",
    "ego_feature_queue", "ego_anchor_queue",
)


@dataclass
class DeviceTensor:
    value: torch.Tensor
    was_cuda: bool


def pack_tree(value: Any) -> Any:
    """Detach caches without losing which tensors belong on the HCU."""
    if isinstance(value, torch.Tensor):
        return DeviceTensor(value.detach().cpu().clone(), value.is_cuda)
    if isinstance(value, dict):
        return {key: pack_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [pack_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(pack_tree(item) for item in value)
    return copy.deepcopy(value)


def unpack_tree(value: Any, device: torch.device) -> Any:
    if isinstance(value, DeviceTensor):
        return value.value.to(device) if value.was_cuda else value.value.clone()
    if isinstance(value, dict):
        return {key: unpack_tree(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [unpack_tree(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(unpack_tree(item, device) for item in value)
    return copy.deepcopy(value)


def capture_rng() -> dict:
    return dict(
        python=random.getstate(), numpy=np.random.get_state(),
        torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(),
    )


def restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state(state["cuda"])


def temporal_targets(model: torch.nn.Module) -> dict:
    targets = {}
    for name, module in model.named_modules():
        if isinstance(module, InstanceBank):
            targets[name] = (module, BANK_FIELDS)
        elif isinstance(module, InstanceQueue):
            targets[name] = (module, QUEUE_FIELDS)
        sampler = getattr(module, "sampler", None)
        if sampler is not None and hasattr(sampler, "dn_metas"):
            fields = ["dn_metas"]
            if hasattr(sampler, "indices"):
                fields.append("indices")
            targets[name + ".sampler"] = (sampler, tuple(fields))
    return targets


def capture_temporal(model: torch.nn.Module) -> dict:
    return {
        name: pack_tree({key: getattr(obj, key) for key in fields})
        for name, (obj, fields) in temporal_targets(model).items()
    }


def restore_temporal(model: torch.nn.Module, state: dict) -> None:
    targets = temporal_targets(model)
    if targets.keys() != state.keys():
        raise ValueError("Temporal module names differ from the checkpoint")
    device = next(model.parameters()).device
    for name, values in state.items():
        target, _ = targets[name]
        for key, value in unpack_tree(values, device).items():
            setattr(target, key, value)


def capture_lr_hooks(runner: Any) -> list:
    return [
        dict(index=index, type=type(hook).__name__, state=copy.deepcopy(vars(hook)))
        for index, hook in enumerate(runner.hooks)
        if isinstance(hook, LrUpdaterHook)
    ]


def restore_lr_hooks(runner: Any, state: list) -> None:
    for saved in state:
        hook = runner.hooks[saved["index"]]
        if type(hook).__name__ != saved["type"]:
            raise ValueError("Learning-rate hook differs from the checkpoint")
        vars(hook).update(copy.deepcopy(saved["state"]))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def tensor_digest(tensor: torch.Tensor) -> str:
    value = tensor.detach().cpu().contiguous()
    return hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest()
