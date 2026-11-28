"""Optional deterministic host preparation; no model execution in loader threads."""

import hashlib
from dataclasses import dataclass


@dataclass(frozen=True)
class PreparedTraining:
    adapter: str
    frame_id: str
    target_sha256: str
    kwargs: dict


def map_tensors(value, function):
    import torch

    if torch.is_tensor(value):
        return function(value)
    if isinstance(value, dict):
        return {key: map_tensors(item, function) for key, item in value.items()}
    if isinstance(value, list):
        return [map_tensors(item, function) for item in value]
    if isinstance(value, tuple):
        return tuple(map_tensors(item, function) for item in value)
    return value


def prepare_training_sample(adapter, sensor, target, *, pin_memory=True):
    """Build exactly the existing native kwargs on CPU, keeping original inputs intact."""
    if "_prepared_training" in sensor:
        raise ValueError("Sample is already prepared")

    def pin(tensor):
        if tensor.device.type != "cpu" or tensor.requires_grad:
            raise ValueError("Host preparation must not execute model/device computation")
        return tensor.pin_memory() if pin_memory else tensor

    kwargs = map_tensors(adapter.loss_inputs(sensor, target, "cpu"), pin)
    prepared = PreparedTraining(type(adapter).__module__, sensor["frame_id"],
                                hashlib.sha256(target.tobytes()).hexdigest(), kwargs)
    return dict(sensor, _prepared_training=prepared)


def training_kwargs(adapter, sensor, target):
    prepared = sensor.get("_prepared_training")
    if prepared is None:
        return adapter.loss_inputs(sensor, target, adapter.device)
    if (not isinstance(prepared, PreparedTraining)
            or prepared.adapter != type(adapter).__module__
            or prepared.frame_id != sensor["frame_id"]
            or prepared.target_sha256 != hashlib.sha256(target.tobytes()).hexdigest()):
        raise ValueError("Prepared training input identity mismatch")
    return map_tensors(prepared.kwargs, lambda t: t.to(adapter.device, non_blocking=True))
