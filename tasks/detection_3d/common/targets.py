"""Explicit conversion of canonical targets into a model's current-frame boxes."""

import numpy as np

from .schema import CLASSES


def target_arrays(target, missing_velocity="error"):
    if missing_velocity not in ("error", "zero"):
        raise ValueError("Unsupported missing velocity policy")
    count = len(target.names)
    boxes = np.asarray(target.boxes, dtype=np.float32).reshape(-1, 7)
    velocity = np.array(target.velocities, dtype=np.float32, copy=True).reshape(-1, 2)
    valid = np.asarray(target.velocity_valid, dtype=bool)
    if boxes.shape[0] != count or velocity.shape[0] != count or valid.shape != (count,):
        raise ValueError("Inconsistent current-target lengths")
    if not np.isfinite(boxes).all() or not np.isfinite(velocity).all():
        raise ValueError("Non-finite current target")
    if not valid.all() and missing_velocity == "error":
        raise ValueError("Unavailable same-phase velocity; explicitly select zero policy or add a masked loss")
    velocity[~valid] = 0
    labels = np.array([CLASSES.index(name) for name in target.names], dtype=np.int64)
    return np.concatenate((boxes, velocity), axis=1), labels
