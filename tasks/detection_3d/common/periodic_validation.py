"""Validation boundaries shared by all temporal detection training profiles."""

import random
from contextlib import contextmanager

import numpy as np
import torch


def validation_due(step: int, interval: int, *, smoke: bool = False) -> bool:
    if interval <= 0 or step < 0:
        raise ValueError("Positive validation interval and nonnegative step required")
    return not smoke and step > 0 and step % interval == 0


@contextmanager
def preserve_training_state(model, device, synchronize_buffers=None):
    """Validation must not consume training RNG or alter rank-local BN state."""
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    modes = [(module, module.training) for module in model.modules()]
    buffers = [(buffer, buffer.detach().clone()) for buffer in model.buffers()]
    try:
        if synchronize_buffers is not None:
            # Match the rank-0 checkpoint used by independent validation.
            for buffer, _ in buffers:
                synchronize_buffers(buffer)
        model.eval()
        yield
    finally:
        with torch.no_grad():
            for buffer, saved in buffers:
                buffer.copy_(saved)
        for module, training in modes:
            module.training = training
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng, device)
