"""Small distributed coordination helpers; single-device behavior is unchanged."""

import functools
import os


def broadcast_buffers(model, broadcast=None):
    """Collectives require contiguous payloads, unlike registered TPV buffers."""
    if broadcast is None:
        from torch.distributed import broadcast
    for buffer in model.buffers():
        payload = buffer.contiguous()
        broadcast(payload, src=0)
        if payload is not buffer:
            buffer.copy_(payload)


def rank_zero(function):
    """Prepare shared private sources once, propagating build errors to every rank."""
    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        if int(os.environ.get("WORLD_SIZE", "1")) == 1:
            return function(*args, **kwargs)
        import torch.distributed as dist
        if not dist.is_initialized():
            raise RuntimeError("Initialize the process group before native source preparation")
        message = [None]
        if dist.get_rank() == 0:
            try:
                message[0] = (True, function(*args, **kwargs))
            except Exception as error:
                message[0] = (False, f"{type(error).__name__}: {error}")
        dist.broadcast_object_list(message, src=0)
        success, value = message[0]
        if not success:
            raise RuntimeError(f"Rank-zero {function.__name__} failed: {value}")
        return value
    return wrapped
