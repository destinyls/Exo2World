"""Bounded image prefetch: CPU-only, deterministic, no sampler/RNG changes."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

from .fourcam import FourCameraData


class PreparedCameraData(FourCameraData):
    def __init__(self, source, images):
        self.__dict__ = source.__dict__.copy()
        self.prepared_images = images

    def images(self, index):
        # Keep model/adapter-side mutations isolated from repeated history frames.
        return self.prepared_images[index].clone()


def prepare_images(data, index, offsets):
    indices = {data.neighbor(index, offset) for offset in offsets}
    indices.discard(None)
    if index not in indices:
        raise ValueError('The current frame must be included')
    return PreparedCameraData(data, {i: data.images(i) for i in sorted(indices)})


@contextmanager
def training_batches(adapter, data, indices, device, *, prefetch=0):
    """Prepare only immutable images off-thread; all native input/device work stays on the caller.

    `indices` is the already sampled plan. Checkpoints store its consumed cursor,
    never the look-ahead cursor. No future image is added beyond adapter offsets.
    """
    if prefetch not in (0, 1, 2):
        raise ValueError('Prefetch must be 0, 1 or 2')
    if not prefetch:
        yield (adapter.train_inputs(data, i, device) for i in indices)
        return
    offsets = adapter.TRAIN_FRAME_OFFSETS
    pending, source = deque(), iter(indices)
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='e2e-images')

    def submit():
        index = next(source, None)
        if index is not None:
            pending.append((index, executor.submit(prepare_images, data, index, offsets)))

    def iterate():
        while pending:
            index, future = pending.popleft()
            prepared = future.result()
            submit()
            yield adapter.train_inputs(prepared, index, device)

    try:
        for _ in range(prefetch):
            submit()
        yield iterate()
    finally:
        for _, future in pending:
            future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)
