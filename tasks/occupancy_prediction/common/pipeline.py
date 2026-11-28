"""Exact derived-target cache and bounded, ordered CPU input prefetch.

No sampling, augmentation, RNG or device calls belong in the loader callback.
The caller owns the plan/cursor; prefetch never advances optimizer state.
"""

import hashlib
import json
import os
import tempfile
import warnings
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np


def cached_target(root, source, identity, shape, build):
    source = Path(source)
    stat = source.stat()
    key = dict(version=1, source=str(source.resolve()), size=stat.st_size,
               mtime_ns=stat.st_mtime_ns, ctime_ns=stat.st_ctime_ns,
               inode=stat.st_ino, identity=identity)
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    path = Path(root) / digest[:2] / f"{digest}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as archive:
            labels = archive["labels"]
            checksum = str(archive["checksum"])
        if (labels.shape != tuple(shape) or labels.dtype != np.uint8 or
                hashlib.sha256(labels.tobytes()).hexdigest() != checksum):
            raise ValueError(f"Invalid derived occupancy cache: {path}")
        return labels
    labels = build()
    after = source.stat()
    if (after.st_size, after.st_mtime_ns, after.st_ctime_ns, after.st_ino) != (
            stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino):
        raise RuntimeError("Source changed during occupancy cache construction")
    temporary = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        with os.fdopen(descriptor, "wb") as stream:
            np.savez(stream, labels=labels, checksum=hashlib.sha256(labels.tobytes()).hexdigest())
        os.replace(temporary, path)
    except OSError as error:
        warnings.warn(f"Derived target cache write failed (errno={error.errno}); using computed labels",
                      RuntimeWarning, stacklevel=2)
    finally:
        if temporary is not None:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
            except OSError as error:
                warnings.warn(f"Derived target temporary cleanup failed (errno={error.errno})", RuntimeWarning)
    return labels


@contextmanager
def ordered_prefetch(plan, load, *, workers=1, ahead=2):
    """At most `ahead` samples in flight, yielded in the original plan order."""
    if workers < 0 or ahead < 1 or (workers and workers > ahead):
        raise ValueError("Require 0 <= workers <= ahead and ahead >= 1")
    if workers == 0:
        yield (load(item) for item in plan)
        return
    executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="occupancy-input")
    pending = deque()
    source = iter(plan)

    def submit():
        try:
            item = next(source)
        except StopIteration:
            return
        pending.append(executor.submit(load, item))

    def iterate():
        while pending:
            value = pending.popleft().result()
            # Refill before yielding so I/O overlaps the current device update.
            submit()
            yield value

    try:
        for _ in range(ahead):
            submit()
        yield iterate()
    finally:
        for future in pending:
            future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)
