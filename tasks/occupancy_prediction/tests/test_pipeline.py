import errno
import random
import time

import numpy as np
import pytest

from tasks.occupancy_prediction.common.grid import GridSpec, aggregate_native
from tasks.occupancy_prediction.common.pipeline import cached_target, ordered_prefetch


def reference(a, shape, factor):
    blocks = a.reshape(shape[0], factor, shape[1], factor, shape[2], factor)
    result = np.full(shape, 255, dtype=np.uint8)
    best = np.zeros(shape, dtype=np.int64)
    result[(blocks == 17).all(axis=(1, 3, 5))] = 0
    for label in range(1, 17):
        count = (blocks == label).sum(axis=(1, 3, 5))
        take = count > best
        result[take], best[take] = label, count[take]
    return result


@pytest.mark.parametrize("factor", [1, 2, 4])
def test_histogram_exact_including_ties_unknown_free_and_chunk_boundary(factor):
    shape = (21, 23, 19)
    a = np.random.default_rng(42).choice(np.array([*range(18), 255], dtype=np.uint8),
                                       size=tuple(x * factor for x in shape))
    a[:factor, :factor, :factor] = 17
    a[factor:2*factor, :factor, :factor] = 255
    actual = aggregate_native(a, GridSpec((0., 0., 0.), shape, factor * .1), origin=(0., 0., 0.))
    np.testing.assert_array_equal(actual, reference(a, shape, factor))


@pytest.mark.parametrize("bad", [-1, 18, 256])
def test_histogram_rejects_invalid(bad):
    a = np.full((4, 4, 4), bad, dtype=np.int32)
    with pytest.raises(ValueError, match="Unmapped"):
        aggregate_native(a, GridSpec((0., 0., 0.), (1, 1, 1), .4), origin=(0., 0., 0.))


def test_cache_exact_invalidation_and_corruption(tmp_path):
    source = tmp_path / "source"
    source.write_bytes(b"original")
    target = np.array([0, 1, 255], dtype=np.uint8).reshape(3, 1, 1)
    calls = []
    def build():
        calls.append(1)
        return target.copy()
    def get(identity="v1"):
        return cached_target(tmp_path / "cache", source, identity, target.shape, build)
    np.testing.assert_array_equal(get(), get())
    assert len(calls) == 1
    get("v2")
    source.write_bytes(b"changed source")
    get()
    assert len(calls) == 3
    for path in (tmp_path / "cache").rglob("*.npz"):
        np.savez(path, labels=target, checksum="corrupt")
    with pytest.raises(ValueError, match="Invalid derived"):
        get()


def test_prefetch_keeps_order_and_does_not_consume_rng():
    rng = random.getstate()
    def load(i):
        time.sleep(.002 * (3 - i % 3))
        return i
    with ordered_prefetch(range(9), load, workers=2, ahead=2) as items:
        assert list(items) == list(range(9))
    assert random.getstate() == rng


def test_cache_refuses_source_mutation_during_build(tmp_path):
    source = tmp_path / "source"
    source.write_bytes(b"original")
    def build():
        source.write_bytes(b"changed")
        return np.zeros((1, 1, 1), dtype=np.uint8)
    with pytest.raises(RuntimeError, match="Source changed"):
        cached_target(tmp_path / "cache", source, "grid", (1, 1, 1), build)
    assert not list(tmp_path.rglob("*.npz"))


def test_cache_write_failure_keeps_valid_computed_target(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.write_bytes(b"original")
    labels = np.full((2, 2, 2), 4, dtype=np.uint8)
    def no_space(*args):
        raise OSError(errno.ENOSPC, "No space left")
    monkeypatch.setattr("tasks.occupancy_prediction.common.pipeline.os.replace", no_space)
    with pytest.warns(RuntimeWarning, match="using computed labels"):
        result = cached_target(tmp_path / "cache", source, "grid", labels.shape, lambda: labels)
    np.testing.assert_array_equal(result, labels)
    assert source.read_bytes() == b"original"
    assert not list((tmp_path / "cache").rglob("*.tmp"))
    assert not list((tmp_path / "cache").rglob("*.npz"))


def test_prefetch_resume_restarts_at_consumed_cursor():
    expected = [("gt" if i % 2 else "virtual", i) for i in range(4)]
    seen = []
    with ordered_prefetch(expected, lambda x: x, workers=1, ahead=2) as stream:
        seen.extend([next(stream), next(stream)])
    # Some future inputs may have loaded, but the saved sampler cursor is still 2.
    with ordered_prefetch(expected[len(seen):], lambda x: x, workers=1, ahead=2) as stream:
        seen.extend(stream)
    assert seen == expected


def test_prefetch_failure_propagates_and_workers_join():
    finished = []
    def load(i):
        if i == 1:
            raise ValueError("bad input")
        finished.append(i)
        return i
    with pytest.raises(ValueError, match="bad input"):
        with ordered_prefetch(range(4), load, workers=1, ahead=2) as items:
            list(items)
    assert 0 in finished


def test_serial_prefetch_and_argument_validation():
    with ordered_prefetch([1, 2], lambda x: x * 2, workers=0) as items:
        assert list(items) == [2, 4]
    with pytest.raises(ValueError):
        with ordered_prefetch([], lambda x: x, workers=3, ahead=2):
            pass
