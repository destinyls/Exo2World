import numpy as np
import pytest

from tasks.occupancy_prediction.common.grid import GridSpec, aggregate_native, sparse_target
from tasks.occupancy_prediction.common.metrics import OccupancyMetrics


def test_unknown_is_not_free_and_thin_surface_survives():
    a = np.full((8, 4, 4), 17, dtype=np.uint8)
    a[0, 0, 0] = 4
    g = GridSpec((0., 0., 0.), (2, 1, 1), .4)
    assert aggregate_native(a, g, origin=(0., 0., 0.)).reshape(-1).tolist() == [4, 0]
    a[4, 0, 0] = 0
    assert aggregate_native(a, g, origin=(0., 0., 0.)).reshape(-1).tolist() == [4, 255]


def test_geometry_rejects_misaligned_or_out_of_range():
    a = np.zeros((4, 4, 4), dtype=np.uint8)
    for g in (GridSpec((.05, 0., 0.), (1, 1, 1), .4), GridSpec((0., 0., 0.), (2, 1, 1), .4)):
        with pytest.raises(ValueError):
            aggregate_native(a, g, origin=(0., 0., 0.))


def test_sparse_axis_identity():
    a = np.arange(24).reshape(2, 3, 4)
    s = sparse_target(a)
    assert np.array_equal(a[tuple(s[:, :3].T)], s[:, 3])


def test_semantic_mistakes_can_be_geometrically_correct():
    m = OccupancyMetrics(["gt:a"])
    t = np.array([1, 2, 0, 255]).reshape(2, 2, 1)
    p = np.array([2, 2, 0, 1]).reshape(2, 2, 1)
    m.update("gt:a", p, t)
    r = m.result()
    assert r["occupied_iou"] == 1.
    assert r["semantic_miou"] == .25
    assert r["valid_voxels"] == 3
    with pytest.raises(ValueError):
        m.update("gt:a", p, t)


def test_metrics_require_complete_coverage_and_integer_predictions():
    m = OccupancyMetrics(["a", "b"])
    with pytest.raises(ValueError):
        m.result()
    with pytest.raises(ValueError):
        m.update("a", np.ones((1, 1, 1)) * .5, np.ones((1, 1, 1), dtype=int))
    with pytest.raises(ValueError):
        OccupancyMetrics(["a", "a"])
