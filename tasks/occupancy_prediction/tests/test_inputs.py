import numpy as np
import pytest

from tasks.occupancy_prediction.common.inputs import bev_inputs, canonical_labels, depth_target, free_last
from tasks.occupancy_prediction.common.runtime import adapt_geometry


def test_label_roundtrip_and_unknown():
    a = np.arange(17, dtype=np.uint8)
    assert np.array_equal(canonical_labels(free_last(a)), a)
    assert free_last(np.array([255])).tolist() == [255]
    with pytest.raises(ValueError):
        canonical_labels(np.array([17]))


def test_camera_and_geometry_override():
    cfg = {"num_cams": 6, "inner": [{"pc_range": [0] * 6}], "x": [-50, 50, .8]}
    got = adapt_geometry(cfg)
    assert got["num_cams"] == 4
    assert got["inner"][0]["pc_range"][2] == -4
    assert got["x"] == [-40, 40, .8]
    for native_type in ("BEVFormer", "OA_SpatialCrossAttention", "DA_SpatialCrossAttention"):
        assert adapt_geometry({"type": native_type})["num_cams"] == 4


def test_nearest_lidar_depth_and_behind_camera(tmp_path):
    points = np.array([[2., 2., 2., 0., 0.], [4., 4., 4., 0., 0.], [-1., -1., -1., 0., 0.]], dtype=np.float32)
    path = tmp_path / "lidar.bin"
    points.tofile(path)
    sensor = dict(lidar_path=path, native_lidar_to_reference=np.eye(4), ego2img=np.tile(np.eye(4), (1, 4, 1, 1)))
    depth = depth_target(sensor)
    assert depth.shape == (4, 704, 1280)
    assert np.all(depth[:, 1, 1] == 2)
    assert np.count_nonzero(depth) == 4


def test_stereo_image_and_calibration_orders():
    pytest.importorskip("torch")
    t = 3
    images = np.zeros((t, 4, 3, 704, 1280), dtype=np.float32)
    for time in range(t):
        for camera in range(4):
            images[time, camera] = 10 * time + camera
    cams = np.tile(np.eye(4), (t, 4, 1, 1))
    for time in range(t):
        cams[time, :, 0, 3] = np.arange(4) + 10 * time
    sensor = dict(images=images, camera_to_reference=cams, intrinsics=np.tile(np.eye(4), (t, 4, 1, 1)),
                  ego_to_global=np.tile(np.eye(4), (t, 1, 1)))
    out = bev_inputs(sensor, "cpu", stereo=True)
    assert tuple(out[-1].shape) == (1, 4, 4)
    pixels = out[0][0, :, 0, 0, 0].numpy() * 58.395 + 123.675
    np.testing.assert_allclose(pixels, [20, 10, 0, 21, 11, 1, 22, 12, 2, 23, 13, 3], atol=1e-5)
    assert out[1][0, :, 0, 3].tolist() == [20, 21, 22, 23, 10, 11, 12, 13, 0, 1, 2, 3]
