from types import SimpleNamespace

import numpy as np
import pytest

from tasks.detection_3d.common.experiment import candidate_steps, lr_scale
from tasks.detection_3d.common.image_geometry import ImageGeometry
from tasks.detection_3d.common.multiview_inputs import camera_geometry, project_targets
from tasks.detection_3d.common.schema import CAMERAS


def test_original_geometry_keeps_calibration_and_all_pixels():
    original = ImageGeometry("original")
    scaled = ImageGeometry()
    assert original.resize_wh == original.pad_wh == (1280, 704)
    np.testing.assert_array_equal(original.affine, np.eye(3))
    k = np.array([[1000., 0, 640], [0, 1000., 352], [0, 0, 1.]])
    frame = SimpleNamespace(model_to_global=np.eye(4), cameras={
        c: dict(intrinsic=k, camera_to_global=np.eye(4)) for c in CAMERAS})
    raw_k, _, projection = camera_geometry(frame, frame, original)
    small_k, _, _ = camera_geometry(frame, frame, scaled)
    np.testing.assert_allclose(raw_k[0, :3, :3], k)
    np.testing.assert_allclose(small_k[0, :3, :3], scaled.affine @ k)
    point = np.array([4., 0, 10., 1.])
    projected = projection[0] @ point
    np.testing.assert_allclose(projected[:2]/projected[2], [1040., 352.])


def test_auxiliary_boxes_use_the_original_image_boundary():
    geometry = ImageGeometry("original")
    k = np.eye(4)
    k[:3, :3] = [[1000, 0, 640], [0, 1000, 352], [0, 0, 1]]
    boxes = np.array([[4., 0, 10., 1., 1., 1., 0., 0., 0.]])
    out = project_targets(boxes, np.array([0]), k, np.eye(4), geometry)
    assert len(out["labels"]) == 1
    np.testing.assert_allclose(out["centers2d"][0], [1040., 352.])
    assert out["boxes2d"][0, 2] > 800
    small = project_targets(boxes, np.array([0]), ImageGeometry().affine @ k[:3, :3], np.eye(4))
    np.testing.assert_allclose(small["centers2d"], out["centers2d"]*.625)


def test_fresh_100k_schedule_and_validation_budget():
    assert candidate_steps(100000) == list(range(12000, 100001, 2000))
    assert len(candidate_steps(100000)) == 45
    assert lr_scale(50000, 100000) == pytest.approx(.5005)
    assert lr_scale(99999, 100000) == pytest.approx(.001, abs=1e-8)
    assert lr_scale(50000, 200000) > lr_scale(50000, 100000)


def test_unknown_geometry_fails():
    with pytest.raises(ValueError):
        ImageGeometry("stretch")


def test_bevdepth_original_depth_and_projection_agree():
    from tasks.detection_3d.bevdepth.geometry import camera_matrices, project_depth

    camera = dict(sensor2lidar_rotation=np.eye(3), sensor2lidar_translation=[0, 0, 0],
                  cam_intrinsic=[[1000, 0, 640], [0, 1000, 352], [0, 0, 1]])
    points = np.array([[4., 0, 10.], [8., 0, 20.], [0, 3.5, 10.]])
    original = ImageGeometry("original")
    depth = project_depth(points, camera, np.eye(3), geometry=original)
    assert depth.shape == (704, 1280)
    assert depth[352, 1040] == 10
    assert depth[702, 640] == 10
    _, intrinsic, ida = camera_matrices(camera, geometry=original)
    np.testing.assert_array_equal(ida, np.eye(4))
    np.testing.assert_allclose(intrinsic[:3, :3], camera["cam_intrinsic"])
    legacy = project_depth(points, camera, np.eye(3))
    np.testing.assert_array_equal(legacy, project_depth(points, camera, np.eye(3), geometry=ImageGeometry()))
    assert legacy.shape == (448, 800)
