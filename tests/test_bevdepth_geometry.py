import importlib.util
import unittest
from pathlib import Path

import numpy as np

path = Path(__file__).resolve().parents[1] / "tasks/detection_3d/bevdepth/geometry.py"
spec = importlib.util.spec_from_file_location("bevdepth_geometry_test", path)
geometry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(geometry)


class BEVDepthGeometryTests(unittest.TestCase):
    def camera(self):
        return dict(
            sensor2lidar_rotation=np.eye(3),
            sensor2lidar_translation=[0, 0, 0],
            cam_intrinsic=[[100, 0, 640], [0, 100, 352], [0, 0, 1]],
        )

    def test_nearest_depth_is_order_independent_and_padding_is_empty(self):
        points = np.array([[0, 0, 10], [0, 0, 5], [0, 0, -2], [1000, 0, 2]])
        a = geometry.project_depth(points, self.camera(), np.eye(3))
        b = geometry.project_depth(points[::-1], self.camera(), np.eye(3))
        np.testing.assert_array_equal(a, b)
        self.assertEqual(a[220, 400], 5.0)
        self.assertEqual(np.count_nonzero(a), 1)
        self.assertEqual(a[440:].sum(), 0.0)

    def test_canonical_rotation_preserves_camera_depth(self):
        transform = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        camera = self.camera()
        camera["sensor2lidar_rotation"] = transform
        points = np.array([[2, 1, 10], [3, -2, 5]])
        a = geometry.project_depth(points, self.camera(), np.eye(3))
        b = geometry.project_depth(points, camera, transform)
        np.testing.assert_array_equal(a, b)

    def test_camera_matrices_invert_projection(self):
        camera = self.camera()
        camera["sensor2lidar_translation"] = [2, 1, 0.5]
        sensor, intrinsic, ida = geometry.camera_matrices(camera)
        point = np.array([5, 3, 10, 1.0])
        cam = np.linalg.inv(sensor) @ point
        pixel = intrinsic[:3, :3] @ cam[:3]
        ray = np.linalg.inv(intrinsic[:3, :3]) @ (np.linalg.inv(ida[:3, :3]) @ (ida[:3, :3] @ pixel))
        np.testing.assert_allclose((sensor @ np.r_[ray, 1])[:3], point[:3], atol=2e-6)

    def test_invalid_points_do_not_become_depth(self):
        values = geometry.project_depth(np.array([[0, 0, 0], [np.nan, 0, 1]]), self.camera(), np.eye(3))
        self.assertEqual(values.sum(), 0)


if __name__ == "__main__":
    unittest.main()
