from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REFINE = Path(__file__).resolve().parents[1] / "data_processing" / "refine_occ005"
sys.path.insert(0, str(REFINE))
VIDEO_UTILS = Path(__file__).resolve().parents[1] / "videox_fun" / "utils"
sys.path.insert(0, str(VIDEO_UTILS))

from exo2world_geometry import preprocess_frame, scale_intrinsic  # noqa: E402
from instance_ellipsoid_renderer import render_nuscenes_camera_ellipsoid_frame, scaled_intrinsic  # noqa: E402
from instance_gaussian_utils import RenderConfig  # noqa: E402
from video_preprocess import resize_frame_for_model  # noqa: E402


class NativeConditionGeometryTest(unittest.TestCase):
    def setUp(self) -> None:
        self.intrinsic = np.array([[1068.966, 0.0, 975.737], [0.0, 1068.966, 539.945], [0.0, 0.0, 1.0]])

    def test_native_render_keeps_off_center_calibration(self) -> None:
        original = self.intrinsic.copy()
        occ = scale_intrinsic(self.intrinsic, 1920, 1080, source_width=1920, source_height=1080)
        box = scaled_intrinsic(self.intrinsic, 1920, 1080, source_width=1920, source_height=1080)
        np.testing.assert_array_equal(occ, original)
        np.testing.assert_array_equal(box, original)
        np.testing.assert_array_equal(self.intrinsic, original)

    def test_legacy_camera_uses_its_own_dimensions(self) -> None:
        result = scaled_intrinsic(self.intrinsic, 1600, 900, source_width=1600, source_height=900)
        np.testing.assert_array_equal(result, self.intrinsic)

    def test_unknown_or_invalid_native_size_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            scaled_intrinsic(self.intrinsic, 1920, 1080)
        with self.assertRaisesRegex(ValueError, "positive"):
            scaled_intrinsic(self.intrinsic, 1920, 1080, source_width=0, source_height=1080)

    def test_existing_cover_crop_projection_remains_consistent(self) -> None:
        points = np.array([[1.0, 0.5, 10.0], [-3.0, -0.6, 15.0]])
        raw = (self.intrinsic @ points.T).T
        raw = raw[:, :2] / raw[:, 2:]
        target = scale_intrinsic(self.intrinsic)
        projected = (target @ points.T).T
        projected = projected[:, :2] / projected[:, 2:]
        expected = raw * (2.0 / 3.0)
        expected[:, 1] -= 8.0
        np.testing.assert_allclose(projected, expected)

    def test_occ_and_box_training_projection_match(self) -> None:
        occ = scale_intrinsic(self.intrinsic, 1280, 704, source_width=1920, source_height=1080)
        box = scaled_intrinsic(self.intrinsic, 1280, 704, source_width=1920, source_height=1080)
        np.testing.assert_array_equal(occ, box)
        expected = self.intrinsic.copy()
        expected[:2] *= 2.0 / 3.0
        expected[1, 2] -= 8.0
        np.testing.assert_allclose(occ, expected)

    def test_inference_cover_crop_preserves_native_geometry(self) -> None:
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        frame[12, 30] = (11, 22, 33)
        result = resize_frame_for_model(
            frame,
            (704, 1280),
            mode="cover",
            expected_source_size=(1080, 1920),
            interpolation=0,
        )
        self.assertEqual(result.shape, (704, 1280, 3))
        np.testing.assert_array_equal(result[0, 20], (11, 22, 33))

    def test_inference_rejects_pre_resized_condition(self) -> None:
        frame = np.zeros((704, 1280, 3), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "native resolution"):
            resize_frame_for_model(
                frame,
                (704, 1280),
                mode="cover",
                expected_source_size=(1080, 1920),
            )

    def test_training_and_inference_preprocess_are_pixel_identical(self) -> None:
        frame = np.random.default_rng(43).integers(0, 256, size=(1080, 1920, 3), dtype=np.uint8)
        expected = preprocess_frame(frame)
        actual = resize_frame_for_model(frame, (704, 1280), mode="cover", expected_source_size=(1080, 1920))
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(frame.shape, (1080, 1920, 3))

    def test_rendered_box_is_centered_on_native_principal_point(self) -> None:
        center = np.array([0.0, 0.0, 20.0])
        corners = np.array([[x, y, z] for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (19.0, 21.0)])
        box = SimpleNamespace(
            name="vehicle.car", center=center, wlh=np.array([2.0, 2.0, 2.0]),
            orientation=SimpleNamespace(rotation_matrix=np.eye(3)), corners=lambda: corners.T,
        )
        cfg = RenderConfig(
            image_height=1080, image_width=1920, grid_resolution=9, point_radius=2,
            min_depth=0.51, max_depth=120.0, alpha_scale=0.72, semantic_weight=1.0,
            box_frame="ego", box_size_order="wlh", draw_boxes=False,
        )
        frame = render_nuscenes_camera_ellipsoid_frame(
            [box], self.intrinsic, cfg, source_width=1920, source_height=1080,
        )
        ys, xs = np.where(np.min(frame, axis=2) < 240)
        self.assertGreater(len(xs), 100)
        self.assertAlmostEqual(float(xs.mean()) + 0.5, self.intrinsic[0, 2], delta=1.0)
        self.assertAlmostEqual(float(ys.mean()) + 0.5, self.intrinsic[1, 2], delta=1.0)


if __name__ == "__main__":
    unittest.main()
