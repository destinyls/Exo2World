from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from visualize_virtual_rgb_boxes import (
    box_color,
    export,
    project_camera,
    scene_identity,
    scene_samples,
    select_scenes,
    write_page,
)


class ProjectionPreviewTest(unittest.TestCase):
    def test_balanced_selection_has_six_different_source_scenes(self):
        scenes, splits = [], {}
        for split in ("train", "val", "test"):
            rows = [{"name": f"{split}-{i // 2}_virtual_{i % 2:03}", "token": f"{split}-{i}"} for i in range(8)]
            scenes.extend(rows)
            splits[split] = [s["name"] for s in rows]
        selected = select_scenes(scenes, splits)
        self.assertEqual(len({scene_identity(s) for s in selected}), 6)
        self.assertEqual([s["split"] for s in selected], ["train"] * 2 + ["val"] * 2 + ["test"] * 2)

    def test_rejects_insufficient_distinct_sources(self):
        scenes = [{"name": f"same_virtual_{i:03}", "token": str(i)} for i in range(6)]
        with self.assertRaisesRegex(ValueError, "distinct"):
            select_scenes(scenes, {s: [r["name"] for r in scenes] for s in ("train", "val", "test")})

    def test_exact_timeline_and_scene_boundary(self):
        rows = {str(i): {"token": str(i), "scene_token": "a", "timestamp": 100000 * i,
                        "prev": str(i - 1) if i else "", "next": str(i + 1) if i < 80 else ""} for i in range(81)}

        class Nusc:
            def get(self, table, token):
                return rows[token]

        scene = {"token": "a", "first_sample_token": "0", "last_sample_token": "80"}
        self.assertEqual(len(scene_samples(Nusc(), scene)), 81)
        rows["40"]["timestamp"] += 1
        with self.assertRaisesRegex(ValueError, "10 Hz"):
            scene_samples(Nusc(), scene)
        rows["40"]["timestamp"] -= 1
        rows["40"]["scene_token"] = "b"
        with self.assertRaisesRegex(ValueError, "crosses"):
            scene_samples(Nusc(), scene)

    def test_color_categories_and_file_page_safe_embedding(self):
        self.assertNotEqual(box_color("vehicle.car"), box_color("human.pedestrian.adult"))
        self.assertEqual(box_color("vehicle.bicycle"), box_color("vehicle.motorcycle"))
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            write_page(output, [{"name": "</script><script>alert(1)</script>"}])
            text = (output / "index.html").read_text()
            self.assertNotIn("</script><script>alert", text)
            self.assertIn("\\u003c/script>", text)
            self.assertNotIn("__DATA__", text)

    def test_native_intrinsic_and_camera_transform_not_applied_twice(self):
        intrinsic = np.array([[600., 0, 640], [0, 600, 352], [0, 0, 1]])
        views = []

        class Box:
            token, name, center = "annotation", "vehicle.car", np.array([1., 0, 10])

            def corners(self):
                return np.tile(self.center[:, None], (1, 8))

            def render_cv2(self, image, **kwargs):
                views.append(kwargs["view"].copy())

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rgb.jpg"
            cv2.imwrite(str(path), np.zeros((704, 1280, 3), dtype=np.uint8))
            records = {
                "sample_data": {"token": "camera", "timestamp": 1, "width": 1280, "height": 704,
                    "filename": "samples/rgb.jpg", "calibrated_sensor_token": "calib", "ego_pose_token": "pose"},
                "calibrated_sensor": {"rotation": [1, 0, 0, 0], "translation": [2, 0, 0]},
                "ego_pose": {"rotation": [1, 0, 0, 0], "translation": [1, 0, 0]},
                "sample_annotation": {"translation": [4, 0, 10], "instance_token": "abcd1234"},
            }
            nusc = SimpleNamespace(get=lambda table, token: records[table],
                get_sample_data=lambda token: (str(path), [Box()], intrinsic))
            def quaternion(value):
                return SimpleNamespace(rotation_matrix=np.eye(3))
            with patch.dict(sys.modules, {"pyquaternion": SimpleNamespace(Quaternion=quaternion)}):
                rgb, projected, evidence = project_camera(nusc, {"timestamp": 1, "data": {"CAM_FRONT": "camera"}}, "CAM_FRONT")
            np.testing.assert_array_equal(views[0], intrinsic)
            self.assertEqual(rgb.shape, projected.shape)
            self.assertEqual(evidence["max_center_error_m"], 0)
            self.assertEqual(evidence["visible_annotation_tokens"], ["annotation"])

    def test_source_dataset_cannot_be_output(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaisesRegex(ValueError, "outside"):
                export(root, root / "preview")
            self.assertFalse((root / "preview").exists())


if __name__ == "__main__":
    unittest.main()
