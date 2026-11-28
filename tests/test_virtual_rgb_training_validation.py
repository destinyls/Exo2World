from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_virtual_rgb_diffusiondrive import (
    build_infos,
    frame_lookup,
    future_agent,
    future_ego,
)
from validate_virtual_rgb_training import (
    phase_chains,
    project_points,
    rigid_transform,
    run,
    temporal_contract,
)


class VirtualRgbTrainingValidationTest(unittest.TestCase):
    def test_phase_five_preserves_all_anchors_and_half_second_future(self):
        samples = [{"token": str(i), "timestamp": i * 100000} for i in range(81)]
        chains = phase_chains(samples)
        self.assertEqual([len(c) for c in chains], [17, 16, 16, 16, 16])
        self.assertEqual({s["token"] for c in chains for s in c}, {str(i) for i in range(81)})
        self.assertTrue(all(b["timestamp"] - a["timestamp"] == 500000 for c in chains for a, b in zip(c, c[1:])))

    def test_rejects_temporal_gap(self):
        with self.assertRaisesRegex(ValueError, "exact 10 Hz"):
            phase_chains([{"timestamp": 0}, {"timestamp": 200000}])

    def test_masked_future_does_not_cross_scenes(self):
        samples, scenes = [], []
        for scene in ("a", "b"):
            scenes.append({"token": scene, "name": scene, "first_sample_token": f"{scene}-0"})
            samples.extend({"token": f"{scene}-{i}", "timestamp": i * 100000,
                            "next": f"{scene}-{i + 1}" if i < 80 else ""} for i in range(81))
        with tempfile.TemporaryDirectory() as directory:
            result = temporal_contract({"scene": scenes, "sample": samples,
                                        "split": {"train": ["a"], "val": ["b"], "test": []}}, Path(directory))
            rows = json.loads((Path(directory) / "diffusiondrive_phase_index.json").read_text())["rows"]
        self.assertEqual(result["anchors"], 162)
        self.assertEqual(result["full_3s_future_anchors"], 102)
        for row in rows:
            self.assertTrue(all(t.startswith(row["scene_token"] + "-") for t in row["future_sample_tokens"]))
            self.assertEqual(sum(row["future_valid_mask"]), len(row["future_sample_tokens"]))
        last = next(row for row in rows if row["sample_token"] == "a-80")
        self.assertEqual(last["future_valid_mask"], [0] * 6)

    def test_unit_quaternion_required(self):
        with self.assertRaisesRegex(ValueError, "Non-unit quaternion"):
            rigid_transform({"rotation": [2, 0, 0, 0], "translation": [0, 0, 0]})

    def test_projection_uses_native_intrinsic_without_second_resize(self):
        transform = rigid_transform({"rotation": [1, 0, 0, 0], "translation": [1, 0, 0]})
        points = np.array([[0, 0, 100], [0, 0, 0], [10, -10, 10]])
        k = np.array([[600, 0, 640], [0, 600, 352], [0, 0, 1]])
        uv, valid = project_points(points, transform, k, 1280, 704)
        np.testing.assert_allclose(uv[:, 0], [700, 352])
        self.assertEqual(valid.tolist(), [True, False, False])

    def test_rejects_output_inside_source(self):
        with tempfile.TemporaryDirectory() as directory:
            from argparse import Namespace
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "separate"):
                run(Namespace(dataset_root=root, output_dir=root / "audit", version="v1.0-trainval"))
            self.assertFalse((root / "audit").exists())

    def test_converter_accepts_nonzero_absolute_timestamp_origin(self):
        frames = [{"token": str(i), "scene_token": "scene", "timestamp": 900000 + i * 100000}
                  for i in range(81)]
        grouped, locations = frame_lookup(frames)
        self.assertEqual(len(grouped["scene"]), 81)
        self.assertEqual(locations["80"], ("scene", 80))

    def test_real_converter_ego_future_is_half_second_not_one_frame(self):
        frames = [{"data": {"LIDAR_TOP": str(i)}} for i in range(81)]
        data = {str(i): {"ego_pose_token": str(i), "calibrated_sensor_token": "lidar"}
                for i in range(81)}
        calib = {"lidar": {"rotation": [1, 0, 0, 0], "translation": [0, 0, 0]}}
        poses = {str(i): {"rotation": [1, 0, 0, 0], "translation": [0, float(i), 0]}
                 for i in range(81)}
        steps, mask, command = future_ego(frames, 0, data, calib, poses, np.eye(3), np.zeros(3))
        np.testing.assert_equal(steps, [[0, 5]] * 6)
        np.testing.assert_equal(mask, [1] * 6)
        np.testing.assert_equal(command, [0, 0, 1])
        steps, mask, _ = future_ego(frames, 78, data, calib, poses, np.eye(3), np.array([0, 78, 0]))
        np.testing.assert_equal(mask, [0] * 6)
        np.testing.assert_equal(steps, np.zeros((6, 2)))

    def test_missing_agent_future_is_masked(self):
        annotation = {"instance_token": "instance", "translation": [0, 0, 0]}
        tracks = {"instance": {5: {"_scene_token": "scene", "translation": [0, 2, 0]},
                                10: {"_scene_token": "another", "translation": [0, 4, 0]}}}
        steps, mask = future_agent(annotation, "scene", 0, tracks, np.eye(3), np.zeros(3))
        np.testing.assert_equal(mask, [1] + [0] * 11)
        np.testing.assert_equal(steps[0], [0, 2])

    def test_converter_does_not_overwrite_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "outside"):
                build_infos(root, root / "infos")


if __name__ == "__main__":
    unittest.main()
