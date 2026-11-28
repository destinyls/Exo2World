import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from diffusiondrive_benchmark_data import (
    canonical_info,
    geometry_checks,
    source_recording,
    split_contract,
)
from prepare_virtual_rgb_diffusiondrive import future_agent


class BenchmarkDataTests(unittest.TestCase):
    def fixture(self):
        return dict(gt_boxes=np.array([[5., 2., 1., 4., 2., 1., 0.]]),
                    gt_velocity=np.array([[3., 0.]]), gt_agent_fut_trajs=np.array([[1., 2., 3., 4.]]),
                    gt_ego_fut_trajs=np.array([[1., 0.]] * 6), gt_ego_fut_masks=np.ones(6),
                    cams={"CAM_FRONT": dict(sensor2lidar_rotation=np.eye(3),
                           sensor2lidar_translation=np.array([1., 2., 3.]), cam_intrinsic=np.eye(3))},
                    lidar2ego_rotation=[0.9238795325, 0., 0., 0.3826834324],
                    timestamp=500000, instance_inds=np.array([0, 1]))

    def test_forward_motion_is_straight_not_right_turn(self):
        original = self.fixture()
        row = canonical_info(original, "gt")
        np.testing.assert_allclose(row["gt_ego_fut_trajs"], [[0., 1.]] * 6)
        np.testing.assert_equal(row["gt_ego_fut_cmd"], [0, 0, 1])
        np.testing.assert_allclose(row["gt_boxes"][0, :3], [-2, 5, 1])
        np.testing.assert_allclose(row["gt_velocity"], [[0, 3]])
        np.testing.assert_allclose(row["gt_agent_fut_trajs"], [[-2, 1, -4, 3]])
        np.testing.assert_allclose(original["gt_ego_fut_trajs"], [[1., 0.]] * 6)
        self.assertLess(geometry_checks(original, row)["max_camera_ego_coordinate_error_m"], 1e-8)

    def test_virtual_clock_and_instances_do_not_collide(self):
        row = canonical_info(self.fixture(), "virtual")
        self.assertEqual(row["timestamp"], 10**12 + 500000)
        np.testing.assert_equal(row["instance_inds"], [10**8, 10**8+1])

    def test_lineage_groups_vehicles_segments_and_variants(self):
        names = ["2023-03-17-15-53-02_1_0_vehicle_1_seg000",
                 "2023-03-17-15-53-02_1_0_vehicle_2_seg001",
                 "2023-03-17-15-53-02_1_0_22_virtual_000"]
        self.assertEqual(len(set(map(source_recording, names))), 1)
        with self.assertRaises(ValueError):
            source_recording("unknown_source")

    def test_shared_instance_across_segments_cannot_overwrite_future(self):
        tracks = {(scene, "car"): {5: {"_scene_token": scene, "translation": [x, 0, 0]}}
                  for scene, x in (("a", 2), ("b", 99))}
        steps, mask = future_agent({"instance_token": "car", "translation": [0, 0, 0]},
                                   "a", 0, tracks, np.eye(3), np.zeros(3))
        np.testing.assert_equal(steps[0], [2, 0])
        self.assertEqual(mask.sum(), 1)

    def test_recording_timestamp_leak_is_purged_without_touching_eval(self):
        gt = {"train": ["2023-03-17-15-53-02_1_0_vehicle_1_seg000",
                        "2023-03-17-16-03-02_1_0_vehicle_1_seg000"],
              "val": ["2023-03-17-16-03-02_11_1_vehicle_2_seg000"],
              "test": ["2023-03-17-17-03-02_2_0_vehicle_1_seg000"]}
        virtual = {"train": ["2023-03-17-15-53-02_1_0_11_virtual_001",
                             "2023-03-17-16-03-02_1_0_11_virtual_001"], "val": [], "test": []}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for domain, splits in (("gt", gt), ("virtual", virtual)):
                table = root / domain / "v1.0-trainval"
                table.mkdir(parents=True)
                scenes = [{"token": name, "name": name, "split_name": split}
                          for split, names in splits.items() for name in names]
                (table / "scene.json").write_text(json.dumps(scenes))
                (table / "split.json").write_text(json.dumps(splits))
            receipt = split_contract(root / "gt", root / "virtual")
        self.assertEqual(receipt["gt_train_scene_tokens"], gt["train"][:1])
        self.assertEqual(receipt["virtual_train_scene_tokens"], virtual["train"][:1])
        self.assertEqual(receipt["purged_training_recordings"], ["2023-03-17-16-03-02"])
        self.assertEqual(receipt["gt_scene_counts"]["val"], 1)


if __name__ == "__main__":
    unittest.main()
