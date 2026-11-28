import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproductions/bevformer"))
from data import camera_projection, delta_metas, history_indices, scene_shards
from launch import CAMPAIGN_ARMS, PROTOCOL_FILE, validate_fresh_campaign
from launch_parallel import validate_delegation
from switch_thread_cap import complete_checkpoint, validate_profile


class TestBEVFormerContract(unittest.TestCase):
    def test_performance_handoff_requires_all_rank_rng_and_complete_state(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "manifest.json").write_text(json.dumps(dict(
                status="complete", step=2000, world_size=8, full_state=True)))
            (root / "full_state.pth").write_bytes(b"state")
            for rank in range(8):
                (root / f"rank_{rank}_rng.pth").write_bytes(b"rng")
            self.assertEqual(len(complete_checkpoint(root, 2000)), 10)
            with self.assertRaisesRegex(RuntimeError, "mismatch"):
                complete_checkpoint(root, 4000)
            (root / "rank_7_rng.pth").write_bytes(b"")
            with self.assertRaisesRegex(RuntimeError, "Empty"):
                complete_checkpoint(root, 2000)
            (root / "rank_7_rng.pth").unlink()
            with self.assertRaises(FileNotFoundError):
                complete_checkpoint(root, 2000)

    def test_performance_handoff_requires_equivalence_and_speedup_both_domains(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.json"
            records = [dict(domain=d, threads=t, median_seconds=s, exact_input_rng_match=True)
                       for d in ("gt", "virtual") for t, s in ((128, 1), (1, .7))]
            result = dict(status="complete", device="cpu", records=records)
            path.write_text(json.dumps(result))
            validate_profile(path)
            records[-1]["exact_input_rng_match"] = False
            path.write_text(json.dumps(result))
            with self.assertRaisesRegex(RuntimeError, "verified improvement"):
                validate_profile(path)
            records[-1]["exact_input_rng_match"] = True
            records[-1]["median_seconds"] = 1.1
            path.write_text(json.dumps(result))
            with self.assertRaisesRegex(RuntimeError, "verified improvement"):
                validate_profile(path)

    def test_parallel_delegation_blocks_old_queue_and_uses_separate_log(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "logs").mkdir()
            assignment = dict(seed=0, delegated_arm="gt_only_40k", assignment_id="test")
            guard = root / "logs/gt_only_40k_seed0.log"
            guard.write_text(json.dumps(dict(kind="delegation_guard", arm="gt_only_40k",
                                             assignment_id="test")))
            logfile = validate_delegation(root, assignment)
            self.assertEqual(logfile.name, "parallel_gt_only_40k_seed0.log")
            with self.assertRaises(FileExistsError), guard.open("x"):
                self.fail("Legacy queue must not launch another GT run")
            assignment["assignment_id"] = "wrong"
            with self.assertRaisesRegex(RuntimeError, "mismatched"):
                validate_delegation(root, assignment)

    def test_parallel_delegation_rejects_existing_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "logs").mkdir()
            (root / "runs/gt_only_40k_seed0").mkdir(parents=True)
            (root / "logs/gt_only_40k_seed0.log").write_text(json.dumps(dict(
                kind="delegation_guard", arm="gt_only_40k", assignment_id="test")))
            with self.assertRaisesRegex(RuntimeError, "duplicate"):
                validate_delegation(root, dict(seed=0, delegated_arm="gt_only_40k",
                                               assignment_id="test"))

    def test_campaign_keeps_only_requested_40k_arms(self):
        self.assertEqual(CAMPAIGN_ARMS, ("gt_virtual_40k", "gt_only_40k"))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "runs/gt_only_10k_seed0").mkdir(parents=True)
            old_protocol = root / "campaign_protocol.json"
            old_protocol.write_text('{"arms":["gt_only_10k"]}')
            validate_fresh_campaign(root)
            self.assertEqual(old_protocol.read_text(), '{"arms":["gt_only_10k"]}')

    def test_campaign_checks_both_arms_before_launching(self):
        for relative in (PROTOCOL_FILE, "runs/gt_virtual_40k_seed0",
                         "runs/gt_only_40k_seed0", "logs/gt_only_40k_seed0.log",
                         "logs/gt_virtual_40k_seed0.exit.json"):
            with self.subTest(relative=relative), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
                with self.assertRaisesRegex(RuntimeError, "duplicate campaign"):
                    validate_fresh_campaign(root)

    def test_temporal_history_never_crosses_phase_or_scene(self):
        infos = [dict(scene_token=scene, timestamp=t)
                 for scene, t in [("a:p0", 0), ("b:p0", 0), ("a:p1", 1),
                                  ("a:p0", 5), ("a:p1", 6), ("a:p0", 10)]]
        history = history_indices(infos)
        self.assertEqual(history[5], [0, 3, 5])
        self.assertEqual(history[4], [2, 2, 4])
        self.assertEqual(history[1], [1, 1, 1])

    def test_pose_delta_does_not_mutate_source_and_wraps_yaw(self):
        a, b = np.zeros(18), np.zeros(18)
        a[:3], b[:3] = [1, 2, 3], [2, 4, 3]
        a[-1], b[-1] = 179, -179
        metas = [dict(scene_token="a", can_bus=a), dict(scene_token="a", can_bus=b)]
        result = delta_metas(metas)
        np.testing.assert_allclose(result[1]["can_bus"][:3], [1, 2, 0])
        self.assertEqual(result[1]["can_bus"][-1], 2)
        self.assertEqual(b[-1], -179)
        self.assertFalse(result[0]["prev_bev_exists"])
        self.assertTrue(result[1]["prev_bev_exists"])

    def test_calibration_uniform_resize_and_padding(self):
        camera = dict(sensor2lidar_rotation=np.eye(3), sensor2lidar_translation=[1, 0, 0],
                      cam_intrinsic=[[800, 0, 640], [0, 800, 352], [0, 0, 1]])
        projected = camera_projection(camera) @ [2, 0, 10, 1]
        uv = projected[:2] / projected[2]
        np.testing.assert_allclose(uv, [720, 352])
        resized = np.diag([.625, .625, 1, 1]) @ camera_projection(camera) @ [2, 0, 10, 1]
        np.testing.assert_allclose(resized[:2] / resized[2], uv * .625)

    def test_scene_atomic_shards_cover_every_sample_once(self):
        infos = [dict(scene_token=f"scene{s}:p0", timestamp=t)
                 for s in range(20) for t in reversed(range(s % 5 + 1))]
        shards = scene_shards(infos, 8)
        self.assertEqual(sorted(i for shard in shards for i in shard), list(range(len(infos))))
        owners = {}
        for rank, shard in enumerate(shards):
            for i in shard:
                scene = infos[i]["scene_token"]
                self.assertEqual(owners.setdefault(scene, rank), rank)
            times = [infos[i]["timestamp"] for i in shard if infos[i]["scene_token"] == "scene3:p0"]
            self.assertEqual(times, sorted(times))


if __name__ == "__main__":
    unittest.main()
