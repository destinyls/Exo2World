import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_virtual_stationary import audit, classify, counts, pose_metrics
from test_prepare_virtual_conditions import create_source, source_tables


def frames(positions, yaws=None):
    yaws = yaws or [0] * len(positions)
    return [{"translation": [x, 0, 0], "rotation": Rotation.from_euler("z", yaw, degrees=True).as_quat()[[3, 0, 1, 2]].tolist(),
             "timestamp": i * 100000, "sample_token": str(i), "ego_pose_token": str(i)}
            for i, (x, yaw) in enumerate(zip(positions, yaws))]


class StationaryAuditTest(unittest.TestCase):
    def test_constant_pose(self):
        self.assertEqual(classify(0, 0), "constant_pose")

    def test_even_tiny_changes_require_correction(self):
        self.assertEqual(classify(.005, .05), "correction_candidate")
        self.assertEqual(classify(1e-12, 0), "correction_candidate")
        self.assertEqual(classify(0, 1e-12), "correction_candidate")

    def test_any_translation_or_angle_requires_correction(self):
        self.assertEqual(classify(.01, 0), "correction_candidate")
        self.assertEqual(classify(0, .1), "correction_candidate")

    def test_outside_bounds_is_not_called_stationary(self):
        self.assertEqual(classify(.251, 0), "outside_bounds")
        self.assertEqual(classify(0, 5.01), "outside_bounds")

    def test_invalid_excursion_rejected(self):
        with self.assertRaises(ValueError):
            classify(float("nan"), 0)

    def test_closed_moving_trajectory_is_not_stationary_by_endpoint_alone(self):
        metrics = pose_metrics(frames([0, 1, 2, 1, 0]))
        self.assertEqual(metrics["net_translation_m"], 0)
        self.assertEqual(classify(metrics["max_translation_from_anchor_m"], metrics["max_rotation_from_anchor_deg"]), "outside_bounds")

    def test_quaternion_sign_changes_are_not_jitter(self):
        values = frames([0] * 5)
        values[2]["rotation"] = (-np.asarray(values[2]["rotation"])).tolist()
        metrics = pose_metrics(values)
        self.assertTrue(metrics["exact_pose_constant"])
        self.assertEqual(classify(metrics["max_translation_from_anchor_m"], metrics["max_rotation_from_anchor_deg"],
                                 exact_pose_constant=metrics["exact_pose_constant"]), "constant_pose")

    def test_nontrivial_constant_rotation_ignores_matrix_roundoff(self):
        metrics = pose_metrics(frames([0] * 5, [17.13] * 5))
        self.assertTrue(metrics["exact_pose_constant"])
        self.assertEqual(classify(0, 1e-14, exact_pose_constant=True), "constant_pose")

    def test_tiny_input_pose_changes_are_not_lost_to_metric_roundoff(self):
        for values in (frames([0, 1e-12, 0]), frames([0] * 3, [0, 1e-12, 0])):
            metrics = pose_metrics(values)
            self.assertFalse(metrics["exact_pose_constant"])
            self.assertEqual(classify(0, 0, exact_pose_constant=False), "correction_candidate")

    def test_all_split_rows_and_invalid_rows_stay_in_denominator(self):
        rows = [{"classification": name} for name in ("constant_pose", "correction_candidate", "outside_bounds", "invalid")]
        actual = counts(rows)
        self.assertEqual(actual["total"], 4)
        self.assertEqual(actual["stationary_candidates"], 2)

    def test_complete_archived_and_unpacked_audit_preserves_source(self):
        tables = source_tables()
        for pose in tables["ego_pose"]:
            if pose["token"].startswith("scene-a"):
                pose["translation"] = [0, 0, 0]
            elif pose["token"].startswith("scene-b"):
                pose["translation"] = [.0001 * (pose["timestamp"] // 100000 % 2), 0, 0]
        for archived in (True, False):
            with self.subTest(archived=archived), tempfile.TemporaryDirectory() as temporary:
                root, output = Path(temporary) / "data", Path(temporary) / "report"
                create_source(root, tables, archived=archived)
                before = {str(path.relative_to(root)): path.read_bytes()
                          for path in root.rglob("*") if path.is_file()}
                report = audit(root, output)
                self.assertEqual(report["counts"]["total"], 3)
                self.assertEqual(report["counts"]["stationary_candidates"], 2)
                self.assertEqual(report["split_counts"]["train"]["constant_pose"], 1)
                self.assertEqual(report["split_counts"]["val"]["correction_candidate"], 1)
                self.assertEqual(report["split_counts"]["test"]["outside_bounds"], 1)
                self.assertEqual(json.loads((output / "report.json").read_text())["counts"], report["counts"])
                with (output / "sequences.csv").open() as stream:
                    self.assertEqual(len(list(csv.DictReader(stream))), 3)
                after = {str(path.relative_to(root)): path.read_bytes()
                         for path in root.rglob("*") if path.is_file()}
                self.assertEqual(before, after)
                with self.assertRaises(FileExistsError):
                    audit(root, output)

    def test_empty_occ_is_invalid_not_silently_omitted(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "data"
            create_source(root, archived=False)
            next((root / "gts/scene-a").rglob("labels.npz")).write_bytes(b"")
            report = audit(root, Path(temporary) / "report")
            self.assertEqual(report["counts"]["total"], 3)
            self.assertEqual(report["counts"]["invalid"], 1)


if __name__ == "__main__":
    unittest.main()
