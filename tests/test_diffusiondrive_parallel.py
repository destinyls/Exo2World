import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_diffusiondrive_benchmark_arm as runner


class ParallelBenchmarkTests(unittest.TestCase):
    def write(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def test_running_legacy_cannot_be_adopted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write(root / "status.json", {"status": "running"})
            self.assertIsNone(runner.legacy_handoff(root, {}))

    def test_actual_legacy_training_failure_is_not_a_handoff(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write(root / "status.json", {"status": "failed", "error": "training exited 1"})
            with self.assertRaisesRegex(RuntimeError, "planned handoff"):
                runner.legacy_handoff(root, {})

    def test_handoff_requires_successful_training_and_valid_test_receipts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write(root / "status.json", {
                "status": "failed",
                "error": f"Unresolved previous attempt: {root / 'logs/gt_virtual_seed0_train.log'}"})
            protocol = {"selection": "validation only", "counts": {"gt_test": 17}}
            self.write(root / "logs/gt_only_seed0_train.exit.json", {"returncode": 0})
            self.write(root / "logs/gt_only_seed0_test.exit.json", {"returncode": 1})
            with self.assertRaisesRegex(RuntimeError, "failed legacy phase"):
                runner.legacy_handoff(root, protocol)
            self.write(root / "logs/gt_only_seed0_test.exit.json", {"returncode": 0})
            evaluation = root / "evaluation/gt_only_seed0"
            self.write(evaluation / "selection.json", {
                "test_used_for_selection": False, "rule": "validation only"})
            self.write(evaluation / "test/planning_metrics.json", {
                "status": "complete", "predictions": 17, "dataset_samples": 17,
                "eligible_samples": 11, "metrics": {"L2": {"average": 0.5}}})
            self.assertEqual(runner.legacy_handoff(root, protocol)["adopted_run"], "gt_only_seed0")

    def test_comparison_waits_for_both_arms(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write(root / "parallel/status_gt_only.json", {"status": "complete"})
            with patch.object(runner.benchmark, "summarize") as summarize:
                self.assertFalse(runner.finish_if_ready(root, {}))
                summarize.assert_not_called()

    def test_parallel_run_retains_eight_ranks_and_validation_only_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            work = root / "runs/gt_virtual_seed0"
            for step in (500, 1000):
                checkpoint = work / f"full_iter_{step:06d}/model.pth"
                checkpoint.parent.mkdir(parents=True)
                checkpoint.write_bytes(b"checkpoint")
            calls = []

            def execute(path, name, argv, env=None):
                calls.append((name, argv))

            def metrics(path, count):
                score = 0.4 if "val_000500" in str(path) else 0.8
                return {"metrics": {"L2": {"average": score}}}

            item = {"name": "gt_virtual_seed0", "config": "mixed.py", "seed": 0,
                    "work_dir": str(work), "evaluation_configs": {"val": "val.py", "test": "test.py"}}
            protocol = {"iterations": 1000, "selection": "validation only",
                        "counts": {"gt_val": 17, "gt_test": 34}}
            with patch.object(runner.benchmark, "command", side_effect=execute), \
                    patch.object(runner.benchmark, "metrics_check", side_effect=metrics):
                runner.execute_run(root, protocol, item)
            self.assertIn("--nproc_per_node=8", calls[0][1])
            self.assertTrue(all(name.startswith("parallel_gt_virtual_seed0_") for name, _ in calls))
            self.assertEqual(sum(name.endswith("_test") for name, _ in calls), 1)
            selection = json.loads((root / "evaluation/gt_virtual_seed0/selection.json").read_text())
            self.assertEqual(selection["iteration"], 500)
            self.assertFalse(selection["test_used_for_selection"])


if __name__ == "__main__":
    unittest.main()
