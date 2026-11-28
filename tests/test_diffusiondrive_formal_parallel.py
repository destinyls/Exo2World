import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_diffusiondrive_formal_parallel as parallel


class ThirdNodeTests(unittest.TestCase):
    def setUp(self):
        assignment = patch.dict(parallel.NODES, {"gt_short": "192.0.2.10", "gt_long": "192.0.2.12"}, clear=True)
        assignment.start()
        self.addCleanup(assignment.stop)

    def test_long_logs_never_consume_or_replace_original_guard(self):
        self.assertEqual(parallel.command_name("gt_long", "gt_only_40k_seed0_train"),
                         "parallel_gt_only_40k_seed0_train")
        self.assertEqual(parallel.command_name("gt_short", "gt_only_10k_seed1_train"),
                         "gt_only_10k_seed1_train")

    def test_handoff_waits_for_active_original_and_rejects_real_failures(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "parallel/status_gt.json"
            parallel.formal.benchmark.write_json(path, {"status": "running"})
            self.assertIsNone(parallel.handoff(root, {}))
            parallel.formal.benchmark.write_json(path, {"status": "failed", "error": "OOM"})
            with self.assertRaisesRegex(RuntimeError, "Unexpected original GT exit"):
                parallel.handoff(root, {})

    def test_guard_alone_cannot_fake_successful_handoff(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            parallel.formal.benchmark.write_json(root / "parallel/status_gt.json", dict(
                status="failed", error=f"Unresolved previous attempt: {root / parallel.GUARD}"))
            with self.assertRaises(FileNotFoundError):
                parallel.handoff(root, {})

    def test_long_role_executes_only_three_long_runs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "parallel").mkdir()
            protocol = {"runs": [dict(arm=arm, seed=seed) for seed in range(3)
                                 for arm in ("gt_only_10k", "gt_only_40k", "gt_virtual_40k")]}
            with patch.object(parallel, "verify", return_value=protocol), \
                    patch.object(parallel.formal, "execute_run") as execute, \
                    patch.object(parallel, "collect"):
                parallel.run(root, "gt_long")
            self.assertEqual([call.args[2] for call in execute.call_args_list],
                             [dict(arm="gt_only_40k", seed=seed) for seed in range(3)])

    def test_short_role_adopts_seed0_without_retraining(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "parallel").mkdir()
            protocol = {"runs": [dict(arm="gt_only_10k", seed=seed) for seed in range(3)]}
            with patch.object(parallel, "verify", return_value=protocol), \
                    patch.object(parallel, "handoff", return_value={"status": "handed_off"}), \
                    patch.object(parallel.formal, "execute_run") as execute, \
                    patch.object(parallel, "collect"):
                parallel.run(root, "gt_short")
            self.assertEqual([call.args[2]["seed"] for call in execute.call_args_list], [1, 2])

    def test_comparison_requires_both_gt_roles_and_mixed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "parallel").mkdir()
            write = parallel.formal.benchmark.write_json
            for role in ("gt_short", "mixed"):
                write(root / "parallel" / f"status_{role}.json", {"status": "complete"})
            with patch.object(parallel.formal, "summarize") as summarize:
                parallel.collect(root, {})
                summarize.assert_not_called()
                self.assertFalse((root / "parallel/status_gt.json").exists())
                write(root / "parallel/status_gt_long.json", {"status": "complete"})
                parallel.collect(root, {})
                summarize.assert_called_once()
            self.assertEqual(json.loads((root / "parallel/status_gt.json").read_text())["status"], "complete")


if __name__ == "__main__":
    unittest.main()
