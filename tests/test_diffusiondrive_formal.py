import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_diffusiondrive_formal_benchmark as runner
from diffusiondrive_formal_protocol import (
    ARMS,
    NODES,
    PROFILE,
    validate_protocol,
    validation_steps,
)


def protocol():
    return dict(profile=PROFILE, seeds=[0, 1, 2], world_size=8, global_batch=48,
                evaluation_world_size=8, node_by_role=NODES,
                runs=[dict(name=f"{a['arm']}_seed{s}", seed=s, **a) for s in (0, 1, 2) for a in ARMS])


class FormalBudgetTests(unittest.TestCase):
    def setUp(self):
        assignment = patch.dict(NODES, {"gt": "192.0.2.10", "mixed": "192.0.2.11"}, clear=True)
        assignment.start()
        self.addCleanup(assignment.stop)

    def test_missing_assignment_fails_closed(self):
        with patch.dict(NODES, {"gt": None, "mixed": None}, clear=True):
            with self.assertRaisesRegex(ValueError, "Set distinct"):
                validate_protocol(protocol())

    def test_changed_execution_assignment_rejected(self):
        value = copy.deepcopy(protocol())
        value["node_by_role"]["gt"] = "192.0.2.99"
        with self.assertRaisesRegex(ValueError, "assignment changed"):
            validate_protocol(value)

    def test_nine_independent_runs_and_equal_candidate_count(self):
        value = protocol()
        validate_protocol(value)
        self.assertEqual(sum(row["iterations"] for row in value["runs"]), 270000)
        for item in value["runs"]:
            self.assertEqual(len(validation_steps(item)), 20)
            self.assertEqual(validation_steps(item)[-1], item["iterations"])
        self.assertEqual(sum(row["iterations"] // 500 for row in value["runs"]), 540)

    def test_legacy_or_changed_budgets_rejected(self):
        for change in ("profile", "budget", "duplicate", "eval_world"):
            value = copy.deepcopy(protocol())
            if change == "profile":
                value["profile"] = "pilot_6000"
            elif change == "budget":
                value["runs"][0]["iterations"] = 6000
            elif change == "duplicate":
                value["runs"][1] = value["runs"][0]
            else:
                value["evaluation_world_size"] = 1
            with self.assertRaises(ValueError):
                validate_protocol(value)

    def test_unequal_gt_exposure_is_not_hidden(self):
        short, mixed, long = ARMS
        self.assertEqual(mixed["iterations"] * mixed["gt_per_step"],
                         2 * short["iterations"] * short["gt_per_step"])
        self.assertEqual(mixed["iterations"], long["iterations"])

    def test_missing_rank_checkpoint_is_not_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("model.pth", "manifest.json", *(f"rank_{i}.pth" for i in range(8))):
                (root / name).write_bytes(b"data")
            runner.check_checkpoint(root)
            (root / "rank_7.pth").write_bytes(b"")
            with self.assertRaises(RuntimeError):
                runner.check_checkpoint(root)

    def test_role_assignment_blocks_wrong_node(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner.benchmark.write_json(root / "protocol.json", protocol())
            with patch.dict("os.environ", {"DD_BENCHMARK_NODE": NODES["mixed"]}):
                with self.assertRaisesRegex(ValueError, "Node differs"):
                    runner.verify(root, "gt")

    def test_evaluation_audit_requires_all_eight_ranks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            collection = dict(status="complete", world_size=8, ordered_indices=list(range(8)),
                              sample_tokens=[str(i) for i in range(8)], rank_counts=[1] * 8)
            runner.benchmark.write_json(root / "rank_audit/collection.json", collection)
            for rank in range(8):
                row = dict(status="complete", world_size=8, rank=rank, indices=[rank],
                           sample_tokens=[str(rank)], predictions=1)
                runner.benchmark.write_json(root / "rank_audit" / f"rank_{rank}.json", row)
            runner.check_eval_audit(root, 8)
            row["indices"] = [0]
            runner.benchmark.write_json(root / "rank_audit/rank_7.json", row)
            with self.assertRaisesRegex(RuntimeError, "coverage differs"):
                runner.check_eval_audit(root, 8)

    def test_formal_training_and_twenty_eval8_candidates_then_one_test(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            item = dict(ARMS[1], name="gt_virtual_40k_seed0", seed=0,
                        config="mixed.py", work_dir=str(root / "runs/mixed"),
                        evaluation_configs={"val": "val.py", "test": "test.py"})
            calls = []

            def command(path, name, argv, env=None):
                calls.append((name, argv, env))

            def metrics(path, count):
                return {"metrics": {"L2": {"average": 0.5}}}

            with patch.object(runner.benchmark, "command", side_effect=command), \
                    patch.object(runner.benchmark, "metrics_check", side_effect=metrics), \
                    patch.object(runner, "check_checkpoint") as checkpoints, \
                    patch.object(runner, "check_eval_audit") as audit:
                runner.execute_run(root, dict(selection="validation only", counts={"gt_val": 340, "gt_test": 578}), item)
            self.assertEqual(len(calls), 22)
            self.assertTrue(all("--nproc_per_node=8" in args for _, args, _ in calls))
            self.assertIn("tools/train.py", calls[0][1])
            self.assertNotIn("--resume-from", calls[0][1])
            self.assertEqual(checkpoints.call_args_list[0].args[0].name, "full_iter_040000")
            self.assertEqual(audit.call_count, 21)
            self.assertEqual(sum(name.endswith("_test") for name, _, _ in calls), 1)
            selection = json.loads((root / "evaluation" / item["name"] / "selection.json").read_text())
            self.assertEqual(selection["iteration"], 2000)
            self.assertFalse(selection["test_used_for_selection"])

    def test_summary_waits_for_all_nine_results_and_keeps_three_comparisons(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            value = dict(protocol(), scope="four-camera offline", counts={"gt_test": 17})
            runner.benchmark.write_json(root / "protocol.json", value)
            with self.assertRaises(FileNotFoundError):
                runner.summarize(root, value)
            for item in value["runs"]:
                score = 1.0 if item["arm"] == "gt_only_10k" else 0.5
                runner.benchmark.write_json(root / "evaluation" / item["name"] / "test/planning_metrics.json", dict(
                    status="complete", predictions=17, dataset_samples=17, eligible_samples=11,
                    metrics={key: {"average": score} for key in ("L2", "obj_col", "obj_box_col")}))
            runner.summarize(root, value)
            result = json.loads((root / "comparison.json").read_text())
            self.assertEqual(len(result["per_run"]), 9)
            self.assertEqual(result["comparisons"]["equal_compute"]["reference"], "gt_only_40k")
            self.assertEqual(result["comparisons"]["gt_budget_effect"]["metrics"]["L2"]["delta_mean"], -0.5)


if __name__ == "__main__":
    unittest.main()
