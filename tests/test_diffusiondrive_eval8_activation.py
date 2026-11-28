import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from activate_diffusiondrive_eval8 import activate
from run_diffusiondrive_benchmark import write_json


class EvaluationActivationTests(unittest.TestCase):
    def fixture(self, root):
        backup = root / "attempts/eval8_cutover_20261011"
        for base in (root, backup):
            write_json(base / "protocol.json", {"counts": {"gt_val": 340}})
            write_json(base / "parallel_assignment.json", {"frozen": True})
        for name in ("diffusiondrive_distributed_eval.py", "run_diffusiondrive_eval8_benchmark.py",
                     "launch_diffusiondrive_benchmark_arm.sh"):
            target = root / "code/scripts" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("frozen test fixture\n")
        for arm in ("gt_only", "gt_virtual"):
            guard = root / f"logs/parallel_{arm}_seed1_train.log"
            write_json(guard, {"kind": "planned_eval8_cutover_guard"})
            write_json(root / f"parallel/status_{arm}.json", dict(
                status="failed", error=f"Unresolved previous attempt: /benchmark/logs/{guard.name}"))
            folder = root / "parallel/eval8_qualification" / arm
            result = folder / "val_000500"
            metrics = dict(status="complete", predictions=340, dataset_samples=340,
                           eligible_samples=220, metrics={"L2": {"average": 1.4}})
            write_json(result / "planning_metrics.json", metrics)
            (result / "predictions.pkl").write_bytes(b"qualification predictions")
            metrics["metrics"]["L2"]["average"] = 1.2
            write_json(root / f"evaluation/{arm}_seed0/val_000500/planning_metrics.json", metrics)
            counts = [51, 34, 51, 34, 51, 34, 51, 34]
            tokens = [str(i) for i in range(340)]
            write_json(result / "rank_audit/collection.json", dict(
                status="complete", world_size=8, ordered_indices=list(range(340)),
                sample_tokens=tokens, rank_counts=counts))
            start = 0
            for rank, count in enumerate(counts):
                indices = list(range(start, start + count))
                write_json(result / f"rank_audit/rank_{rank}.json", dict(
                    status="complete", rank=rank, world_size=8, predictions=count,
                    indices=indices, sample_tokens=tokens[start:start + count],
                    scenes=list({i // 17 for i in indices})))
                start += count
            write_json(folder / "logs/eight_rank_val_000500.exit.json", dict(returncode=0, argv=[
                "--nproc_per_node=8", f"/benchmark/configs/{arm}_seed0_val.py",
                f"/benchmark/runs/{arm}_seed0/full_iter_000500/model.pth"]))
            write_json(folder / "logs/eight_rank_val_000500.command.json", {})
            (folder / "logs/eight_rank_val_000500.log").write_text("completed\n")

    def test_activation_retains_failed_parity_and_historical_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root)
            historical = root / "evaluation/gt_only_seed0/val_000500/planning_metrics.json"
            before = historical.read_bytes()
            policy = activate(root)
            self.assertFalse(policy["single_rank_equivalence"])
            self.assertFalse(policy["historical_single_rank_results_used"])
            self.assertEqual(historical.read_bytes(), before)
            self.assertEqual(json.loads((root / "parallel/eval8_qualification/gt_only/parity.json")
                                        .read_text())["status"], "not_equivalent")
            self.assertTrue((root / "eval8/evaluation/gt_only_seed0/val_000500/adoption.json").is_file())
            self.assertFalse((root / "logs/parallel_gt_only_seed1_train.log").exists())
            with self.assertRaises(FileExistsError):
                activate(root)

    def test_bad_rank_receipt_blocks_activation_before_any_writes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root)
            path = root / "parallel/eval8_qualification/gt_virtual/val_000500/rank_audit/rank_7.json"
            row = json.loads(path.read_text())
            row["indices"][0] = 0
            write_json(path, row)
            with self.assertRaises(AssertionError):
                activate(root)
            self.assertFalse((root / "eval8").exists())
            self.assertFalse((root / "parallel/evaluation_execution.json").exists())
            self.assertTrue((root / "logs/parallel_gt_only_seed1_train.log").is_file())
