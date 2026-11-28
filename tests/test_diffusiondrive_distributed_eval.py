import copy
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_diffusiondrive_eval8_benchmark as runner
from diffusiondrive_distributed_eval import SerialNoise, validate_partitions
from run_diffusiondrive_eval8_benchmark import compare_metrics, evaluation_command


class DistributedEvaluationTests(unittest.TestCase):
    def infos(self):
        return [dict(scene_token=str(i // 3), timestamp=(i // 3) * 100e6 + (i % 3) * .5e6)
                for i in range(9)]

    def test_scene_atomic_ordered_shards(self):
        validate_partitions(self.infos(), [[0, 1, 2], [3, 4, 5, 6, 7, 8]])

    def test_reject_bad_partitions(self):
        for parts in ([[0, 1], list(range(2, 9))], [list(range(8)), [7, 8]],
                      [list(range(8))], [list(range(9)), []], [list(range(3, 9)), [0, 1, 2]]):
            with self.subTest(parts=parts), self.assertRaises(ValueError):
                validate_partitions(self.infos(), parts)

    def test_reject_continuous_temporal_boundary(self):
        infos = self.infos()
        infos[3]["timestamp"] = infos[2]["timestamp"] + 1e6
        with self.assertRaisesRegex(ValueError, "temporal"):
            validate_partitions(infos, [list(range(3)), list(range(3, 9))])

    def test_sharded_noise_reproduces_serial_draws(self):
        rng = random.Random(43)
        reference = [rng.gauss(0, 1) for _ in range(30)]
        for start, end in [(0, 11), (11, 20), (20, 30)]:
            rng = random.Random(43)
            stream = SerialNoise(lambda shape, **kwargs: rng.gauss(0, 1))
            for index in range(start, end):
                stream.begin(index)
                self.assertEqual(stream.randn((1, 6, 6, 2)), reference[index])
            self.assertEqual(stream.skipped, start)

    def test_noise_contract_fails_closed(self):
        noise = SerialNoise(lambda *args, **kwargs: 0)
        noise.begin(0)
        with self.assertRaisesRegex(RuntimeError, "Missing|Expected"):
            noise.begin(1)
        with self.assertRaisesRegex(RuntimeError, "shape"):
            noise.randn((1, 1))
        noise.randn((1, 6, 6, 2))
        with self.assertRaisesRegex(RuntimeError, "Unexpected"):
            noise.randn((1, 6, 6, 2))

    def test_only_evaluation_is_rewritten(self):
        original = ["python", "--nproc_per_node=1", "tools/test.py", "val.py", "model.pth"]
        command, env = evaluation_command(Path("/b"), original, {"KEEP": "yes"}, Path("/audit"))
        self.assertIn("--nproc_per_node=8", command)
        self.assertIn("/b/code/scripts/diffusiondrive_distributed_eval.py", command)
        self.assertIn("--nproc_per_node=1", original)
        self.assertEqual(env["HIP_VISIBLE_DEVICES"], "0,1,2,3,4,5,6,7")
        self.assertEqual(env["KEEP"], "yes")
        with self.assertRaises(ValueError):
            evaluation_command(Path("/b"), ["tools/train.py"], {}, Path("/audit"))

    def test_metric_parity_requires_all_metrics_and_counts(self):
        reference = dict(status="complete", predictions=340, dataset_samples=340,
                         eligible_samples=220, metrics={"L2": {"average": 1., "horizons": [0.5, 1.]}})
        self.assertEqual(compare_metrics(reference, reference)["status"], "passed")
        for key in ("predictions", "eligible_samples"):
            candidate = copy.deepcopy(reference)
            candidate[key] -= 1
            with self.assertRaises(ValueError):
                compare_metrics(reference, candidate)
        for score in (1.01, float("nan")):
            candidate = copy.deepcopy(reference)
            candidate["metrics"]["L2"]["average"] = score
            with self.assertRaises(ValueError):
                compare_metrics(reference, candidate)

    def test_uniform_eight_rank_run_preserves_training_and_isolates_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            work = root / "runs/gt_only_seed0"
            for step in (500, 1000):
                p = work / f"full_iter_{step:06d}/model.pth"
                p.parent.mkdir(parents=True)
                p.write_bytes(b"existing checkpoint")
            calls = []
            (root / "logs").mkdir()
            (root / "logs/gt_only_seed0_train.exit.json").write_text('{"returncode": 0}')
            item = dict(name="gt_only_seed0", seed=0, config="frozen_train.py", work_dir=str(work),
                        evaluation_configs={"val": "frozen_val.py", "test": "frozen_test.py"})
            protocol = dict(iterations=1000, selection="validation only", counts={"gt_val": 340, "gt_test": 578})

            def command(path, name, argv, env=None):
                calls.append((path, name, argv, env))

            def metrics(path, count):
                return {"metrics": {"L2": {"average": .4 if "val_001000" in str(path) else .8}}}

            with patch.object(runner.benchmark, "command", side_effect=command), \
                    patch.object(runner.benchmark, "metrics_check", side_effect=metrics):
                runner.execute_run(root, root / "eval8", protocol, item)
            self.assertEqual(calls[0][1], "gt_only_seed0_train")
            self.assertEqual(calls[0][0], root)
            self.assertIn("tools/train.py", calls[0][2])
            for path, name, argv, env in calls[1:]:
                self.assertEqual(path, root / "eval8")
                self.assertTrue(name.startswith("eval8_gt_only_seed0_"))
                self.assertIn("--nproc_per_node=8", argv)
                self.assertIn("/eval8/evaluation/", env["DD_PLANNING_METRICS_FILE"])
            selected = json.loads((root / "eval8/evaluation/gt_only_seed0/selection.json").read_text())
            self.assertEqual(selected["iteration"], 1000)
            self.assertFalse(selected["test_used_for_selection"])
            self.assertFalse((root / "evaluation").exists())

    def test_seed_zero_cannot_be_retrained_when_receipt_is_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("gt_only_seed0", "gt_virtual_seed0"):
                with patch.object(runner.benchmark, "command") as command:
                    with self.assertRaisesRegex(RuntimeError, "no retraining"):
                        runner.execute_run(root, root / "eval8", {}, dict(name=name, seed=0))
                    command.assert_not_called()


if __name__ == "__main__":
    unittest.main()
