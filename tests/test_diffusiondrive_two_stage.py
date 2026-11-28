"""Targeted CPU contracts; actual eight-card checks are separate."""
import ast
import copy
import hashlib
import importlib.util
import itertools
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "tasks/e2e/diffusiondrive"
spec = importlib.util.spec_from_file_location("two_stage_config", MODULE / "two_stage_config.py")
config = importlib.util.module_from_spec(spec)
spec.loader.exec_module(config)


class Fields(dict):
    __getattr__ = dict.__getitem__


def minimal(stage):
    head = Fields(task_config=Fields(with_map=False, with_motion_plan=stage == 2))
    if stage == 2:
        head["motion_plan_head"] = Fields(type="V13MotionPlanningHead", map_free=True, num_map=0,
            interact_operation_order=["gnn"], diff_operation_order=["anchor_cross_gnn", "refine"])
    data = Fields({name: Fields(expected_camera_names=config.CAMERAS, pipeline=[])
                   for name in ("train", "val", "test")})
    data["samples_per_gpu"] = 8 if stage == 1 else 6
    return Fields(model=Fields(head=head), data=data,
                  load_from=None if stage == 1 else "/own/stage1/model.pth")


class TwoStageTest(unittest.TestCase):
    def test_two_budgets_and_own_parent(self):
        self.assertEqual(config.BUDGETS, {1: 100000, 2: 40000})
        config.validate(minimal(1), 1)
        cfg = minimal(2)
        config.validate(cfg, 2, cfg.load_from)
        with self.assertRaisesRegex(ValueError, "own Stage1"):
            config.validate(cfg, 2, "/other/parent")
        cfg = minimal(1)
        cfg["load_from"] = "/old/public.pth"
        with self.assertRaisesRegex(ValueError, "task-pretrained"):
            config.validate(cfg, 1)

    def test_keep_diffusion_anchor_attention_but_reject_map(self):
        cfg = minimal(2)
        config.validate(cfg, 2, cfg.load_from)
        cfg.model.head.motion_plan_head.diff_operation_order.append("map_cross_gnn")
        with self.assertRaisesRegex(ValueError, "map attention"):
            config.validate(cfg, 2, cfg.load_from)

    def test_map_free_is_explicit_and_legacy_still_requires_maps(self):
        path = MODULE / "upstream/projects/mmdet3d_plugin/models/motion/motion_planning_head_v13.py"
        tree = ast.parse(path.read_text())
        method = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                      and n.name == "_select_map_features")
        namespace = {}
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
        select = namespace[method.name]
        self.assertEqual(select(SimpleNamespace(map_free=True), None), (None, None))
        with self.assertRaises(ValueError):
            select(SimpleNamespace(map_free=True), {})
        with self.assertRaises(ValueError):
            select(SimpleNamespace(map_free=False), None)

    def test_pipeline_does_not_mutate_original(self):
        pipeline = [dict(type="VectorizeMap"), dict(type="Collect", keys=["img", "gt_map_pts"], meta_keys=[])]
        self.assertEqual(config.no_map_pipeline(pipeline), [dict(type="Collect", keys=["img"], meta_keys=["token"])])
        self.assertEqual(len(pipeline), 2)

    def test_proportional_sequence_order_and_resume(self):
        import numpy as np
        import torch
        source = MODULE / "upstream/projects/mmdet3d_plugin/datasets/samplers/group_in_batch_sampler.py"
        base = next(n for n in ast.parse(source.read_text()).body if isinstance(n, ast.ClassDef))
        source2 = MODULE / "two_stage_plugin.py"
        sampler = next(n for n in ast.parse(source2.read_text()).body if isinstance(n, ast.ClassDef))
        namespace = dict(np=np, torch=torch, copy=copy, hashlib=hashlib, itertools=itertools,
                         Sampler=object, get_dist_info=lambda: (0, 1), sync_random_seed=lambda seed: seed)
        exec(compile(ast.Module(body=[base, sampler], type_ignores=[]), str(source2), "exec"), namespace)
        dataset = type("Dataset", (), {"__len__": lambda self: 10})()
        dataset.flag = np.array([0] * 2 + [1] * 8)
        dataset.data_infos = [dict(benchmark_domain="gt")] * 2 + [dict(benchmark_domain="virtual")] * 8
        dataset.keep_consistent_seq_aug = True
        dataset.get_augmentation = lambda: {"fixed": 1}
        cls = namespace["ProportionalSequenceSampler"]
        original = cls(dataset, batch_size=1, world_size=1, rank=0)
        iterator = iter(original)
        batches = [next(iterator) for _ in range(10)]
        indices = [batch[0]["idx"] for batch in batches]
        self.assertEqual(sorted(indices), list(range(10)))
        self.assertEqual([i for i in indices if i >= 2], list(range(2, 10)))
        next(iterator)
        state = original.state_dict()
        expected = [next(iterator) for _ in range(15)]
        resumed = cls(dataset, batch_size=1, world_size=1, rank=0)
        resumed.load_state_dict(state)
        actual = iter(resumed)
        self.assertEqual(expected, [next(actual) for _ in range(15)])


class Stage1SelectionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.arm = "gt_virtual"
        self.work = self.root / "runs" / f"{self.arm}_stage1_seed0"
        self.logs = self.root / "execution" / self.arm / "logs"
        self.logs.mkdir(parents=True)
        (self.root / "protocol.json").write_text(json.dumps({"budgets": {"1": 6000}, "validation_every": 2000}))
        self.write_exit("stage1_train_to_006000", 0)
        self.coverage = []
        tree = ast.parse((MODULE / "two_stage_run.py").read_text())
        names = {"select_stage1_checkpoint", "bind_stage1_parent"}
        namespace = dict(Path=Path, json=json, math=math, STAGE1_SELECTION="best val mAP",
                         check_bundle=self.check_bundle, digest=lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest(),
                         check_coverage=lambda p, n: self.coverage.append((p, n)), validate=config.validate)
        exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names],
                                type_ignores=[]), "selection", "exec"), namespace)
        self.select, self.bind = namespace["select_stage1_checkpoint"], namespace["bind_stage1_parent"]
        for step, score in [(2000, 0.25), (4000, 0.25), (6000, 0.10)]:
            bundle = self.work / f"full_iter_{step:06d}"
            bundle.mkdir(parents=True)
            (bundle / "model.pth").write_bytes(f"model-{step}".encode())
            dest = self.root / "evaluation" / self.arm / f"stage1_val_{step:06d}"
            dest.mkdir(parents=True)
            (dest / "detection_metrics.json").write_text(json.dumps({"mAP_10class": score, "samples": 340}))
            (dest / "receipt.json").write_text(json.dumps(dict(status="complete", stage=1, split="val", world_size=8,
                samples=340, checkpoint=str(bundle / "model.pth"), checkpoint_sha256=namespace["digest"](bundle / "model.pth"))))
            self.write_exit(f"stage1_val_{step:06d}", 0)

    def write_exit(self, phase, rc):
        (self.logs / (phase + ".exit.json")).write_text(json.dumps({"returncode": rc}))

    def check_bundle(self, path, world, step):
        if not (path / "model.pth").is_file():
            raise ValueError("Stage1 bundle missing")
        self.assertEqual((world, path.name), (8, f"full_iter_{step:06d}"))

    def test_best_validation_earlier_tie_and_test_excluded(self):
        test = self.root / "evaluation" / self.arm / "test"
        test.mkdir()
        (test / "detection_metrics.json").write_text('{"mAP_10class": 1.0}')
        selected = self.select(self.root, self.arm)
        self.assertEqual(selected["step"], 2000)
        self.assertEqual(len(selected["candidates"]), 3)
        self.assertFalse(selected["test_used_for_selection"])
        self.assertEqual(self.coverage[0][1], 340)

    def test_reject_incomplete_stage1_and_failed_validation(self):
        self.write_exit("stage1_train_to_006000", 1)
        with self.assertRaisesRegex(ValueError, "not completed"):
            self.select(self.root, self.arm)
        self.write_exit("stage1_train_to_006000", 0)
        self.write_exit("stage1_val_004000", 1)
        with self.assertRaisesRegex(ValueError, "Invalid Stage1"):
            self.select(self.root, self.arm)

    def test_missing_candidate_and_nonfinite_metric_rejected(self):
        path = self.root / "evaluation" / self.arm / "stage1_val_004000/detection_metrics.json"
        path.write_text('{"mAP_10class": NaN, "samples": 340}')
        with self.assertRaisesRegex(ValueError, "Invalid Stage1"):
            self.select(self.root, self.arm)
        path.unlink()
        with self.assertRaises(FileNotFoundError):
            self.select(self.root, self.arm)

    def test_wrong_arm_and_changed_checkpoint_rejected(self):
        path = self.root / "evaluation" / self.arm / "stage1_val_002000/receipt.json"
        receipt = json.loads(path.read_text())
        wrong = dict(receipt, checkpoint=receipt["checkpoint"].replace("gt_virtual", "gt_only"))
        path.write_text(json.dumps(wrong))
        with self.assertRaisesRegex(ValueError, "Invalid Stage1"):
            self.select(self.root, self.arm)
        path.write_text(json.dumps(receipt))
        (self.work / "full_iter_002000/model.pth").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "checkpoint changed"):
            self.select(self.root, self.arm)

    def test_parent_updates_hook_and_resets_resume_without_changing_optimizer(self):
        cfg = minimal(2)
        cfg.custom_hooks = [dict(type="DiffusionDriveTwoStageContractHook", stage1_checkpoint=cfg.load_from)]
        cfg.optimizer = dict(lr=3e-5)
        cfg.resume_from = "old-stage2-state"
        self.bind(cfg, Path("/own/best/model.pth"))
        self.assertEqual(cfg.load_from, cfg.custom_hooks[0]["stage1_checkpoint"])
        self.assertEqual(cfg.load_from, "/own/best/model.pth")
        self.assertIsNone(cfg.resume_from)
        self.assertEqual(cfg.optimizer, dict(lr=3e-5))

    def test_explicit_early_stop_selects_only_completed_grid(self):
        self.write_exit("stage1_train_to_006000", 1)
        self.write_exit("stage1_train_to_004000", 0)
        policy = dict(arm=self.arm, completed_step=4000, reason="User ended Stage1")
        selected = self.select(self.root, self.arm, policy)
        self.assertEqual(selected["step"], 2000)
        self.assertEqual(len(selected["candidates"]), 2)
        self.assertFalse(selected["stage1_budget_complete"])
        self.assertEqual(selected["stage1_planned_steps"], 6000)
        self.assertEqual(selected["stage1_completed_boundary"], 4000)
        self.assertEqual(selected["early_stop"], policy)
        with self.assertRaisesRegex(ValueError, "not completed"):
            self.select(self.root, self.arm)

    def test_early_stop_rejects_wrong_arm_boundary_and_missing_validation(self):
        policy = dict(arm=self.arm, completed_step=4000, reason="User ended Stage1")
        for changes in [dict(arm="gt_only"), dict(completed_step=3000), dict(completed_step=6000),
                        dict(completed_step=0), dict(reason="")]:
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "early-stop"):
                self.select(self.root, self.arm, dict(policy, **changes))
        self.write_exit("stage1_train_to_004000", 0)
        self.write_exit("stage1_val_004000", 1)
        with self.assertRaisesRegex(ValueError, "Invalid Stage1"):
            self.select(self.root, self.arm, policy)


if __name__ == "__main__":
    unittest.main()
