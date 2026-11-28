"""CPU contracts; accelerator qualification is recorded separately."""
import ast
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "tasks/planning/sparsedrive"
spec = importlib.util.spec_from_file_location("sparsedrive_configure", MODULE / "configure.py")
configure = importlib.util.module_from_spec(spec)
spec.loader.exec_module(configure)


class Fields(dict):
    __getattr__ = dict.__getitem__


def minimal_config(stage):
    head = Fields(task_config=Fields(with_map=False, with_motion_plan=stage == 2))
    if stage == 2:
        head["motion_plan_head"] = Fields(type="MotionPlanningHead", operation_order=["gnn", "refine"])
    return Fields(model=Fields(head=head, img_backbone=Fields(pretrained=None)),
                  load_from=None if stage == 1 else "/own/stage1/model.pth",
                  data=Fields({split: Fields(pipeline=[], expected_camera_names=configure.CAMERAS)
                               for split in ("train", "val", "test")}))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class MapFreeContracts(unittest.TestCase):
    def test_compact_input_requires_its_own_receipt_and_source(self):
        source = MODULE / "run_experiment.py"
        function = next(node for node in ast.parse(source.read_text()).body
                        if isinstance(node, ast.FunctionDef) and node.name == "validate_compact_overlay")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            implementation = root / "compact_input.py"
            implementation.write_text("qualified implementation")
            receipt = dict(compact_input=True, source_files={"compact_input.py": digest(implementation)})
            path = root / "validation.json"
            path.write_text(json.dumps(receipt))
            namespace = dict(Path=Path, json=json, sha256=digest, __file__=str(root / "run_experiment.py"))
            exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
            check = namespace["validate_compact_overlay"]
            check(path, 8, 4)
            with self.assertRaisesRegex(ValueError, "pipeline qualification"):
                check(path, 4, 4)
            implementation.write_text("changed implementation")
            with self.assertRaisesRegex(ValueError, "source changed"):
                check(path, 8, 4)
            receipt["compact_input"] = False
            path.write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError, "pipeline qualification"):
                check(path, 8, 4)

    def test_compact_input_rejects_missing_resize_before_photometric(self):
        source = MODULE / "compact_input.py"
        function = next(node for node in ast.parse(source.read_text()).body
                        if isinstance(node, ast.FunctionDef) and node.name == "_resize")
        namespace = {}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
        with self.assertRaisesRegex(ValueError, "resize before photometric"):
            namespace["_resize"](None, {})

    def test_batch_overlay_requires_all_stage_configs_and_resume_equivalence(self):
        source = MODULE / "run_experiment.py"
        tree = ast.parse(source.read_text())
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                        and node.name == "validate_batch_overlay")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "configs").mkdir()
            names = [f"{arm}_stage{stage}_seed0.py" for arm in ("gt_only", "gt_virtual") for stage in (1, 2)]
            for name in names:
                (root / "configs" / name).write_text(name)
            sources = ("batch_input.py", "validate_batch_input.py")
            for name in sources:
                (root / name).write_text(name)
            receipt = dict(camera_threads=8, batch_threads=4, exact_sampler=True, exact_resume=True,
                           config_hashes={name: digest(root / "configs" / name) for name in names},
                           source_files={name: digest(root / name) for name in sources})
            path = root / "validation.json"
            path.write_text(json.dumps(receipt))
            namespace = dict(Path=Path, json=json, sha256=digest, __file__=str(root / "run_experiment.py"))
            exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
            check = namespace["validate_batch_overlay"]
            check(path, root, 8, 4)
            with self.assertRaisesRegex(ValueError, "resume equivalence"):
                check(path, root, 8, 2)
            receipt["exact_resume"] = False
            path.write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError, "resume equivalence"):
                check(path, root, 8, 4)
            receipt["exact_resume"] = True
            path.write_text(json.dumps(receipt))
            (root / "configs/gt_virtual_stage2_seed0.py").write_text("changed pipeline")
            with self.assertRaisesRegex(ValueError, "not qualified"):
                check(path, root, 8, 4)

    def test_batch_input_rejects_an_unknown_random_pipeline(self):
        source = MODULE / "batch_input.py"
        tree = ast.parse(source.read_text())
        nodes = [node for node in tree.body if
                 isinstance(node, ast.FunctionDef) and node.name == "check_pipeline"
                 or isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "_pipeline"
                                                        for target in node.targets)]
        namespace = {}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), namespace)
        dataset = SimpleNamespace(pipeline=SimpleNamespace(transforms=[SimpleNamespace()]))
        with self.assertRaisesRegex(ValueError, "Unqualified batch input pipeline"):
            namespace["check_pipeline"](dataset)

    def test_input_overlay_requires_matching_real_data_and_source_receipt(self):
        source = MODULE / "run_experiment.py"
        tree = ast.parse(source.read_text())
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                        and node.name == "validate_input_overlay")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime = root / "runtime"
            runtime.mkdir()
            (root / "configs").mkdir()
            (runtime / "runtime_manifest.json").write_text("frozen runtime")
            config = root / "configs/gt_virtual_stage1_seed0.py"
            config.write_text("frozen dataset")
            names = ("parallel_input.py", "train_parallel_input.py", "validate_parallel_input.py", "run_experiment.py")
            for name in names:
                (root / name).write_text(name)
            receipt = dict(status="passed", exact_inputs=True, exact_rng=True,
                           domains=dict(gt=12, virtual=12), runtime_manifest_sha256=digest(runtime / "runtime_manifest.json"),
                           config_sha256=digest(config), source_files={name: digest(root / name) for name in names})
            receipt_path = root / "validation.json"
            receipt_path.write_text(json.dumps(receipt))
            namespace = dict(Path=Path, json=json, sha256=digest, __file__=str(root / "run_experiment.py"))
            exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
            check = namespace["validate_input_overlay"]
            check(receipt_path, runtime, root)
            (root / "parallel_input.py").write_text("changed after validation")
            with self.assertRaisesRegex(ValueError, "source changed"):
                check(receipt_path, runtime, root)
            (root / "parallel_input.py").write_text("parallel_input.py")
            receipt["exact_rng"] = False
            receipt_path.write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError, "real-data equivalence"):
                check(receipt_path, runtime, root)

    def test_budget_has_margin_over_original(self):
        values = configure.budgets("equal_pooled_epochs")
        self.assertEqual(values["gt_only"], {"stage1": 19440, "stage2": 4320})
        self.assertEqual(values["gt_virtual"], {"stage1": 100086, "stage2": 22242})
        matched = configure.budgets("equal_steps")
        self.assertEqual(matched["gt_only"], matched["gt_virtual"])

    def test_pipeline_removes_absent_map_supervision_without_mutating_original(self):
        original = [{"type": "VectorizeMap"}, {"type": "Collect", "keys": ["img", "gt_map_pts", "vectors"], "meta_keys": []}]
        result = configure.no_map_pipeline(original)
        self.assertEqual(result, [{"type": "Collect", "keys": ["img"], "meta_keys": ["token"]}])
        self.assertEqual(len(original), 2)
        self.assertEqual(original[1]["meta_keys"], [])

    def test_native_head_rejects_missing_map_with_cross_attention(self):
        path = MODULE / "upstream/projects/mmdet3d_plugin/models/motion/motion_planning_head.py"
        text = path.read_text()
        ast.parse(text)
        self.assertIn('if map_output is None:', text)
        self.assertIn('if "cross_gnn" in self.operation_order:', text)
        self.assertIn('raise ValueError("Map-free planning cannot contain cross_gnn")', text)

    def test_no_map_guard_executes_without_map_tensors(self):
        path = MODULE / "upstream/projects/mmdet3d_plugin/models/motion/motion_planning_head.py"
        tree = ast.parse(path.read_text())
        block = next(node for node in ast.walk(tree) if isinstance(node, ast.If)
                     and ast.unparse(node.test) == "map_output is None")
        code = compile(ast.Module(body=[block], type_ignores=[]), str(path), "exec")
        exec(code, {"map_output": None, "self": SimpleNamespace(operation_order=["gnn", "refine"])})
        with self.assertRaisesRegex(ValueError, "cross_gnn"):
            exec(code, {"map_output": None, "self": SimpleNamespace(operation_order=["cross_gnn"])})

    def test_pretrained_stage1_is_forbidden(self):
        cfg = minimal_config(1)
        configure.validate(cfg, 1)
        cfg["load_from"] = "ckpt/sparsedrive_stage1.pth"
        with self.assertRaisesRegex(ValueError, "task-pretrained"):
            configure.validate(cfg, 1)

    def test_stage2_only_accepts_matching_new_stage1(self):
        cfg = minimal_config(2)
        configure.validate(cfg, 2, "/own/stage1/model.pth")
        cfg["load_from"] = "/other_arm/stage1/model.pth"
        with self.assertRaisesRegex(ValueError, "own newly trained Stage1"):
            configure.validate(cfg, 2, "/own/stage1/model.pth")

    def test_map_head_cannot_be_frozen_and_left_present(self):
        cfg = minimal_config(1)
        cfg.model.head["map_head"] = Fields(train=False)
        with self.assertRaisesRegex(ValueError, "must not be instantiated"):
            configure.validate(cfg, 1)

    def test_qualification_resume_uses_dictionary_field(self):
        text = (MODULE / "qualify.py").read_text()
        self.assertIn('cfg.custom_hooks[-1]["stop_after"] = 3', text)
        self.assertNotIn('cfg.custom_hooks[-1].stop_after', text)


if __name__ == "__main__":
    unittest.main()
