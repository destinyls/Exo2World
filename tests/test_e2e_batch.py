"""E2E orchestration contracts without importing models or starting training."""

import copy
import fcntl
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "tasks/e2e"
spec = importlib.util.spec_from_file_location("e2e_batch", MODULE / "batch.py")
batch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(batch)
sys.path.insert(0, str(ROOT / "scripts"))
import export_source_release as release
import source_layout as layout


class E2EBatchTests(unittest.TestCase):
    def spec(self):
        data = json.loads((MODULE / "examples/gt_virtual.json").read_text())
        for job in data["jobs"]:
            job["python"] = sys.executable
        return data

    def test_registry_has_three_distinct_modules_and_protocol_boundaries(self):
        models = batch.read_json(batch.REGISTRY)["models"]
        new_models = {"ssr", "law", "bev_planner", "genad", "gaussianad"}
        self.assertEqual(set(models), {"diffusiondrive", "sparsedrive", "momad"} | new_models)
        for name in new_models:
            self.assertEqual(set(models[name]["entries"]), {"prepare"})
            self.assertEqual(models[name]["entries"]["prepare"]["devices"], 0)
        self.assertEqual(models["momad"]["protocols"], ["nuscenes", "gt_virtual_fourcam"])
        for model in models.values():
            self.assertTrue((ROOT / model["guide"]).is_file())
        self.assertEqual(models["diffusiondrive"]["entries"]["campaign"]["script"],
                         "scripts/run_diffusiondrive_formal_benchmark.py")

    def test_planning_is_side_effect_free_and_preserves_native_arguments(self):
        data = self.spec()
        with patch.object(batch.subprocess, "Popen", side_effect=AssertionError("must not launch")):
            plan = batch.build_plan(data)
        for native, job in zip(data["jobs"], plan["jobs"], strict=True):
            self.assertEqual(job["command"][2:], native["args"])
            self.assertEqual(job["command"][0], sys.executable)
            self.assertIn("entry_sha256", job)
            self.assertEqual(job["env"]["CUDA_VISIBLE_DEVICES"], "0,1,2,3,4,5,6,7")
            self.assertNotIn("ROCR_VISIBLE_DEVICES", job["env"])

    def test_interpreter_symlink_is_not_resolved_out_of_venv(self):
        with tempfile.TemporaryDirectory() as directory:
            python = Path(directory) / "venv-python"
            python.symlink_to(sys.executable)
            data = self.spec()
            data["jobs"][0]["python"] = str(python)
            self.assertEqual(batch.build_plan(data)["jobs"][0]["command"][0], str(python))

    def test_rejects_unknown_fields_protocols_devices_and_shell_strings(self):
        changes = [
            {"id": "../escape"}, {"entry": "unknown"}, {"protocol": "nuscenes"},
            {"python": "python3"}, {"devices": [0] * 8}, {"devices": [True] + list(range(1, 8))},
            {"args": "--root /run"}, {"args": ["--launcher=pytorch"]}, {"unexpected": True},
        ]
        for change in changes:
            with self.subTest(change=change):
                data = self.spec()
                data["jobs"][0].update(change)
                with self.assertRaises(ValueError):
                    batch.build_plan(data)
        data = self.spec()
        data["jobs"][1]["id"] = data["jobs"][0]["id"]
        with self.assertRaises(ValueError):
            batch.build_plan(data)

    def test_momad_cannot_claim_gt_virtual_support(self):
        data = batch.read_json(MODULE / "examples/momad.json")
        data["jobs"][0]["protocol"] = "gt_virtual_fourcam"
        with self.assertRaisesRegex(ValueError, "no adapter"):
            batch.build_plan(data)

    def test_momad_fourcam_entry_only_qualifies(self):
        data = batch.read_json(MODULE / "examples/momad_fourcam_qualification.json")
        plan = batch.build_plan(data)
        self.assertIn("launch_qualification.py", plan["jobs"][0]["command"][1])
        self.assertEqual(plan["jobs"][0]["entry"], "qualify_fourcam")
        data["jobs"][0]["protocol"] = "nuscenes"
        with self.assertRaisesRegex(ValueError, "no adapter"):
            batch.build_plan(data)

    def test_momad_native_launch_and_missing_private_source(self):
        data = batch.read_json(MODULE / "examples/momad.json")
        if not (MODULE / "momad/adapted/open_loop/tools/train.py").exists():
            with self.assertRaises(FileNotFoundError):
                batch.build_plan(data)
            return
        job = batch.build_plan(data)["jobs"][0]
        self.assertIn("torch.distributed.run", job["command"])
        self.assertIn("--nproc_per_node=8", job["command"])
        self.assertEqual(job["command"][-2:], ["--launcher", "pytorch"])
        registry = batch.read_json(batch.REGISTRY)
        registry["models"]["momad"]["entries"]["train"]["script"] = "tasks/e2e/missing.py"
        with self.assertRaisesRegex(FileNotFoundError, "source not installed"):
            batch.build_plan(data, registry)

    def test_source_paths_cannot_escape_repository(self):
        for path in ("../private.py", "/tmp/private.py"):
            with self.assertRaises(ValueError):
                batch.source_path(path)

    def test_execution_requires_explicit_cli_switch(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "batch"
            result = subprocess.run(
                [sys.executable, str(MODULE / "batch.py"), "run", "--spec",
                 str(MODULE / "examples/gt_virtual.json"), "--output-dir", str(output)],
                text=True, capture_output=True, check=False,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("requires --execute", result.stderr)
            self.assertFalse(output.exists())

    def test_failure_stops_queue_and_existing_run_is_never_repeated(self):
        plan = batch.build_plan(self.spec())
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "batch"
            with patch.object(batch, "run_child", return_value=7) as child:
                self.assertEqual(batch.execute(plan, output), 1)
                child.assert_called_once()
                self.assertEqual(batch.read_json(output / "result.json")["status"], "failed")
                self.assertEqual(batch.read_json(output / plan["jobs"][0]["id"] / "exit.json")["returncode"], 7)
                with self.assertRaises(FileExistsError):
                    batch.execute(plan, output)
                child.assert_called_once()

    def test_success_is_process_completion_not_scientific_acceptance(self):
        plan = batch.build_plan(self.spec())
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "batch"
            with patch.object(batch, "run_child", return_value=0):
                self.assertEqual(batch.execute(plan, output), 0)
            result = batch.read_json(output / "result.json")
            self.assertEqual(result["status"], "processes_completed")
            self.assertEqual(len(result["jobs"]), 2)
            self.assertIn("native selection/test", result["result_scope"])

    def test_interruption_has_receipt_and_locks_are_released(self):
        plan = batch.build_plan(self.spec())
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "batch"
            with patch.object(batch, "run_child", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    batch.execute(plan, output)
            self.assertEqual(batch.read_json(output / "result.json")["status"], "interrupted")
            with patch.object(batch, "run_child", return_value=0):
                self.assertEqual(batch.execute(plan, Path(directory) / "next"), 0)

    def test_device_lock_prevents_overlapping_batches(self):
        plan = batch.build_plan(self.spec())
        with tempfile.TemporaryDirectory() as directory:
            lock_dir = Path(directory) / f"geniedrive-e2e-{os.getuid()}"
            lock_dir.mkdir()
            with (lock_dir / "device-0.lock").open("a") as lock:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                with patch.object(batch.tempfile, "gettempdir", return_value=directory):
                    with patch.object(batch, "run_child") as child:
                        with self.assertRaisesRegex(RuntimeError, "reserved"):
                            batch.execute(plan, Path(directory) / "batch")
                        child.assert_not_called()

    def test_config_changes_and_source_output_directories_fail_before_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.json"
            config.write_text("{}")
            data = self.spec()
            data["jobs"][0]["args"].append(str(config))
            plan = batch.build_plan(data)
            config.write_text('{"changed": true}')
            with self.assertRaisesRegex(ValueError, "configuration changed"):
                batch.execute(plan, Path(directory) / "batch")
        plan = batch.build_plan(self.spec())
        with self.assertRaisesRegex(ValueError, "outside source"):
            batch.execute(plan, MODULE / "private-result")

    def test_child_environment_and_literal_arguments_are_isolated(self):
        job = batch.build_plan(self.spec())["jobs"][0]
        job = copy.deepcopy(job)
        job["command"] = [sys.executable, "-c",
                          "import os,sys,json; print(json.dumps([os.getenv('RANK'),os.getenv('PYTHONPATH'),sys.argv[1]]))",
                          "literal; echo must-not-execute"]
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "process.log"
            with patch.dict(os.environ, {"RANK": "7", "PYTHONPATH": "/wrong/plugin"}):
                self.assertEqual(batch.run_child(job, log), 0)
            value = json.loads(log.read_text())
            self.assertEqual(value, [None, job["env"]["PYTHONPATH"], job["command"][-1]])

    def test_momad_local_aliases_and_release_exclusion(self):
        for alias, target in layout.LOCAL_COMPATIBILITY_PATHS.items():
            # Historical aliases are local-only; the public adapted tree is canonical.
            if not (ROOT / alias).exists():
                continue
            self.assertTrue((ROOT / alias).is_symlink())
            self.assertEqual((ROOT / alias).resolve(), (ROOT / target).resolve())
            self.assertFalse((ROOT / target).is_symlink())
        self.assertTrue(release.selected("tasks/e2e/momad/README.md"))
        self.assertTrue(release.selected("tasks/e2e/momad/configure.py"))
        self.assertTrue(release.selected("tasks/e2e/common/protocol.py"))
        self.assertTrue(release.selected("tasks/e2e/batch.py"))
        self.assertTrue(release.selected("tasks/e2e/momad/adapted/open_loop/tools/train.py"))
        for path in ("reproductions/momad/upstream/README.md", "reproductions/momad/reports/result.json"):
            self.assertFalse(release.selected(path))


if __name__ == "__main__":
    unittest.main()
