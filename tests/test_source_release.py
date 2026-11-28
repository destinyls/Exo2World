"""Release boundaries and deployment guards, without touching an accelerator."""

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import check_open_source_readiness as checks
import export_source_release as release
import server_resource_monitor as monitor


class ReleaseBoundaryTests(unittest.TestCase):
    def package_import(self, extension=None):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = root / "occ_render"
            package.mkdir()
            (package / "__init__.py").write_bytes((ROOT / "occ_render/__init__.py").read_bytes())
            if extension is not None:
                (package / "comfyui").mkdir()
                (package / "comfyui/__init__.py").write_text("")
                (package / "comfyui/comfyui_nodes.py").write_text(extension)
            return subprocess.run(
                [sys.executable, "-c", "import occ_render; print(occ_render.NODE_CLASS_MAPPINGS)"],
                cwd=root, text=True, capture_output=True, timeout=10,
            )

    def test_video_package_import_does_not_require_comfyui(self):
        result = self.package_import()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "{}")

    def test_installed_comfyui_extension_remains_available(self):
        result = self.package_import("NODE_CLASS_MAPPINGS = {'example': 1}\nNODE_DISPLAY_NAME_MAPPINGS = {}\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("example", result.stdout)

    def test_broken_optional_extension_is_not_silently_suppressed(self):
        result = self.package_import("import missing_comfyui_dependency_for_test\n")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("missing_comfyui_dependency_for_test", result.stderr)

    def test_three_module_scope_excludes_local_evidence_and_other_projects(self):
        for name in ("README.md", "occ_render/model.py", "reproductions/bevformer/README.md",
                     "reproductions/diffusiondrive/upstream/LICENSE"):
            self.assertTrue(release.selected(name))
        for name in ("temp/private.json", "outputs/result.json", "reproductions/momad/logs/log.json", '"'):
            self.assertFalse(release.selected(name))

    def test_gitless_tree_does_not_inherit_parent_index(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            root = Path(directory)
            file = root / "local.py"
            file.write_text("pass\n")
            self.assertEqual(checks.git_visible_files(root), [file])

    def test_detection_sources_and_shared_adapters_are_exported(self):
        self.assertTrue(release.selected("tasks/planning/sparsedrive/configure.py"))
        self.assertIn("tasks/e2e/sparsedrive/upstream", release.VENDORS)
        for name in ("bevdepth", "bevformer", "polarformer", "sparsebev", "streampetr", "bevdet4d", "bevformer_v2", "bevheight_plus", "bevheight", "common"):
            self.assertTrue(release.selected(f"tasks/detection_3d/{name}/README.md"))
        for name in ("bevdepth", "polarformer", "sparsebev", "streampetr", "bevdet4d", "bevformer", "bevheight_plus", "bevheight"):
            self.assertIn(f"tasks/detection_3d/{name}/upstream", release.VENDORS)

    def test_private_paths_are_not_confused_with_public_download_urls(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            file = root / "guide.md"
            file.write_text("https://github.com/example/storage/releases/download/v1/model.pth\n")
            self.assertEqual(checks.check_private_paths(root, [file]), [])
            # Synthetic fixtures, never an actual deployment address or user path.
            examples = ["/" + "storage/private/run", "/" + "mnt/data/task/example/run",
                        ".".join(map(str, [10, 0, 0, 1]))]
            for example in examples:
                file.write_text(example)
                self.assertTrue(checks.check_private_paths(root, [file]), example)

    def test_container_home_exception_does_not_hide_other_home_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            file = root / next(iter(checks.CONTAINER_HOME_FILES))
            file.parent.mkdir(parents=True)
            file.write_text("/" + "home/model-server/tmp\n")
            self.assertFalse(checks.check_private_paths(root, [file]))
            file.write_text(file.read_text() + "/" + "home/private-user/source\n")
            self.assertTrue(checks.check_private_paths(root, [file]))

    def test_export_refuses_existing_destination(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileExistsError):
                release.export_release(ROOT, Path(directory))

    def test_occupancy_data_integration_is_exported_without_external_source(self):
        for name in ("data_tools/occupancy/cli.py", "data_tools/occupancy/README.md",
                     "data_tools/occupancy/source_manifest.json", "data_tools/occupancy/requirements.txt"):
            self.assertTrue(release.selected(name))
        self.assertFalse(release.selected("V2X-Real/tools/vehicle_occ_run_pipeline.py"))
        self.assertFalse(release.selected("dataset_build/Makefile"))

    def test_release_manifest_detects_tampering_and_extra_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            file = root / "model.py"
            file.write_text("pass\n")
            record = {"path": file.name, "sha256": release.hashlib.sha256(file.read_bytes()).hexdigest()}
            (root / release.MANIFEST).write_text(json.dumps({"files": [record]}))
            with patch.object(release, "run_checks", return_value=([file], [])):
                self.assertEqual(release.verify_release(root)["status"], "passed")
                file.write_text("changed\n")
                with self.assertRaisesRegex(ValueError, "checksum"):
                    release.verify_release(root)
                file.write_text("pass\n")
                (root / "private.json").write_text("{}")
                with self.assertRaisesRegex(ValueError, "file set"):
                    release.verify_release(root)

    def test_launchers_fail_before_docker_when_unconfigured(self):
        for launcher, role in (("launch_diffusiondrive_formal.sh", "gt"),
                               ("launch_diffusiondrive_formal_parallel.sh", "gt_long"),
                               ("launch_diffusiondrive_benchmark_arm.sh", "gt_only"),
                               ("launch_diffusiondrive_benchmark.sh", "")):
            env = {key: value for key, value in os.environ.items() if not key.startswith("DD_")}
            result = subprocess.run(["bash", str(ROOT / "scripts" / launcher), role],
                                    env=env, text=True, capture_output=True, timeout=5)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("DD_ROOT", result.stderr)

    def test_hub_detects_itself_without_a_hardcoded_address(self):
        program = monitor.make_hub_program(["192.0.2.10", "192.0.2.11"], 36000, 1)
        result = subprocess.CompletedProcess([], 0, "{}", "")
        with patch("subprocess.check_output", return_value="192.0.2.10 "), \
                patch("subprocess.run", return_value=result) as run, \
                contextlib.redirect_stdout(io.StringIO()):
            exec(compile(program, "<hub-probe>", "exec"), {})
        self.assertEqual(run.call_args_list[0].args[0], ["python3", "-u", "-"])
        self.assertEqual(run.call_args_list[1].args[0][0], "ssh")


if __name__ == "__main__":
    unittest.main()
