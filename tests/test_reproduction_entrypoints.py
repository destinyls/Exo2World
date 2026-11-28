"""Portable reproduction entrypoints must stay safe without a GPU or assets."""
import ast
import copy
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ReproductionTests(unittest.TestCase):
    def test_new_smoke_help_needs_no_gpu(self):
        for path in ("tasks/planning/diffusiondrive/smoke.py",
                     "tasks/video_generation/occ_render/smoke.py",
                     "scripts/reproduction/check_env.py",
                     "scripts/reproduction/vendor_bridge.py",
                     "scripts/reproduction/fetch_assets.py"):
            result = subprocess.run([sys.executable, str(ROOT / path), "--help"],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_existing_environment_is_never_modified(self):
        with tempfile.TemporaryDirectory() as folder:
            marker = Path(folder) / "marker"
            marker.write_text("preserve")
            result = subprocess.run(["bash", str(ROOT / "scripts/reproduction/setup_env.sh"),
                                     "planning", folder, "vendor"], capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(marker.read_text(), "preserve")

    def test_existing_asset_directory_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            result = subprocess.run([sys.executable, str(ROOT / "scripts/reproduction/fetch_assets.py"),
                                     "--task", "anchors", "--output", folder], capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_public_urls_and_download_receipt(self):
        fetch = load_module("fetch_assets", "scripts/reproduction/fetch_assets.py")
        self.assertEqual(len(fetch.ANCHORS), 4)
        self.assertTrue(all(url.startswith("https://") for url in fetch.ASSETS.values()))

        class Response:
            def __enter__(self):
                self.blocks = [b"known test content", b""]
                return self

            def __exit__(self, *_):
                return False

            def geturl(self):
                return "https://example.org/model"

            def read(self, _):
                return self.blocks.pop(0)

        with tempfile.TemporaryDirectory() as folder, patch.object(fetch, "urlopen", return_value=Response()):
            target = Path(folder) / "weights.pth"
            receipt = fetch.download("https://example.org/model", target)
            self.assertEqual(receipt["bytes"], len(target.read_bytes()))
            self.assertEqual(len(receipt["sha256"]), 64)
            json.dumps(receipt)
            self.assertFalse(target.with_suffix(".pth.partial").exists())
            with self.assertRaises(ValueError):
                fetch.download("http://example.org/model", Path(folder) / "bad")

    def test_planning_anchor_paths_are_explicit(self):
        smoke = load_module("planning_smoke", "tasks/planning/diffusiondrive/smoke.py")
        source = {"anchor": "data/kmeans/kmeans_det_900.npy", "nested": ["unchanged"]}
        result = smoke.replace_anchors(source, Path("/assets/kmeans"))
        self.assertEqual(result["anchor"], "/assets/kmeans/kmeans_det_900.npy")
        self.assertEqual(source["anchor"], "data/kmeans/kmeans_det_900.npy")
        self.assertEqual(result["nested"], ["unchanged"])

    def test_single_device_batch_preserves_cpu_metadata_and_structure(self):
        smoke = load_module("planning_batch", "tasks/planning/diffusiondrive/smoke.py")

        class Tensor:
            def to(self, device):
                return ("moved", device)

        class Container:
            def __init__(self, data, cpu_only=False):
                self.data, self.cpu_only = data, cpu_only

        metadata = [{"token": "sample", "pose": Tensor()}]
        fake_modules = {"torch": SimpleNamespace(is_tensor=lambda x: isinstance(x, Tensor)),
                        "mmcv.parallel": SimpleNamespace(DataContainer=Container)}
        with patch.dict(sys.modules, fake_modules):
            result = smoke.single_device_batch({
                "img": Container([Tensor()]), "targets": Container([[Tensor()]]),
                "metas": Container([metadata], cpu_only=True),
                "augmentation": (Tensor(),)}, "cuda:0")
            self.assertEqual(result["img"], ("moved", "cuda:0"))
            self.assertEqual(result["targets"], [("moved", "cuda:0")])
            self.assertIs(result["metas"], metadata)
            self.assertIsInstance(result["augmentation"], tuple)
            with self.assertRaises(ValueError):
                smoke.single_device_batch(Container([Tensor(), Tensor()]), "cuda:0")

    def test_vendor_bridge_isolates_and_normalizes_metadata(self):
        bridge = load_module("vendor_bridge", "scripts/reproduction/vendor_bridge.py")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            system = root / "system"
            system.mkdir()
            (system / "torch").mkdir()
            meta = system / "torch-1.0+vendor.build.dist-info"
            meta.mkdir()
            (meta / "METADATA").write_text("Name: torch\nVersion: 1.0+vendor\n")
            env = root / "new-env"
            target = env / "site-packages"
            target.mkdir(parents=True)
            distribution = SimpleNamespace(version="1.0+vendor", files=[
                Path("torch/__init__.py"), Path(meta.name) / "METADATA", Path("../../../bin/torchrun")],
                locate_file=lambda rel: system / rel)
            with patch.object(bridge.metadata, "distribution", return_value=distribution), \
                 patch.object(bridge.subprocess, "check_output", return_value=str(target) + "\n"):
                result = bridge.bridge(env, ("torch",))
            self.assertEqual(result["torch"]["version"], "1.0+vendor")
            self.assertTrue((target / "torch-1.0+vendor.dist-info").is_symlink())
            self.assertEqual((target / "torch").resolve(), (system / "torch").resolve())
            self.assertEqual(len(list(target.iterdir())), 2)

    def test_video_resume_evidence_uses_actual_training_log_format(self):
        smoke = load_module("video_smoke", "tasks/video_generation/occ_render/smoke.py")
        rows = smoke.train_updates("progress: [TRAIN_STEP] step=2 local_step_loss=0.2 "
                                   "global_avg_loss=0.25 prompt_empty_ratio=0 prompt_preview='a street'\n")
        self.assertEqual(rows, [dict(step=2, loss=.25, prompt_empty_ratio=0.)])
        with self.assertRaises(RuntimeError):
            smoke.train_updates("[TRAIN_STEP] step=2 global_avg_loss=nan prompt_empty_ratio=0\n")

    def test_decord_fix_changes_only_known_private_metadata(self):
        fix = load_module("repair_decord", "scripts/reproduction/repair_decord_metadata.py")
        with tempfile.TemporaryDirectory() as folder:
            env = Path(folder)
            meta = env / "decord-0.6.0.dist-info"
            meta.mkdir()
            wheel_rel = Path(meta.name) / "WHEEL"
            (meta / "WHEEL").write_text(f"Wheel-Version: 1.0\n{fix.OLD}\n")
            (meta / "RECORD").write_text(f"{wheel_rel},,\n")
            ffi = env / "decord/_ffi/base.py"
            ffi.parent.mkdir(parents=True)
            ffi.write_text("library = ctypes.CDLL(path)\n")
            distribution = SimpleNamespace(version="0.6.0", files=[wheel_rel],
                locate_file=lambda p: env / p, read_text=lambda p: (meta / p).read_text())
            with patch.object(fix.metadata, "distribution", return_value=distribution), \
                 patch.object(fix.platform, "system", return_value="Linux"), \
                 patch.object(fix.platform, "machine", return_value="x86_64"), \
                 patch.object(sys, "prefix", str(env)):
                fix.repair()
                fix.repair()  # Idempotent; preserve the original receipt.
            self.assertIn(fix.NEW, (meta / "WHEEL").read_text())
            self.assertIn("sha256=", (meta / "RECORD").read_text())
            receipt = json.loads((env / "decord-metadata-repair.json").read_text())
            self.assertIn(fix.OLD, receipt["original_wheel"])
            self.assertFalse(receipt["binary_changed"])
            self.assertEqual(ffi.read_text(), "library = ctypes.CDLL(path)\n")

    def test_vendor_flash_library_is_explicitly_optional(self):
        bridge = load_module("vendor_bridge_optional", "scripts/reproduction/vendor_bridge.py")
        with tempfile.TemporaryDirectory() as folder:
            env = Path(folder)
            target = env / "site-packages"
            target.mkdir()
            with patch.object(bridge.metadata, "distribution", side_effect=bridge.metadata.PackageNotFoundError), \
                 patch.object(bridge.subprocess, "check_output", return_value=str(target) + "\n"):
                result = bridge.bridge(env, ("flash_attn",))
            self.assertEqual(result, {"flash_attn": {"available": False}})
            self.assertEqual(list(target.iterdir()), [])

    def test_video_epoch_guard_stops_exactly_at_budget(self):
        path = ROOT / "tasks/video_generation/occ_render/scripts/wan2.2_fun/train_control.py"
        tree = ast.parse(path.read_text())
        loop = next(n for n in ast.walk(tree) if isinstance(n, ast.For)
                    and isinstance(n.target, ast.Name) and n.target.id == "epoch")
        guard = loop.body[0]
        self.assertIsInstance(guard, ast.If)
        self.assertEqual(ast.unparse(guard.test), "global_step >= args.max_train_steps")
        probe = ast.parse("""
def run(global_step, args):
    for epoch in range(4):
        pass
        for batch in range(3):
            global_step += 1
            if global_step >= args.max_train_steps:
                break
    return global_step
""")
        probe.body[0].body[0].body[0] = copy.deepcopy(guard)
        namespace = {}
        exec(compile(ast.fix_missing_locations(probe), "budget_regression", "exec"), namespace)
        for start in (0, 1, 2):
            self.assertEqual(namespace["run"](start, SimpleNamespace(max_train_steps=2)), 2)


if __name__ == "__main__":
    unittest.main()
