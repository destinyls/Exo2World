import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "tasks/video_generation/standalone"
sys.path.insert(0, str(SOURCE))
from bundle_utils import contained, digest, split_checkpoint_keys, verify, write_json

spec = importlib.util.spec_from_file_location("standalone_inference", SOURCE / "inference.py")
inference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inference)


class StandaloneTests(unittest.TestCase):
    def test_embedded_lora_is_separate_from_backbone(self):
        backbone, adapters = split_checkpoint_keys([
            "blocks.0.weight", "lora_network.lora_unet_test.alpha", "lora_unrelated.weight"])
        self.assertEqual(backbone, {"blocks.0.weight", "lora_unrelated.weight"})
        self.assertEqual(adapters, {"lora_network.lora_unet_test.alpha": "lora_unet_test.alpha"})

    def test_backbone_only_keys_are_not_silently_removed(self):
        backbone, adapters = split_checkpoint_keys(["patch_embedding.weight", "unexpected.weight"])
        self.assertEqual(backbone, {"patch_embedding.weight", "unexpected.weight"})
        self.assertEqual(adapters, {})

    def test_paths_cannot_escape(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for bad in ("../weights", "/tmp/weights"):
                with self.assertRaises(ValueError):
                    contained(root, bad)
            (root / "link").symlink_to("/tmp")
            with self.assertRaises(ValueError):
                contained(root, "link/weights")

    def test_corruption_fails_before_importing_model(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "weights").write_bytes(b"test")
            record = {"path": "weights", "bytes": 4, "sha256": digest(root / "weights")}
            write_json(root / "manifest.json", {"status": "complete", "schema_version": 1, "files": [record]})
            (root / "weights").write_bytes(b"fail")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                verify(root)

    def test_incomplete_manifest_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write_json(root / "manifest.json", {"schema_version": 1, "status": "building", "files": []})
            with self.assertRaisesRegex(ValueError, "not complete"):
                verify(root)

    def test_command_uses_only_bundle_model_paths(self):
        defaults = dict(camera_names=["CAM_FRONT", "CAM_RIGHT", "CAM_BACK", "CAM_LEFT"],
                        video_length=81, height=704, width=1280, fps=10, num_inference_steps=50,
                        guidance_scale=5, shift=5, seed=43, dtype="bf16", gpu_memory_mode="model_cpu_offload")
        argv = inference.command(Path("/bundle"), Path("/input"), Path("/input/meta.json"),
                                 Path("/output"), defaults, 0)
        for flag in ("--base_model_path", "--transformer_path"):
            self.assertEqual(argv[argv.index(flag) + 1], "/bundle")
        self.assertEqual(argv[argv.index("--lora_path") + 1], "/bundle/lora.safetensors")
        self.assertEqual(argv[argv.index("--num_inference_steps") + 1], "50")

    def test_write_json_round_trip(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "record.json"
            write_json(path, {"ok": True})
            self.assertEqual(json.loads(path.read_text()), {"ok": True})


if __name__ == "__main__":
    unittest.main()
