"""Stage isolation, contract checking and no-clobber reuse without GPU work."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_virtual_rgb_dataset as builder


class VirtualRgbStageTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.config = {"work_root": str(self.root / "work"), "source_root": str(self.root / "source"),
                       "model_source": "/model", "rasterizer_path": "/rasterizer", "checkpoint": "/checkpoint-12000",
                       "prompt": builder.PROMPT, "max_attempts": 2}
        self.scene = {"scene_token": "scene0", "scene_name": "name0", "sample_tokens": [f"frame{i}" for i in range(81)],
                      "sample_data_tokens": {camera: [f"{camera}{i}" for i in range(81)] for camera in builder.CAMERA_NAMES}}
        self.run = self.root / "condition_run"
        self.directory = self.run / "scene000/conditions"
        self.directory.mkdir(parents=True)
        self.manifest = {"schema_version": 1, "status": "complete", "source_root": self.config["source_root"],
                         "prompt": builder.PROMPT, "condition_profile": "training_1280", "condition_resolution": [1280, 704],
                         "camera_names": list(builder.CAMERA_NAMES), "fps": 10, "frames_per_video": 81,
                         "occ_geometry": {"resolution": [0.1, 0.1, 0.1]}, "source_files": [],
                         "scenes": [dict(self.scene, condition_dir="scene000/conditions")]}
        builder.write_json(self.run / "condition_manifest.json", self.manifest)
        builder.write_json(self.directory.parent / "condition_receipt.json", {"videos": []})
        builder.write_json(self.directory / builder.META_NAME, [{}])
        self.scene_root = Path(self.config["work_root"]) / "scenes/scene0"
        builder.write_json(self.scene_root / "condition_completed.json", {"path": str(self.run)})

    def entry(self):
        return {"scene_token": "scene0", "frame_tokens": self.scene["sample_tokens"],
                "sample_data_tokens": self.scene["sample_data_tokens"], "checkpoint": self.config["checkpoint"],
                "prompt": builder.PROMPT, "seed": 43, "num_inference_steps": 50, "guidance_scale": 5,
                "shift": 5, "prompt_condition": "on", "videos": {camera: "preview.mp4" for camera in builder.CAMERA_NAMES}}

    def test_condition_stage_never_calls_generation(self):
        with patch.object(builder, "verify_run") as verify, patch.object(builder, "generate_scene") as generate:
            path = builder.build_condition(self.config, self.scene, "0", 123)
            generate.assert_not_called()
            verify.assert_called_once_with(self.run)
        self.assertEqual(path, self.directory)

    def test_generation_does_not_render_missing_condition(self):
        (self.scene_root / "condition_completed.json").unlink()
        with patch.object(builder, "build_condition") as render, patch.object(builder, "run_command") as launch:
            with self.assertRaisesRegex(ValueError, "not completed"):
                builder.generate_scene(self.config, self.scene, "0", 123)
            render.assert_not_called()
            launch.assert_not_called()

    def test_condition_rejects_wrong_scene_frames_resolution_prompt_and_voxels(self):
        changes = ({"condition_profile": "native"}, {"condition_resolution": [1920, 1080]}, {"prompt": "other"},
                   {"occ_geometry": {"resolution": [0.2, 0.2, 0.2]}}, {"fps": 2}, {"frames_per_video": 80},
                   {"scenes": [dict(self.manifest["scenes"][0], sample_tokens=list(reversed(self.scene["sample_tokens"])))]})
        for changed in changes:
            builder.write_json(self.run / "condition_manifest.json", dict(self.manifest, **changed))
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                builder.verified_condition(self.config, self.scene, verify_files=False)

    def test_condition_signature_detects_receipt_mutation(self):
        before = builder.condition_signature(self.config, self.scene, verify_files=False)
        builder.write_json(self.directory.parent / "condition_receipt.json", {"videos": [], "changed": True})
        after = builder.condition_signature(self.config, self.scene, verify_files=False)
        self.assertNotEqual(before, after)

    def test_reuse_condition_pointer_from_previous_run_without_rendering(self):
        previous = self.root / "previous"
        builder.write_json(previous / "scenes/scene0/condition_completed.json", {"path": str(self.run)})
        (self.scene_root / "condition_completed.json").unlink()
        config = dict(self.config, reuse_work_roots=[str(previous)])
        with patch.object(builder, "verify_run") as verify, patch.object(builder, "run_command") as launch:
            self.assertEqual(builder.build_condition(config, self.scene, "0", 123), self.directory)
            verify.assert_called_once_with(self.run)
            launch.assert_not_called()
        pointer = json.loads((self.scene_root / "condition_completed.json").read_text())
        self.assertEqual(pointer["reused_from"], str(previous))

    def test_reuse_full_generation_receipt_without_rerunning_diffusion(self):
        previous = self.root / "previous"
        builder.write_json(previous / "scenes/scene0/generation_completed.json", self.entry())
        config = dict(self.config, reuse_work_roots=[str(previous)])
        with patch.object(builder, "verify_run"), patch.object(builder, "verify_native"), \
                patch.object(builder, "run_command") as launch:
            entry = builder.generate_scene(config, self.scene, "0", 123)
            launch.assert_not_called()
        self.assertEqual(entry["reused_from"], str(previous))
        self.assertEqual(entry["condition_dir"], str(self.directory))
        self.assertEqual(entry["condition_files"][-1]["path"], builder.META_NAME)
        self.assertTrue((self.scene_root / "generation_completed.json").is_file())

    def test_interrupted_previous_condition_does_not_block_complete_reuse(self):
        previous = self.root / "interrupted"
        candidate = previous / "scenes/scene0/condition_attempt1"
        fallback = self.root / "complete"
        builder.write_json(fallback / "scenes/scene0/condition_completed.json", {"path": str(self.run)})
        config = dict(self.config, reuse_work_roots=[str(previous), str(fallback)])
        for status in ("preparing", "rendering", "failed"):
            with self.subTest(status=status):
                (self.scene_root / "condition_completed.json").unlink(missing_ok=True)
                builder.write_json(candidate / "condition_manifest.json", {"status": status})
                with patch.object(builder.time, "sleep", side_effect=AssertionError("Stopped work cannot finish")), \
                        patch.object(builder, "verify_run") as verify, patch.object(builder, "run_command") as launch:
                    self.assertEqual(builder.build_condition(config, self.scene, "0", 123), self.directory)
                    verify.assert_called_once_with(self.run)
                    launch.assert_not_called()

    def test_interrupted_previous_condition_is_rendered_in_new_work_root(self):
        previous = self.root / "interrupted"
        candidate = previous / "scenes/scene0/condition_attempt1"
        builder.write_json(candidate / "condition_manifest.json", {"status": "rendering"})
        (self.scene_root / "condition_completed.json").unlink()
        config = dict(self.config, reuse_work_roots=[str(previous)], python=sys.executable, render_source="/render")
        with patch.object(builder.time, "sleep", side_effect=AssertionError("Stopped work cannot finish")), \
                patch.object(builder, "verify_run") as verify, patch.object(builder, "run_command") as launch, \
                patch.object(builder, "verified_condition", return_value=self.directory):
            self.assertEqual(builder.build_condition(config, dict(self.scene, split="train"), "0", 123), self.directory)
            launch.assert_called_once()
            verify.assert_called_once_with(self.scene_root / "condition_attempt1")
        self.assertEqual(json.loads((candidate / "condition_manifest.json").read_text()), {"status": "rendering"})

    def test_generation_resume_rejects_changed_prompt(self):
        builder.write_json(self.scene_root / "generation_completed.json", dict(self.entry(), prompt="other"))
        with patch.object(builder, "verify_run"), patch.object(builder, "run_command") as launch:
            with self.assertRaisesRegex(ValueError, "frozen scene/model/prompt"):
                builder.generate_scene(self.config, self.scene, "0", 123)
            launch.assert_not_called()

    def test_pilot_wrapper_preserves_legacy_order(self):
        events = []
        with patch.object(builder, "build_condition", side_effect=lambda *args: events.append("condition")), \
                patch.object(builder, "generate_scene", side_effect=lambda *args: events.append("generation")):
            builder.build_scene(self.config, self.scene, "0", 123)
        self.assertEqual(events, ["condition", "generation"])

    def test_previous_fleet_worker_lock_blocks_reuse(self):
        import run_virtual_rgb_fleet as fleet

        previous = self.root / "previous"
        prior = dict(self.config, render_source="/render", base_model="/base", model_config="/config")
        builder.write_json(previous / "inputs.json", {"config": prior, "files_sha256": {}})
        config = dict(prior, reuse_work_roots=[str(previous)])
        with fleet.owned_lock(previous / "locks/worker00.lock"):
            with self.assertRaisesRegex(RuntimeError, "fleet is still active"):
                builder.preflight(config)


if __name__ == "__main__":
    unittest.main()
