import json
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from typing import List
from unittest import mock

import numpy as np


REFINE_OCC005_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REFINE_OCC005_DIR))

import build_videos_train_occ005 as builder
import pipeline_state

try:
    import render_scene_occ_sequence_gaussian as renderer
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    renderer = None


class DynamicPipelineIntegrationTest(unittest.TestCase):
    def _write_valid_snapshot(self, dynamic_root: Path, token: str) -> None:
        tiles_dir = dynamic_root / "dynamic_snapshots" / token / "tiles"
        tiles_dir.mkdir(parents=True)
        np.savez_compressed(
            tiles_dir / "tile_0000_0000_0000.npz",
            grid_xyz=np.zeros((1, 3), dtype=np.int32),
            grid_keys=np.zeros(1, dtype=np.int64),
            class_votes=np.ones((1, 1), dtype=np.uint16),
            coverage_votes=np.ones(1, dtype=np.uint16),
            valid_votes=np.ones(1, dtype=np.uint16),
            dynamic_votes=np.ones(1, dtype=np.uint16),
            valid_vote_ratio=np.ones(1, dtype=np.float16),
            semantic=np.ones(1, dtype=np.uint8),
            source_type=np.ones(1, dtype=np.uint8),
            top_track_id_hash=np.ones(1, dtype=np.uint64),
        )
        (tiles_dir.parent / "metadata.json").write_text(
            json.dumps({"sample_token": token, "tile_count": 1, "kept_voxel_count": 1}),
            encoding="utf-8",
        )

    def _builder_args(self) -> Namespace:
        return Namespace(
            dataset_path=Path("/dataset"),
            eval_mode="train",
            fine_res=0.05,
            tile_size=(10.0, 10.0, 4.0),
            dynamic_min_valid_vote_ratio=0.4,
            force_rebuild=False,
            reuse_existing_stages=False,
        )

    def _scene(self, root: Path) -> pipeline_state.SceneInputs:
        return pipeline_state.SceneInputs(
            scene_index=7,
            keyframe_tokens=("token-a",),
            static_dir=root / "static",
            track_dir=root / "tracks",
            dynamic_dir=root / "dynamic",
            render_dir=root / "render",
        )

    def test_dynamic_command_enables_snapshot_resume(self) -> None:
        args = self._builder_args()
        scene = self._scene(Path("/work"))

        command = builder.dynamic_command(args, {}, scene, Path("/work/tracks.json"))

        self.assertIn("--resume", command)

    def test_config_matched_partial_dynamic_stage_is_preserved_for_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            scene = self._scene(root)
            expected_config = {"stage": "dynamic", "scene_index": scene.scene_index}
            scene.dynamic_dir.mkdir(parents=True)
            (scene.dynamic_dir / "partial-marker").write_text("keep", encoding="utf-8")
            (scene.dynamic_dir / "metadata.json").write_text(
                json.dumps(
                    {
                        "cache_schema": {
                            "name": "dynamic_occ_track_fusion",
                            "version": pipeline_state.DYNAMIC_OCC_CACHE_SCHEMA_VERSION,
                            "required_tile_fields": list(pipeline_state.REQUIRED_DYNAMIC_TILE_FIELDS),
                        },
                        "target_tokens": list(scene.keyframe_tokens),
                        "world_grid": {"origin": [0, 0, 0], "shape": [1, 1, 1]},
                    }
                ),
                encoding="utf-8",
            )
            pipeline_state.write_stage_config(scene.dynamic_dir, expected_config)
            seen_commands: List[List[str]] = []

            def fail_after_recording(command: List[str], log_path: Path) -> int:
                seen_commands.append(command)
                log_path.parent.mkdir(parents=True, exist_ok=True)
                log_path.write_text("fusion failed", encoding="utf-8")
                return 1

            with mock.patch.object(builder, "run_command", side_effect=fail_after_recording):
                with self.assertRaisesRegex(RuntimeError, "Dynamic fusion failed"):
                    builder.maybe_run_dynamic(
                        self._builder_args(),
                        {},
                        scene,
                        root / "logs",
                        expected_config,
                    )

            self.assertTrue((scene.dynamic_dir / "partial-marker").exists())
            self.assertTrue(pipeline_state.stage_config_matches(scene.dynamic_dir, expected_config))
            self.assertEqual(seen_commands[0].count("--resume"), 1)

    def test_render_preflight_rejects_first_missing_dynamic_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dynamic_root = Path(tmpdir) / "dynamic"
            snapshot_dir = dynamic_root / "dynamic_snapshots" / "token-a"
            if renderer is not None:
                with self.assertRaisesRegex(RuntimeError, "token-a.*missing snapshot metadata"):
                    renderer.validate_dynamic_snapshots(str(dynamic_root), ("token-a", "token-b"))
            else:
                error = pipeline_state.validate_snapshot_tiles(
                    snapshot_dir,
                    expected_token="token-a",
                    required_fields=pipeline_state.REQUIRED_DYNAMIC_TILE_FIELDS,
                )
                self.assertIn("missing snapshot metadata", error or "")

    def test_render_preflight_rejects_running_cache_with_valid_snapshots(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dynamic_root = Path(tmpdir) / "dynamic"
            self._write_valid_snapshot(dynamic_root, "token-a")
            (dynamic_root / "metadata.json").write_text(
                json.dumps(
                    {
                        "cache_schema": {
                            "name": "dynamic_occ_track_fusion",
                            "version": pipeline_state.DYNAMIC_OCC_CACHE_SCHEMA_VERSION,
                            "required_tile_fields": list(pipeline_state.REQUIRED_DYNAMIC_TILE_FIELDS),
                        },
                        "status": "running",
                        "target_tokens": ["token-a"],
                        "world_grid": {"origin": [0, 0, 0], "shape": [1, 1, 1]},
                    }
                ),
                encoding="utf-8",
            )

            if renderer is not None:
                with self.assertRaisesRegex(RuntimeError, "status must be 'complete'"):
                    renderer.validate_dynamic_snapshots(str(dynamic_root), ("token-a",))
            else:
                error = pipeline_state.validate_dynamic_cache_preflight(dynamic_root, ("token-a",))
                self.assertIn("status must be 'complete'", error or "")

    def test_tile_map_excludes_non_tile_npz_artifacts(self) -> None:
        if renderer is None:
            source = (REFINE_OCC005_DIR / "render_scene_occ_sequence_gaussian.py").read_text(encoding="utf-8")
            self.assertIn('os.path.join(snapshot_dir, "tiles", "tile_*.npz")', source)
            return
        with tempfile.TemporaryDirectory() as tmpdir:
            tiles_dir = Path(tmpdir) / "snapshot" / "tiles"
            tiles_dir.mkdir(parents=True)
            (tiles_dir / "tile_0000_0000_0000.npz").write_bytes(b"tile")
            (tiles_dir / "metadata.npz").write_bytes(b"metadata")
            (tiles_dir / "scratch.npz").write_bytes(b"scratch")

            tiles = renderer.tile_map(str(tiles_dir.parent))

            self.assertEqual(set(tiles), {"tile_0000_0000_0000.npz"})


if __name__ == "__main__":
    unittest.main()
