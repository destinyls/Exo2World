import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Optional
from unittest import mock

import numpy as np

REFINE_OCC005_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REFINE_OCC005_DIR))

import pipeline_state
import dynamic_occ_track_fusion as dynamic_fusion


class SnapshotFixture:
    def _write_snapshot(
        self,
        root: Path,
        token: str,
        voxel_count: int,
        metadata_voxel_count: Optional[int] = None,
        omit_field: Optional[str] = None,
    ) -> Path:
        snapshot_dir = root / token
        tiles_dir = snapshot_dir / "tiles"
        tiles_dir.mkdir(parents=True)
        if voxel_count:
            fields = {
                "grid_xyz": np.arange(voxel_count * 3, dtype=np.int32).reshape(voxel_count, 3),
                "grid_keys": np.arange(voxel_count, dtype=np.int64),
                "class_votes": np.ones((3, voxel_count), dtype=np.uint16),
                "coverage_votes": np.ones(voxel_count, dtype=np.uint16),
                "valid_votes": np.ones(voxel_count, dtype=np.uint16),
                "dynamic_votes": np.ones(voxel_count, dtype=np.uint16),
                "valid_vote_ratio": np.ones(voxel_count, dtype=np.float16),
                "semantic": np.ones(voxel_count, dtype=np.uint8),
                "source_type": np.full(voxel_count, 2, dtype=np.uint8),
                "top_track_id_hash": np.ones(voxel_count, dtype=np.uint64),
            }
            if omit_field:
                fields.pop(omit_field)
            np.savez_compressed(tiles_dir / "tile_0000_0000_0000.npz", **fields)
        with (snapshot_dir / "metadata.json").open("w", encoding="utf-8") as handle:
            json.dump(
                {
                    "sample_token": token,
                    "tile_count": int(voxel_count > 0),
                    "kept_voxel_count": voxel_count if metadata_voxel_count is None else metadata_voxel_count,
                },
                handle,
            )
        return snapshot_dir


class SnapshotValidationTest(SnapshotFixture, unittest.TestCase):
    def _validate(self, snapshot_dir: Path, token: str) -> Optional[str]:
        self.assertTrue(
            hasattr(pipeline_state, "validate_snapshot_tiles"),
            "snapshot validation must expose concrete errors",
        )
        return pipeline_state.validate_snapshot_tiles(
            snapshot_dir,
            expected_token=token,
            required_fields=pipeline_state.REQUIRED_DYNAMIC_TILE_FIELDS,
        )

    def test_valid_snapshot_passes_strict_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            snapshot_dir = self._write_snapshot(Path(tmpdir), "token-a", voxel_count=2)

            self.assertIsNone(self._validate(snapshot_dir, "token-a"))

    def test_empty_snapshot_is_valid_only_with_zero_tiles_and_voxels(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            snapshot_dir = self._write_snapshot(Path(tmpdir), "token-empty", voxel_count=0)

            self.assertIsNone(self._validate(snapshot_dir, "token-empty"))

    def test_missing_required_tile_field_returns_concrete_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            snapshot_dir = self._write_snapshot(
                Path(tmpdir),
                "token-missing-field",
                voxel_count=2,
                omit_field="semantic",
            )

            error = self._validate(snapshot_dir, "token-missing-field")

            self.assertIn("missing required field 'semantic'", error or "")

    def test_metadata_voxel_count_must_match_tile_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            snapshot_dir = self._write_snapshot(
                Path(tmpdir),
                "token-row-mismatch",
                voxel_count=1,
                metadata_voxel_count=2,
            )

            error = self._validate(snapshot_dir, "token-row-mismatch")

            self.assertIn("voxel-count mismatch", error or "")

    def test_class_votes_must_have_a_class_axis_and_row_axis(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            snapshot_dir = self._write_snapshot(Path(tmpdir), "token-invalid-votes", voxel_count=2)
            tile_path = snapshot_dir / "tiles" / "tile_0000_0000_0000.npz"
            with np.load(tile_path) as data:
                fields = {field: data[field] for field in data.files}
            fields["class_votes"] = np.ones(2, dtype=np.uint16)
            np.savez_compressed(tile_path, **fields)

            error = self._validate(snapshot_dir, "token-invalid-votes")

            self.assertIn("invalid class_votes shape", error or "")

    def test_zero_byte_tile_returns_a_concrete_corruption_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            snapshot_dir = self._write_snapshot(Path(tmpdir), "token-corrupt", voxel_count=2)
            tile_path = snapshot_dir / "tiles" / "tile_0000_0000_0000.npz"
            tile_path.write_bytes(b"")

            error = self._validate(snapshot_dir, "token-corrupt")

            self.assertIn("corrupt tile", error or "")


class DynamicResumeTest(SnapshotFixture, unittest.TestCase):
    def _run_config(self) -> dict:
        return {
            "source_paths": {"keyframe_tracks_json": "/data/tracks.json", "occ_base_path": "/data/occ"},
            "geometry": {"coarse_shape": [200, 200, 16], "fine_res": 0.05},
            "fusion": {"min_valid_vote_ratio": 0.2, "dynamic_label_gate": "any_dynamic"},
            "world_grid": {"origin": [-1.0, -1.0, -1.0], "shape": [40, 40, 20]},
            "tile_size": [20.0, 20.0, 8.0],
            "target_tokens": ["token-a", "token-b"],
        }

    def _write_stage_metadata(self, save_dir: Path, run_config: dict) -> None:
        save_dir.mkdir(parents=True, exist_ok=True)
        with (save_dir / "metadata.json").open("w", encoding="utf-8") as handle:
            json.dump(
                {
                    "run_config_hash": pipeline_state.config_hash(run_config),
                    "run_config": run_config,
                    "status": "running",
                    "completed_tokens": [],
                    "pending_tokens": run_config["target_tokens"],
                },
                handle,
            )

    def _sparse_result(self, voxel_count: int) -> dict:
        return {
            "grid_xyz": np.arange(voxel_count * 3, dtype=np.int32).reshape(voxel_count, 3),
            "grid_keys": np.arange(voxel_count, dtype=np.int64),
            "class_votes": np.ones((3, voxel_count), dtype=np.uint16),
            "coverage_votes": np.ones(voxel_count, dtype=np.uint16),
            "valid_votes": np.ones(voxel_count, dtype=np.uint16),
            "dynamic_votes": np.ones(voxel_count, dtype=np.uint16),
            "valid_vote_ratio": np.ones(voxel_count, dtype=np.float16),
            "semantic": np.ones(voxel_count, dtype=np.uint8),
            "source_type": np.full(voxel_count, 2, dtype=np.uint8),
            "top_track_id_hash": np.ones(voxel_count, dtype=np.uint64),
        }

    def test_resume_skips_only_strictly_valid_snapshots(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            save_dir = Path(tmpdir) / "dynamic"
            run_config = self._run_config()
            self._write_stage_metadata(save_dir, run_config)
            self._write_snapshot(save_dir / "dynamic_snapshots", "token-a", voxel_count=2)

            completed, pending = dynamic_fusion.plan_snapshot_resume(
                save_dir,
                run_config["target_tokens"],
                run_config,
                resume=True,
            )

            self.assertEqual(completed, ("token-a",))
            self.assertEqual(pending, ("token-b",))

    def test_no_resume_removes_only_requested_snapshot_artifacts_before_metadata_rewrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            save_dir = Path(tmpdir) / "dynamic"
            run_config = self._run_config()
            self._write_stage_metadata(save_dir, run_config)
            metadata_path = save_dir / "metadata.json"
            old_metadata = metadata_path.read_text(encoding="utf-8")
            snapshot_root = save_dir / "dynamic_snapshots"
            self._write_snapshot(snapshot_root, "token-a", voxel_count=2)
            (snapshot_root / "token-a.previous-crashed").mkdir()
            (snapshot_root / ".token-a.tmp-crashed").mkdir()
            (snapshot_root / ".token-a.recovery-crashed").mkdir()
            self._write_snapshot(snapshot_root, "token-b", voxel_count=2)
            (snapshot_root / "token-b.previous-crashed").mkdir()
            (snapshot_root / ".token-b.tmp-crashed").mkdir()
            (snapshot_root / ".token-b.recovery-crashed").mkdir()

            completed, pending = dynamic_fusion.plan_snapshot_resume(
                save_dir,
                ("token-a",),
                run_config,
                resume=False,
            )

            self.assertEqual(completed, ())
            self.assertEqual(pending, ("token-a",))
            self.assertFalse((snapshot_root / "token-a").exists())
            self.assertFalse(list(snapshot_root.glob("token-a.previous-*")))
            self.assertFalse(list(snapshot_root.glob(".token-a.tmp-*")))
            self.assertFalse(list(snapshot_root.glob(".token-a.recovery-*")))
            self.assertTrue((snapshot_root / "token-b").is_dir())
            self.assertTrue(list(snapshot_root.glob("token-b.previous-*")))
            self.assertTrue(list(snapshot_root.glob(".token-b.tmp-*")))
            self.assertTrue(list(snapshot_root.glob(".token-b.recovery-*")))
            self.assertEqual(metadata_path.read_text(encoding="utf-8"), old_metadata)

    def test_partial_snapshot_is_scheduled_and_replaced_atomically(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            save_dir = Path(tmpdir) / "dynamic"
            run_config = self._run_config()
            self._write_stage_metadata(save_dir, run_config)
            partial_dir = self._write_snapshot(
                save_dir / "dynamic_snapshots",
                "token-b",
                voxel_count=1,
                metadata_voxel_count=2,
            )

            _, pending = dynamic_fusion.plan_snapshot_resume(
                save_dir,
                run_config["target_tokens"],
                run_config,
                resume=True,
            )
            dynamic_fusion.write_snapshot_atomically(
                save_dir / "dynamic_snapshots",
                "token-b",
                self._sparse_result(2),
                global_shape=(40, 40, 20),
                fine_res=0.05,
                tile_size=(20.0, 20.0, 8.0),
            )

            self.assertEqual(pending, ("token-a", "token-b"))
            self.assertIsNone(
                pipeline_state.validate_snapshot_tiles(
                    partial_dir,
                    expected_token="token-b",
                    required_fields=pipeline_state.REQUIRED_DYNAMIC_TILE_FIELDS,
                )
            )

    def test_failed_second_replace_restores_the_previous_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            snapshot_root = Path(tmpdir) / "dynamic_snapshots"
            previous_snapshot = self._write_snapshot(snapshot_root, "token-a", voxel_count=1)
            real_replace = os.replace

            def fail_publish(source: os.PathLike[str] | str, destination: os.PathLike[str] | str) -> None:
                if Path(destination) == snapshot_root / "token-a" and Path(source).name.startswith(".token-a.tmp-"):
                    raise OSError("injected publish failure")
                real_replace(source, destination)

            with mock.patch.object(dynamic_fusion.os, "replace", side_effect=fail_publish):
                with self.assertRaisesRegex(OSError, "injected publish failure"):
                    dynamic_fusion.write_snapshot_atomically(
                        snapshot_root,
                        "token-a",
                        self._sparse_result(2),
                        global_shape=(40, 40, 20),
                        fine_res=0.05,
                        tile_size=(20.0, 20.0, 8.0),
                    )

            self.assertIsNone(
                pipeline_state.validate_snapshot_tiles(
                    previous_snapshot,
                    expected_token="token-a",
                    required_fields=pipeline_state.REQUIRED_DYNAMIC_TILE_FIELDS,
                )
            )
            self.assertFalse(list(snapshot_root.glob("token-a.previous-*")))
            self.assertFalse(list(snapshot_root.glob(".token-a.tmp-*")))

    def test_resume_recovers_a_valid_previous_snapshot_after_interruption(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            save_dir = Path(tmpdir) / "dynamic"
            run_config = self._run_config()
            self._write_stage_metadata(save_dir, run_config)
            snapshot_root = save_dir / "dynamic_snapshots"
            snapshot_dir = self._write_snapshot(snapshot_root, "token-a", voxel_count=2)
            previous_dir = snapshot_root / "token-a.previous-killed"
            os.replace(snapshot_dir, previous_dir)
            (snapshot_root / ".token-a.tmp-killed").mkdir()

            completed, pending = dynamic_fusion.plan_snapshot_resume(
                save_dir,
                run_config["target_tokens"],
                run_config,
                resume=True,
            )

            self.assertEqual(completed, ("token-a",))
            self.assertEqual(pending, ("token-b",))
            self.assertIsNone(
                pipeline_state.validate_snapshot_tiles(
                    snapshot_root / "token-a",
                    expected_token="token-a",
                    required_fields=pipeline_state.REQUIRED_DYNAMIC_TILE_FIELDS,
                )
            )
            self.assertFalse(previous_dir.exists())
            self.assertFalse(list(snapshot_root.glob(".token-a.tmp-*")))

    def test_incompatible_resume_metadata_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            save_dir = Path(tmpdir) / "dynamic"
            run_config = self._run_config()
            self._write_stage_metadata(save_dir, run_config)
            incompatible_config = {**run_config, "tile_size": [10.0, 10.0, 8.0]}

            with self.assertRaisesRegex(ValueError, "run-config hash mismatch"):
                dynamic_fusion.plan_snapshot_resume(
                    save_dir,
                    incompatible_config["target_tokens"],
                    incompatible_config,
                    resume=True,
                )

    def test_resume_flags_select_requested_mode(self) -> None:
        with mock.patch.object(sys, "argv", ["dynamic_occ_track_fusion.py", "--no_resume"]):
            self.assertFalse(dynamic_fusion.parse_args().resume)
        with mock.patch.object(sys, "argv", ["dynamic_occ_track_fusion.py", "--resume"]):
            self.assertTrue(dynamic_fusion.parse_args().resume)

    def test_record_completed_snapshot_updates_only_the_new_token(self) -> None:
        completed = ("token-a",)
        pending = ("token-b", "token-c")

        next_completed, next_pending = dynamic_fusion.record_completed_snapshot(
            completed,
            pending,
            "token-b",
        )

        self.assertEqual(next_completed, ("token-a", "token-b"))
        self.assertEqual(next_pending, ("token-c",))


class DynamicStageReadinessTest(SnapshotFixture, unittest.TestCase):
    def _write_dynamic_metadata(self, dynamic_dir: Path, tokens: tuple[str, ...], status: Optional[str]) -> None:
        metadata = {
            "cache_schema": {
                "name": "dynamic_occ_track_fusion",
                "version": pipeline_state.DYNAMIC_OCC_CACHE_SCHEMA_VERSION,
                "required_tile_fields": list(pipeline_state.REQUIRED_DYNAMIC_TILE_FIELDS),
            },
            "target_tokens": list(tokens),
            "world_grid": {"origin": [-1.0, -1.0, -1.0], "shape": [40, 40, 20]},
        }
        if status is not None:
            metadata["status"] = status
        dynamic_dir.mkdir(parents=True, exist_ok=True)
        with (dynamic_dir / "metadata.json").open("w", encoding="utf-8") as handle:
            json.dump(metadata, handle)

    def _scene(self, dynamic_dir: Path, tokens: tuple[str, ...]) -> pipeline_state.SceneInputs:
        return pipeline_state.SceneInputs(
            scene_index=0,
            keyframe_tokens=tokens,
            static_dir=dynamic_dir / "static",
            track_dir=dynamic_dir / "tracks",
            dynamic_dir=dynamic_dir,
            render_dir=dynamic_dir / "render",
        )

    def test_running_nonempty_dynamic_stage_is_not_ready(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dynamic_dir = Path(tmpdir) / "dynamic"
            tokens = ("token-a",)
            self._write_dynamic_metadata(dynamic_dir, tokens, status="running")
            self._write_snapshot(dynamic_dir / "dynamic_snapshots", "token-a", voxel_count=2)

            self.assertFalse(pipeline_state.dynamic_stage_ready(self._scene(dynamic_dir, tokens)))

    def test_legacy_dynamic_metadata_without_status_remains_ready(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dynamic_dir = Path(tmpdir) / "dynamic"
            tokens = ("token-a",)
            self._write_dynamic_metadata(dynamic_dir, tokens, status=None)
            self._write_snapshot(dynamic_dir / "dynamic_snapshots", "token-a", voxel_count=2)

            self.assertTrue(pipeline_state.dynamic_stage_ready(self._scene(dynamic_dir, tokens)))


if __name__ == "__main__":
    unittest.main()
