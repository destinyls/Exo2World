#!/usr/bin/env python3
import hashlib
import json
import os
import shutil
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

STAGE_CONFIG_NAME = "build_config.json"
DYNAMIC_OCC_CACHE_SCHEMA_VERSION = 2
REQUIRED_DYNAMIC_TILE_FIELDS = (
    "grid_xyz",
    "grid_keys",
    "class_votes",
    "coverage_votes",
    "valid_votes",
    "dynamic_votes",
    "valid_vote_ratio",
    "semantic",
    "source_type",
    "top_track_id_hash",
)


@dataclass(frozen=True)
class SceneInputs:
    scene_index: int
    keyframe_tokens: Tuple[str, ...]
    static_dir: Path
    track_dir: Path
    dynamic_dir: Path
    render_dir: Path


def run_command(cmd: Sequence[str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log_file:
        log_file.write("\n$ " + " ".join(cmd) + "\n")
        log_file.flush()
        completed = subprocess.run(cmd, stdout=log_file, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, check=False)
        return int(completed.returncode)


def stable_json(payload: Dict) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def config_hash(payload: Dict) -> str:
    return hashlib.sha256(stable_json(payload).encode("utf-8")).hexdigest()


def config_record(payload: Dict) -> Dict:
    return {"config_hash": config_hash(payload), "config": payload}


def config_path(directory: Path) -> Path:
    return directory / STAGE_CONFIG_NAME


def read_json(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_stage_config(directory: Path, payload: Dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    with config_path(directory).open("w", encoding="utf-8") as handle:
        json.dump(config_record(payload), handle, indent=2, sort_keys=True)


def stage_config_matches(directory: Path, payload: Dict) -> bool:
    path = config_path(directory)
    if not path.exists():
        return False
    try:
        existing = read_json(path)
    except (OSError, json.JSONDecodeError):
        return False
    return existing.get("config_hash") == config_hash(payload)


def remove_path(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.exists():
        import shutil

        shutil.rmtree(path)


def load_json_if_ready(path: Path) -> Dict:
    try:
        return read_json(path)
    except (OSError, json.JSONDecodeError):
        return {}


def metadata_has_tiles(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        metadata = read_json(path)
    except (OSError, json.JSONDecodeError):
        return False
    if "tile_count" not in metadata or "kept_voxel_count" not in metadata:
        return False
    try:
        tile_count = int(metadata["tile_count"])
        kept_voxel_count = int(metadata["kept_voxel_count"])
    except (TypeError, ValueError):
        return False
    if tile_count < 0 or kept_voxel_count < 0:
        return False
    tile_files = list((path.parent / "tiles").glob("tile_*.npz"))
    return len(tile_files) == tile_count and all(tile_path.stat().st_size > 0 for tile_path in tile_files)


def track_stage_ready(track_json: Path) -> bool:
    if not track_json.exists() or track_json.stat().st_size <= 0:
        return False
    payload = load_json_if_ready(track_json)
    return bool(payload.get("keyframes")) and "target_tokens" in payload


def validate_snapshot_tiles(
    snapshot_dir: Path,
    expected_token: Optional[str] = None,
    required_fields: Optional[Sequence[str]] = None,
) -> Optional[str]:
    metadata_path = snapshot_dir / "metadata.json"
    if not metadata_path.exists():
        return f"missing snapshot metadata: {metadata_path}"
    try:
        metadata = read_json(metadata_path)
    except (OSError, json.JSONDecodeError) as error:
        return f"invalid snapshot metadata {metadata_path}: {error}"
    if not isinstance(metadata, dict):
        return f"snapshot metadata must be an object: {metadata_path}"
    if expected_token is not None:
        actual_token = metadata.get("sample_token")
        if actual_token != expected_token:
            return f"snapshot token mismatch: expected {expected_token!r}, found {actual_token!r}"
    if "tile_count" not in metadata or "kept_voxel_count" not in metadata:
        return f"snapshot metadata missing tile_count or kept_voxel_count: {metadata_path}"
    try:
        tile_count = int(metadata["tile_count"])
        kept_voxel_count = int(metadata["kept_voxel_count"])
    except (TypeError, ValueError):
        return f"snapshot metadata has non-integer counts: {metadata_path}"
    if tile_count < 0 or kept_voxel_count < 0:
        return f"snapshot metadata has negative counts: {metadata_path}"
    tile_files = sorted((snapshot_dir / "tiles").glob("tile_*.npz"))
    if len(tile_files) != tile_count:
        return f"tile-count mismatch: metadata={tile_count}, files={len(tile_files)}"
    if tile_count == 0:
        if kept_voxel_count != 0:
            return f"empty snapshot voxel-count mismatch: metadata={kept_voxel_count}"
        return None

    fields = tuple(required_fields or ())
    total_voxel_count = 0
    for tile_path in tile_files:
        try:
            with np.load(tile_path) as data:
                missing_fields = [field for field in fields if field not in data.files]
                if missing_fields:
                    return f"tile {tile_path.name} missing required field {missing_fields[0]!r}"
                if "grid_xyz" not in data.files:
                    return f"tile {tile_path.name} missing required field 'grid_xyz'"
                grid_xyz = np.asarray(data["grid_xyz"])
                if grid_xyz.ndim != 2 or grid_xyz.shape[1] != 3:
                    return f"tile {tile_path.name} has invalid grid_xyz shape {grid_xyz.shape}"
                row_count = int(grid_xyz.shape[0])
                for field in fields:
                    values = np.asarray(data[field])
                    if field == "class_votes" and values.ndim != 2:
                        return f"tile {tile_path.name} has invalid class_votes shape {values.shape}"
                    field_rows = values.shape[1] if field == "class_votes" else (values.shape[0] if values.ndim >= 1 else -1)
                    if field_rows != row_count:
                        return (
                            f"tile {tile_path.name} field-length mismatch for {field!r}: "
                            f"expected {row_count}, found {field_rows}"
                        )
                total_voxel_count += row_count
        except (OSError, ValueError, KeyError, EOFError) as error:
            return f"corrupt tile {tile_path}: {error}"
    if total_voxel_count != kept_voxel_count:
        return f"voxel-count mismatch: metadata={kept_voxel_count}, tile_rows={total_voxel_count}"
    return None


def snapshot_tiles_ready(snapshot_dir: Path, required_fields: Optional[Sequence[str]] = None) -> bool:
    return validate_snapshot_tiles(snapshot_dir, required_fields=required_fields) is None


def recover_snapshot_for_resume(snapshot_root: Path, token: str) -> Optional[str]:
    """Recover one valid publish backup and remove stale work directories for a token."""
    snapshot_dir = snapshot_root / token
    backup_dirs = sorted(snapshot_root.glob(f"{token}.previous-*"))
    for temporary_dir in snapshot_root.glob(f".{token}.tmp-*"):
        if temporary_dir.exists() or temporary_dir.is_symlink():
            remove_path(temporary_dir)

    validation_error = validate_snapshot_tiles(
        snapshot_dir,
        expected_token=token,
        required_fields=REQUIRED_DYNAMIC_TILE_FIELDS,
    )
    if validation_error is None:
        for backup_dir in backup_dirs:
            if backup_dir.exists() or backup_dir.is_symlink():
                remove_path(backup_dir)
        return None

    valid_backup = next(
        (
            backup_dir
            for backup_dir in backup_dirs
            if validate_snapshot_tiles(
                backup_dir,
                expected_token=token,
                required_fields=REQUIRED_DYNAMIC_TILE_FIELDS,
            )
            is None
        ),
        None,
    )
    if valid_backup is None:
        return validation_error

    displaced_dir: Optional[Path] = None
    if os.path.lexists(snapshot_dir):
        displaced_dir = snapshot_root / f".{token}.recovery-{uuid.uuid4().hex}"
        os.replace(snapshot_dir, displaced_dir)
    try:
        os.replace(valid_backup, snapshot_dir)
    except Exception:
        if displaced_dir is not None and os.path.lexists(displaced_dir) and not os.path.lexists(snapshot_dir):
            os.replace(displaced_dir, snapshot_dir)
        raise
    if displaced_dir is not None and (displaced_dir.exists() or displaced_dir.is_symlink()):
        remove_path(displaced_dir)
    for backup_dir in backup_dirs:
        if backup_dir.exists() or backup_dir.is_symlink():
            remove_path(backup_dir)
    return validate_snapshot_tiles(
        snapshot_dir,
        expected_token=token,
        required_fields=REQUIRED_DYNAMIC_TILE_FIELDS,
    )


def dynamic_cache_schema_ready(metadata: Dict) -> bool:
    schema = metadata.get("cache_schema", {})
    if not isinstance(schema, dict):
        return False
    if schema.get("name") != "dynamic_occ_track_fusion":
        return False
    try:
        version = int(schema.get("version", 0))
    except (TypeError, ValueError):
        return False
    if version < DYNAMIC_OCC_CACHE_SCHEMA_VERSION:
        return False
    required_fields = schema.get("required_tile_fields", [])
    if not isinstance(required_fields, (list, tuple)):
        return False
    required = set(required_fields)
    return set(REQUIRED_DYNAMIC_TILE_FIELDS).issubset(required)


def validate_dynamic_cache_preflight(dynamic_dir: Path, requested_tokens: Sequence[str]) -> Optional[str]:
    """Return the first concrete error in a dynamic cache needed for rendering."""
    metadata_path = dynamic_dir / "metadata.json"
    if not metadata_path.exists():
        return f"missing dynamic cache metadata: {metadata_path}"
    try:
        metadata = read_json(metadata_path)
    except (OSError, json.JSONDecodeError) as error:
        return f"invalid dynamic cache metadata {metadata_path}: {error}"
    if not isinstance(metadata, dict):
        return f"dynamic cache metadata must be an object: {metadata_path}"
    if not dynamic_cache_schema_ready(metadata):
        return f"unsupported dynamic cache schema: {metadata_path}"

    target_tokens = metadata.get("target_tokens")
    if not isinstance(target_tokens, list) or not all(isinstance(token, str) for token in target_tokens):
        return f"dynamic cache metadata has invalid target_tokens: {metadata_path}"
    for token in requested_tokens:
        if token not in target_tokens:
            return f"requested token {token!r} is not listed in dynamic cache target_tokens"

    if metadata.get("empty_dynamic_tracks", False):
        return None
    status = metadata.get("status")
    if status is not None and status != "complete":
        return f"dynamic cache status must be 'complete', found {status!r}: {metadata_path}"
    world_grid = metadata.get("world_grid")
    if not isinstance(world_grid, dict) or "origin" not in world_grid or "shape" not in world_grid:
        return f"dynamic cache metadata missing world_grid origin or shape: {metadata_path}"

    snapshots_root = dynamic_dir / "dynamic_snapshots"
    for token in requested_tokens:
        error = validate_snapshot_tiles(
            snapshots_root / token,
            expected_token=token,
            required_fields=REQUIRED_DYNAMIC_TILE_FIELDS,
        )
        if error is not None:
            return f"invalid dynamic OCC snapshot for token {token!r}: {error}"
    return None


def dynamic_stage_ready(scene: SceneInputs) -> bool:
    metadata = load_json_if_ready(scene.dynamic_dir / "metadata.json")
    if not metadata:
        return False
    if tuple(metadata.get("target_tokens", [])) != tuple(scene.keyframe_tokens):
        return False
    return validate_dynamic_cache_preflight(scene.dynamic_dir, scene.keyframe_tokens) is None


def dynamic_stage_uses_dynamic(scene: SceneInputs) -> Optional[bool]:
    metadata = load_json_if_ready(scene.dynamic_dir / "metadata.json")
    if not metadata:
        return None
    if metadata.get("empty_dynamic_tracks", False):
        return False
    return True
