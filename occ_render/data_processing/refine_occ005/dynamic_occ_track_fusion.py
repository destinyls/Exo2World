import argparse
import json
import logging
import os
import shutil
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:
    from dynamic_occ_track_utils import (
        ObjectTrack,
        TrackObservation,
        build_object_tracks,
        make_obj_to_world,
        run_geometry_synthetic_checks,
        track_id_hash,
        transform_points_np,
    )
    from occ_label_mapping import DYNAMIC_CLASS_IDS, FREE_LABEL, IGNORE_LABEL, UNKNOWN_LABEL
    from nuscenes_track_utils import load_keyframe_track_data, summarize_track_data, write_json, write_track_index
    from pipeline_state import config_hash, load_json_if_ready, recover_snapshot_for_resume, validate_snapshot_tiles
except ImportError:
    from .dynamic_occ_track_utils import (
        ObjectTrack,
        TrackObservation,
        build_object_tracks,
        make_obj_to_world,
        run_geometry_synthetic_checks,
        track_id_hash,
        transform_points_np,
    )
    from .occ_label_mapping import DYNAMIC_CLASS_IDS, FREE_LABEL, IGNORE_LABEL, UNKNOWN_LABEL
    from .nuscenes_track_utils import load_keyframe_track_data, summarize_track_data, write_json, write_track_index
    from .pipeline_state import config_hash, load_json_if_ready, recover_snapshot_for_resume, validate_snapshot_tiles


LOGGER = logging.getLogger(__name__)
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
class OccGeometry:
    shape: Tuple[int, int, int]
    origin: Tuple[float, float, float]
    resolution: Tuple[float, float, float]
    frame: str = "ego"


@dataclass(frozen=True)
class DynamicFusionConfig:
    fine_res: float
    min_valid_votes: int
    min_valid_vote_ratio: Optional[float]
    num_classes: int
    box_padding: float
    mask_key: Optional[str]
    occ_key: str
    label_gate: str
    unknown_label: int
    ignore_label: int


def make_global_grid(bounds_min: np.ndarray, bounds_max: np.ndarray, fine_res: float) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    global_origin = np.floor(bounds_min / fine_res) * fine_res
    global_end = np.ceil(bounds_max / fine_res) * fine_res
    global_shape = np.ceil((global_end - global_origin) / fine_res).astype(np.int64)
    return global_origin.astype(np.float64), tuple(int(value) for value in global_shape)


def pack_grid_keys(grid_xyz: np.ndarray, global_shape: Tuple[int, int, int]) -> np.ndarray:
    grid = grid_xyz.astype(np.int64, copy=False)
    return grid[:, 0] * (global_shape[1] * global_shape[2]) + grid[:, 1] * global_shape[2] + grid[:, 2]


def write_metadata(path: str, metadata: Dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    directory = os.path.dirname(path) or "."
    fd, temporary_path = tempfile.mkstemp(prefix=f".{os.path.basename(path)}.", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary_path, path)
    except Exception:
        if os.path.exists(temporary_path):
            os.unlink(temporary_path)
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fuse dynamic OCC track snapshots on a configurable world grid.")
    parser.add_argument("--keyframe_tracks_json", type=str, default=None)
    parser.add_argument("--occ_base_path", type=str, default=None)
    parser.add_argument("--save_dir", type=str, default="occ_render/data/refined_scene_occ_dynamic_0p1m")
    parser.add_argument("--reference_occ_dir", type=str, default=None)
    parser.add_argument("--eval_mode", type=str, default="train")
    parser.add_argument("--occ_npz_name", type=str, default="labels.npz")
    parser.add_argument("--occ_key", type=str, default="semantics")
    parser.add_argument("--mask_key", type=str, default=None)
    parser.add_argument("--occ_frame", choices=("ego", "lidar"), default="ego")
    parser.add_argument("--coarse_shape", nargs=3, type=int, default=(200, 200, 16))
    parser.add_argument("--coarse_origin", nargs=3, type=float, default=(-40.0, -40.0, -1.0))
    parser.add_argument("--coarse_res", nargs=3, type=float, default=(0.4, 0.4, 0.4))
    parser.add_argument("--fine_res", type=float, default=0.1)
    parser.add_argument("--tile_size", nargs=3, type=float, default=(20.0, 20.0, 8.0))
    parser.add_argument("--target_tokens", type=str, default="first")
    parser.add_argument(
        "--allow_missing_target_tokens",
        action="store_true",
        help="Keep requested target tokens that have no dynamic observations and write empty snapshots for them.",
    )
    parser.add_argument("--min_track_frames", type=int, default=1)
    parser.add_argument("--max_tracks", type=int, default=None)
    parser.add_argument(
        "--dynamic_label_gate",
        choices=("strict", "any_dynamic", "box_semantic_prior"),
        default="any_dynamic",
        help=(
            "Dynamic OCC label gate. strict requires sampled OCC labels to match the target box class; "
            "any_dynamic accepts any dynamic OCC label and is the default; box_semantic_prior treats any "
            "occupied non-free voxel inside the compensated box as the target box semantic."
        ),
    )
    parser.add_argument(
        "--min_valid_votes",
        type=int,
        default=0,
        help="Deprecated compatibility option. Dynamic OCC filtering is ratio-only and ignores this value.",
    )
    parser.add_argument(
        "--min_valid_vote_ratio",
        type=float,
        default=0.20,
        help=(
            "When non-negative, keep dynamic voxels by valid_votes / coverage_votes instead of an absolute "
            "vote count. coverage_votes counts source observations where the target-local voxel can be "
            "indexed in the source OCC volume. Negative values are not supported."
        ),
    )
    parser.add_argument("--num_classes", type=int, default=20)
    parser.add_argument("--box_padding", type=float, default=0.0)
    parser.add_argument(
        "--allow_mismatched_classes",
        action="store_true",
        help="Deprecated compatibility flag. Equivalent to --dynamic_label_gate any_dynamic when no gate is set.",
    )
    resume_group = parser.add_mutually_exclusive_group()
    resume_group.add_argument("--resume", dest="resume", action="store_true", help="Reuse strictly valid token snapshots.")
    resume_group.add_argument("--no_resume", dest="resume", action="store_false", help="Recompute every requested token snapshot.")
    parser.set_defaults(resume=True)
    parser.add_argument("--run_synthetic_tests", action="store_true")
    return parser.parse_args()


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")


def load_reference_grid(reference_occ_dir: Optional[str]) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int, int]]]:
    if reference_occ_dir is None:
        return None, None
    metadata_path = os.path.join(reference_occ_dir, "metadata.json")
    if not os.path.exists(metadata_path):
        raise FileNotFoundError(f"Missing reference metadata: {metadata_path}")
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    origin = np.asarray(metadata["world_grid"]["origin"], dtype=np.float64)
    shape = tuple(int(value) for value in metadata["world_grid"]["shape"])
    return origin, shape


def select_target_tokens(tracks: Sequence[ObjectTrack], value: str, allow_missing: bool = False) -> Tuple[str, ...]:
    ordered_tokens: List[str] = []
    seen = set()
    observations = sorted(
        (obs for track in tracks for obs in track.observations),
        key=lambda item: (int(item.sample_index), item.sample_token),
    )
    for obs in observations:
        if obs.sample_token not in seen:
            ordered_tokens.append(obs.sample_token)
            seen.add(obs.sample_token)
    tokens = tuple(ordered_tokens)
    token_set = set(tokens)
    if value == "all":
        return tokens
    if value == "first":
        return (tokens[0],) if tokens else tuple()
    requested = tuple(item.strip() for item in value.split(",") if item.strip())
    unknown = [token for token in requested if token not in token_set]
    if unknown and not allow_missing:
        raise KeyError(f"Target tokens not present in dynamic tracks: {unknown[:5]}")
    if requested and allow_missing and token_set and not any(token in token_set for token in requested):
        raise ValueError(
            "Requested target tokens have zero overlap with dynamic track tokens. "
            "This usually means the info-file scene order and official nuScenes scene order were mismatched."
        )
    return requested


def compute_dynamic_bounds(tracks: Sequence[ObjectTrack], padding: float) -> Tuple[np.ndarray, np.ndarray]:
    corners = []
    for track in tracks:
        for obs in track.observations:
            ext = obs.local_extents + float(padding)
            local = np.asarray([[x, y, z] for x in (-ext[0], ext[0]) for y in (-ext[1], ext[1]) for z in (-ext[2], ext[2])])
            corners.append(transform_points_np(local, obs.obj_to_world))
    if not corners:
        raise ValueError("No dynamic observations found for bounds computation.")
    stacked = np.concatenate(corners, axis=0)
    return stacked.min(axis=0), stacked.max(axis=0)


def candidate_grid_for_observation(
    observation: TrackObservation,
    global_origin: np.ndarray,
    global_shape: Tuple[int, int, int],
    fine_res: float,
    padding: float,
) -> Tuple[np.ndarray, np.ndarray]:
    ext = observation.local_extents + float(padding)
    local = np.asarray([[x, y, z] for x in (-ext[0], ext[0]) for y in (-ext[1], ext[1]) for z in (-ext[2], ext[2])])
    corners = transform_points_np(local, observation.obj_to_world)
    start = np.floor((corners.min(axis=0) - global_origin) / fine_res).astype(np.int64)
    end = np.ceil((corners.max(axis=0) - global_origin) / fine_res).astype(np.int64)
    start = np.maximum(start, 0)
    end = np.minimum(end + 1, np.asarray(global_shape, dtype=np.int64))
    if np.any(end <= start):
        return np.zeros((0, 3), dtype=np.int32), np.zeros((0, 3), dtype=np.float64)
    ranges = [np.arange(start[axis], end[axis], dtype=np.int32) for axis in range(3)]
    grid = np.stack(np.meshgrid(ranges[0], ranges[1], ranges[2], indexing="ij"), axis=-1).reshape(-1, 3)
    points = global_origin[None, :] + (grid.astype(np.float64) + 0.5) * fine_res
    local_points = transform_points_np(points, observation.world_to_obj)
    keep = np.all(np.abs(local_points) <= observation.local_extents[None, :] + float(padding) + 1e-6, axis=1)
    return grid[keep].astype(np.int32), points[keep]


def occ_indices(points_occ: np.ndarray, geometry: OccGeometry) -> Tuple[np.ndarray, np.ndarray]:
    origin = np.asarray(geometry.origin, dtype=np.float64)
    resolution = np.asarray(geometry.resolution, dtype=np.float64)
    indices = np.floor((points_occ - origin[None, :]) / resolution[None, :]).astype(np.int64)
    shape = np.asarray(geometry.shape, dtype=np.int64)
    inside = np.ones((indices.shape[0],), dtype=bool)
    for axis in range(3):
        inside &= (indices[:, axis] >= 0) & (indices[:, axis] < shape[axis])
    return indices, inside


def sample_observation_labels(
    points_world_reference: np.ndarray,
    target: TrackObservation,
    source: TrackObservation,
    geometry: OccGeometry,
    config: DynamicFusionConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    points_obj = transform_points_np(points_world_reference, target.world_to_obj)
    points_world_source = transform_points_np(points_obj, source.obj_to_world)
    points_occ = transform_points_np(points_world_source, source.world_to_occ)
    indices, inside = occ_indices(points_occ, geometry)
    labels = np.full((points_world_reference.shape[0],), config.ignore_label, dtype=np.int64)
    coverage = inside.copy()
    valid = inside.copy()
    with np.load(source.occ_path) as data:
        occ = np.asarray(data[config.occ_key])
        safe = indices[inside]
        labels[inside] = occ[safe[:, 0], safe[:, 1], safe[:, 2]].astype(np.int64)
        if config.mask_key:
            if config.mask_key not in data:
                raise KeyError(f"{source.occ_path} missing mask key {config.mask_key}")
            mask = np.asarray(data[config.mask_key]).astype(bool)
            visible = np.zeros_like(valid)
            visible[inside] = mask[safe[:, 0], safe[:, 1], safe[:, 2]]
            valid &= visible
    valid &= labels != config.unknown_label
    valid &= labels != config.ignore_label
    return labels, valid, coverage


def fuse_track_target(
    track: ObjectTrack,
    target: TrackObservation,
    global_origin: np.ndarray,
    global_shape: Tuple[int, int, int],
    geometry: OccGeometry,
    config: DynamicFusionConfig,
) -> Dict[str, np.ndarray]:
    grid_xyz, points_world = candidate_grid_for_observation(
        observation=target,
        global_origin=global_origin,
        global_shape=global_shape,
        fine_res=config.fine_res,
        padding=config.box_padding,
    )
    class_votes = np.zeros((config.num_classes, grid_xyz.shape[0]), dtype=np.uint16)
    valid_votes = np.zeros((grid_xyz.shape[0],), dtype=np.uint16)
    coverage_votes = np.zeros((grid_xyz.shape[0],), dtype=np.uint16)
    for source in track.observations:
        labels, valid, coverage = sample_observation_labels(points_world, target, source, geometry, config)
        coverage_votes += coverage.astype(np.uint16)
        if config.label_gate == "strict":
            valid &= labels == target.semantic_id
            vote_labels = labels
        elif config.label_gate == "any_dynamic":
            valid &= np.isin(labels, np.asarray(DYNAMIC_CLASS_IDS, dtype=np.int64))
            vote_labels = labels
        elif config.label_gate == "box_semantic_prior":
            valid &= labels != FREE_LABEL
            vote_labels = np.full(labels.shape, int(target.semantic_id), dtype=np.int64)
        else:
            raise ValueError(f"Unknown dynamic label gate: {config.label_gate}")
        valid_indices = np.flatnonzero(valid)
        if valid_indices.size == 0:
            continue
        clipped_labels = np.clip(vote_labels[valid_indices], 0, config.num_classes - 1)
        np.add.at(class_votes, (clipped_labels, valid_indices), 1)
        valid_votes[valid_indices] += 1
    if config.min_valid_vote_ratio is None:
        raise ValueError("Dynamic OCC filtering is ratio-only; min_valid_vote_ratio must be non-negative.")
    valid_vote_ratio_all = valid_votes.astype(np.float32) / np.maximum(coverage_votes, 1).astype(np.float32)
    keep = (coverage_votes > 0) & (valid_votes > 0) & (valid_vote_ratio_all >= float(config.min_valid_vote_ratio))
    semantic = np.argmax(class_votes[:, keep], axis=0).astype(np.uint8)
    valid_vote_ratio = valid_votes[keep].astype(np.float32) / np.maximum(coverage_votes[keep], 1).astype(np.float32)
    return {
        "grid_xyz": grid_xyz[keep].astype(np.int32),
        "class_votes": class_votes[:, keep].astype(np.uint16),
        "coverage_votes": coverage_votes[keep].astype(np.uint16),
        "valid_votes": valid_votes[keep].astype(np.uint16),
        "dynamic_votes": valid_votes[keep].astype(np.uint16),
        "valid_vote_ratio": valid_vote_ratio.astype(np.float16),
        "semantic": semantic,
        "source_type": np.full((int(keep.sum()),), 2, dtype=np.uint8),
        "top_track_id_hash": np.full((int(keep.sum()),), target.track_id_hash, dtype=np.uint64),
    }


def merge_sparse_chunks(chunks: Sequence[Dict[str, np.ndarray]], global_shape: Tuple[int, int, int], num_classes: int) -> Dict[str, np.ndarray]:
    chunks = [chunk for chunk in chunks if chunk["grid_xyz"].shape[0] > 0]
    if not chunks:
        return empty_sparse_result(num_classes)
    grid_xyz = np.concatenate([chunk["grid_xyz"] for chunk in chunks], axis=0)
    class_votes = np.concatenate([chunk["class_votes"] for chunk in chunks], axis=1).astype(np.uint32)
    coverage_votes = np.concatenate([chunk["coverage_votes"] for chunk in chunks], axis=0).astype(np.uint32)
    valid_votes = np.concatenate([chunk["valid_votes"] for chunk in chunks], axis=0).astype(np.uint32)
    dynamic_votes = np.concatenate([chunk["dynamic_votes"] for chunk in chunks], axis=0).astype(np.uint32)
    source_type = np.concatenate([chunk["source_type"] for chunk in chunks], axis=0)
    track_hash = np.concatenate([chunk["top_track_id_hash"] for chunk in chunks], axis=0)
    keys = pack_grid_keys(grid_xyz, global_shape)
    unique_keys, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    merged_votes = np.zeros((num_classes, unique_keys.shape[0]), dtype=np.uint32)
    for class_id in range(num_classes):
        np.add.at(merged_votes[class_id], inverse, class_votes[class_id])
    merged_valid = np.zeros((unique_keys.shape[0],), dtype=np.uint32)
    merged_coverage = np.zeros_like(merged_valid)
    merged_dynamic = np.zeros_like(merged_valid)
    np.add.at(merged_coverage, inverse, coverage_votes)
    np.add.at(merged_valid, inverse, valid_votes)
    np.add.at(merged_dynamic, inverse, dynamic_votes)
    semantic = np.argmax(merged_votes, axis=0).astype(np.uint8)
    valid_vote_ratio = merged_valid.astype(np.float32) / np.maximum(merged_coverage, 1).astype(np.float32)
    return {
        "grid_xyz": grid_xyz[first].astype(np.int32),
        "grid_keys": unique_keys.astype(np.int64),
        "class_votes": merged_votes.clip(0, np.iinfo(np.uint16).max).astype(np.uint16),
        "coverage_votes": merged_coverage.clip(0, np.iinfo(np.uint16).max).astype(np.uint16),
        "valid_votes": merged_valid.clip(0, np.iinfo(np.uint16).max).astype(np.uint16),
        "dynamic_votes": merged_dynamic.clip(0, np.iinfo(np.uint16).max).astype(np.uint16),
        "valid_vote_ratio": valid_vote_ratio.astype(np.float16),
        "semantic": semantic,
        "source_type": source_type[first].astype(np.uint8),
        "top_track_id_hash": track_hash[first].astype(np.uint64),
    }


def empty_sparse_result(num_classes: int) -> Dict[str, np.ndarray]:
    return {
        "grid_xyz": np.zeros((0, 3), dtype=np.int32),
        "grid_keys": np.zeros((0,), dtype=np.int64),
        "class_votes": np.zeros((num_classes, 0), dtype=np.uint16),
        "coverage_votes": np.zeros((0,), dtype=np.uint16),
        "valid_votes": np.zeros((0,), dtype=np.uint16),
        "dynamic_votes": np.zeros((0,), dtype=np.uint16),
        "valid_vote_ratio": np.zeros((0,), dtype=np.float16),
        "semantic": np.zeros((0,), dtype=np.uint8),
        "source_type": np.zeros((0,), dtype=np.uint8),
        "top_track_id_hash": np.zeros((0,), dtype=np.uint64),
    }


def save_snapshot_tiles(snapshot_dir: str, sparse: Dict[str, np.ndarray], global_shape: Tuple[int, int, int], fine_res: float, tile_size: Sequence[float]) -> List[str]:
    tiles_dir = os.path.join(snapshot_dir, "tiles")
    shutil.rmtree(tiles_dir, ignore_errors=True)
    os.makedirs(tiles_dir, exist_ok=True)
    if sparse["grid_xyz"].shape[0] == 0:
        return []
    tile_cells = np.asarray([max(1, int(np.ceil(float(size) / fine_res))) for size in tile_size], dtype=np.int64)
    tile_indices = sparse["grid_xyz"].astype(np.int64) // tile_cells[None, :]
    tile_ids = tile_indices[:, 0] * 1_000_000_000 + tile_indices[:, 1] * 1_000_000 + tile_indices[:, 2]
    paths = []
    for tile_id in np.unique(tile_ids):
        keep = tile_ids == tile_id
        tile_index = tile_indices[np.flatnonzero(keep)[0]]
        name = f"tile_{tile_index[0]:04d}_{tile_index[1]:04d}_{tile_index[2]:04d}.npz"
        path = os.path.join(tiles_dir, name)
        np.savez_compressed(path, **{key: value[:, keep] if key == "class_votes" else value[keep] for key, value in sparse.items()})
        paths.append(path)
    return paths


def _replace_snapshot_directory(temporary_dir: str, snapshot_dir: str) -> None:
    backup_dir: Optional[str] = None
    if os.path.lexists(snapshot_dir):
        backup_dir = f"{snapshot_dir}.previous-{uuid.uuid4().hex}"
        os.replace(snapshot_dir, backup_dir)
    try:
        os.replace(temporary_dir, snapshot_dir)
    except Exception:
        if backup_dir is not None and os.path.lexists(backup_dir) and not os.path.lexists(snapshot_dir):
            os.replace(backup_dir, snapshot_dir)
        raise
    if backup_dir is not None:
        shutil.rmtree(backup_dir, ignore_errors=True)


def write_snapshot_atomically(
    snapshot_root: Path,
    token: str,
    sparse: Dict[str, np.ndarray],
    global_shape: Tuple[int, int, int],
    fine_res: float,
    tile_size: Sequence[float],
) -> None:
    if not token or os.path.basename(token) != token:
        raise ValueError(f"Invalid target token for snapshot directory: {token!r}")
    snapshot_root.mkdir(parents=True, exist_ok=True)
    temporary_dir = tempfile.mkdtemp(prefix=f".{token}.tmp-", dir=snapshot_root)
    try:
        tile_paths = save_snapshot_tiles(temporary_dir, sparse, global_shape, fine_res, tile_size)
        write_metadata(
            os.path.join(temporary_dir, "metadata.json"),
            {
                "sample_token": token,
                "tile_count": len(tile_paths),
                "kept_voxel_count": int(sparse["grid_xyz"].shape[0]),
            },
        )
        validation_error = validate_snapshot_tiles(
            Path(temporary_dir),
            expected_token=token,
            required_fields=REQUIRED_DYNAMIC_TILE_FIELDS,
        )
        if validation_error is not None:
            raise RuntimeError(f"Refusing to publish invalid snapshot for {token}: {validation_error}")
        _replace_snapshot_directory(temporary_dir, os.path.join(snapshot_root, token))
    except Exception:
        if os.path.exists(temporary_dir):
            shutil.rmtree(temporary_dir, ignore_errors=True)
        raise


def _remove_snapshot_artifact(path: Path) -> None:
    if path.is_symlink() or not path.is_dir():
        path.unlink()
        return
    shutil.rmtree(path)


def clear_requested_snapshot_artifacts(snapshot_root: Path, target_tokens: Sequence[str]) -> None:
    if not snapshot_root.is_dir():
        return
    requested_names = set()
    for token in target_tokens:
        if not token or os.path.basename(token) != token:
            raise ValueError(f"Invalid target token for snapshot directory: {token!r}")
        requested_names.update(
            {
                token,
                f"{token}.previous-",
                f".{token}.tmp-",
                f".{token}.recovery-",
            }
        )
    for path in snapshot_root.iterdir():
        name = path.name
        if name in requested_names or any(name.startswith(prefix) for prefix in requested_names if prefix.endswith("-")):
            _remove_snapshot_artifact(path)


def plan_snapshot_resume(
    save_dir: Path,
    target_tokens: Sequence[str],
    run_config: Dict,
    resume: bool,
) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    tokens = tuple(target_tokens)
    if not resume:
        clear_requested_snapshot_artifacts(save_dir / "dynamic_snapshots", tokens)
        return tuple(), tokens

    metadata_path = save_dir / "metadata.json"
    snapshot_root = save_dir / "dynamic_snapshots"
    if metadata_path.exists():
        existing_metadata = load_json_if_ready(metadata_path)
        saved_hash = existing_metadata.get("run_config_hash")
        requested_hash = config_hash(run_config)
        if saved_hash != requested_hash:
            raise ValueError(
                "Cannot resume: run-config hash mismatch "
                f"(saved={saved_hash!r}, requested={requested_hash!r})."
            )
    elif snapshot_root.exists() and any(snapshot_root.iterdir()):
        raise ValueError("Cannot resume: existing snapshots have no top-level run metadata.")

    completed_tokens: List[str] = []
    pending_tokens: List[str] = []
    for token in tokens:
        validation_error = recover_snapshot_for_resume(snapshot_root, token)
        if validation_error is None:
            completed_tokens.append(token)
        else:
            pending_tokens.append(token)
    return tuple(completed_tokens), tuple(pending_tokens)


def record_completed_snapshot(
    completed_tokens: Sequence[str],
    pending_tokens: Sequence[str],
    token: str,
) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    if token not in pending_tokens:
        raise ValueError(f"Cannot record non-pending snapshot token: {token!r}")
    if token in completed_tokens:
        raise ValueError(f"Cannot record an already completed snapshot token: {token!r}")
    return tuple((*completed_tokens, token)), tuple(candidate for candidate in pending_tokens if candidate != token)


def fuse_target_token(
    tracks: Sequence[ObjectTrack],
    target_token: str,
    global_origin: np.ndarray,
    global_shape: Tuple[int, int, int],
    geometry: OccGeometry,
    config: DynamicFusionConfig,
) -> Dict[str, np.ndarray]:
    chunks = []
    for track in tracks:
        target = track.observation_by_token(target_token)
        if target is None:
            continue
        chunks.append(fuse_track_target(track, target, global_origin, global_shape, geometry, config))
    return merge_sparse_chunks(chunks, global_shape, config.num_classes)


def build_metadata(args: argparse.Namespace, global_origin: np.ndarray, global_shape: Tuple[int, int, int], track_summary: Dict) -> Dict:
    label_gate = resolve_dynamic_label_gate(args)
    return {
        "method": "dynamic_occ_track_fusion",
        "cache_schema": {
            "name": "dynamic_occ_track_fusion",
            "version": DYNAMIC_OCC_CACHE_SCHEMA_VERSION,
            "required_tile_fields": list(REQUIRED_DYNAMIC_TILE_FIELDS),
        },
        "keyframe_tracks_json": args.keyframe_tracks_json,
        "occ_base_path": args.occ_base_path,
        "fusion": {
            "fine_res": args.fine_res,
            "min_valid_votes": 0,
            "min_valid_vote_ratio": args.min_valid_vote_ratio,
            "num_classes": args.num_classes,
            "dynamic_label_gate": label_gate,
            "strict_class_gate": label_gate == "strict",
            "mask_key": args.mask_key,
        },
        "world_grid": {"origin": global_origin.tolist(), "shape": list(global_shape)},
        "track_summary": track_summary,
    }


def build_run_config(
    args: argparse.Namespace,
    global_origin: np.ndarray,
    global_shape: Tuple[int, int, int],
    target_tokens: Sequence[str],
) -> Dict:
    return {
        "source_paths": {
            "keyframe_tracks_json": args.keyframe_tracks_json,
            "occ_base_path": args.occ_base_path,
            "reference_occ_dir": args.reference_occ_dir,
        },
        "geometry": {
            "occ_frame": args.occ_frame,
            "coarse_shape": list(args.coarse_shape),
            "coarse_origin": list(args.coarse_origin),
            "coarse_res": list(args.coarse_res),
        },
        "fusion": {
            "fine_res": args.fine_res,
            "tile_size": list(args.tile_size),
            "min_valid_vote_ratio": args.min_valid_vote_ratio,
            "num_classes": args.num_classes,
            "box_padding": args.box_padding,
            "mask_key": args.mask_key,
            "occ_key": args.occ_key,
            "dynamic_label_gate": resolve_dynamic_label_gate(args),
            "eval_mode": args.eval_mode,
            "occ_npz_name": args.occ_npz_name,
        },
        "track_selection": {
            "min_track_frames": args.min_track_frames,
            "max_tracks": args.max_tracks,
            "allow_missing_target_tokens": args.allow_missing_target_tokens,
        },
        "world_grid": {"origin": global_origin.tolist(), "shape": list(global_shape)},
        "target_tokens": list(target_tokens),
    }


def write_progress_metadata(
    save_dir: Path,
    metadata: Dict,
    status: str,
    completed_tokens: Sequence[str],
    pending_tokens: Sequence[str],
) -> None:
    payload = dict(metadata)
    payload.update(
        {
            "status": status,
            "completed_tokens": list(completed_tokens),
            "pending_tokens": list(pending_tokens),
        }
    )
    write_metadata(str(save_dir / "metadata.json"), payload)


def run_synthetic_tests() -> None:
    run_geometry_synthetic_checks()
    with tempfile.TemporaryDirectory() as tmpdir:
        occ_path = os.path.join(tmpdir, "labels.npz")
        volume = np.zeros((20, 20, 8), dtype=np.uint8)
        volume[8:13, 8:13, 2:6] = 4
        np.savez_compressed(occ_path, semantics=volume)
        obj_to_world = make_obj_to_world((0.0, 0.0, 0.0), 0.0)
        obs = TrackObservation(
            track_id="track",
            sample_token="token",
            sample_index=0,
            annotation_token="ann",
            semantic_id=4,
            semantic_name="car",
            center_global=(0.0, 0.0, 0.0),
            size_wlh=(0.5, 0.5, 0.4),
            yaw_global=0.0,
            world_to_obj=np.linalg.inv(obj_to_world),
            obj_to_world=obj_to_world,
            world_to_occ=np.eye(4, dtype=np.float64),
            occ_to_world=np.eye(4, dtype=np.float64),
            occ_path=occ_path,
            track_id_hash=track_id_hash("track"),
        )
        track = ObjectTrack("track", 4, "car", (obs,))
        geometry = OccGeometry(shape=(20, 20, 8), origin=(-1.0, -1.0, -0.4), resolution=(0.1, 0.1, 0.1))
        config = DynamicFusionConfig(0.1, 1, 0.20, 20, 0.0, None, "semantics", "strict", UNKNOWN_LABEL, IGNORE_LABEL)
        sparse = fuse_target_token((track,), "token", np.asarray([-1.0, -1.0, -0.4]), (20, 20, 8), geometry, config)
        if sparse["grid_xyz"].shape[0] == 0:
            raise AssertionError("Synthetic dynamic fusion produced no voxels.")
        if not np.all(sparse["semantic"] == 4):
            raise AssertionError("Synthetic dynamic fusion semantic mismatch.")
        volume[8:13, 8:13, 2:6] = 15
        np.savez_compressed(occ_path, semantics=volume)
        prior_config = DynamicFusionConfig(
            0.1,
            1,
            0.20,
            20,
            0.0,
            None,
            "semantics",
            "box_semantic_prior",
            UNKNOWN_LABEL,
            IGNORE_LABEL,
        )
        prior_sparse = fuse_target_token(
            (track,),
            "token",
            np.asarray([-1.0, -1.0, -0.4]),
            (20, 20, 8),
            geometry,
            prior_config,
        )
        if prior_sparse["grid_xyz"].shape[0] == 0 or not np.all(prior_sparse["semantic"] == 4):
            raise AssertionError("Box semantic prior should recover the target dynamic class.")


def resolve_dynamic_label_gate(args: argparse.Namespace) -> str:
    if args.dynamic_label_gate:
        return str(args.dynamic_label_gate)
    if args.allow_mismatched_classes:
        return "any_dynamic"
    return "any_dynamic"


def main() -> None:
    configure_logging()
    args = parse_args()
    if args.run_synthetic_tests:
        run_synthetic_tests()
        LOGGER.info("Synthetic tests passed.")
        return
    if not args.keyframe_tracks_json or not args.occ_base_path:
        raise ValueError("--keyframe_tracks_json and --occ_base_path are required unless --run_synthetic_tests is used.")
    if args.min_valid_vote_ratio is None or args.min_valid_vote_ratio < 0:
        raise ValueError("Dynamic OCC filtering is ratio-only; --min_valid_vote_ratio must be non-negative.")

    data = load_keyframe_track_data(args.keyframe_tracks_json)
    save_dir = Path(args.save_dir)
    tracks = build_object_tracks(
        data=data,
        occ_base_path=args.occ_base_path,
        occ_frame=args.occ_frame,
        occ_npz_name=args.occ_npz_name,
        eval_mode=args.eval_mode,
        min_track_frames=args.min_track_frames,
        max_tracks=args.max_tracks,
    )
    if not tracks:
        raise ValueError("No dynamic tracks selected.")

    geometry = OccGeometry(tuple(args.coarse_shape), tuple(args.coarse_origin), tuple(args.coarse_res), args.occ_frame)
    origin, shape = load_reference_grid(args.reference_occ_dir)
    if origin is None or shape is None:
        bounds = compute_dynamic_bounds(tracks, args.box_padding)
        origin, shape = make_global_grid(bounds[0], bounds[1], args.fine_res)
    label_gate = resolve_dynamic_label_gate(args)
    config = DynamicFusionConfig(
        fine_res=args.fine_res,
        min_valid_votes=0,
        min_valid_vote_ratio=args.min_valid_vote_ratio,
        num_classes=args.num_classes,
        box_padding=args.box_padding,
        mask_key=args.mask_key,
        occ_key=args.occ_key,
        label_gate=label_gate,
        unknown_label=UNKNOWN_LABEL,
        ignore_label=IGNORE_LABEL,
    )
    target_tokens = select_target_tokens(tracks, args.target_tokens, args.allow_missing_target_tokens)
    run_config = build_run_config(args, origin, shape, target_tokens)
    completed_tokens, pending_tokens = plan_snapshot_resume(save_dir, target_tokens, run_config, args.resume)

    track_index = write_track_index(data, str(save_dir / "track_index.json"), args.min_track_frames)
    metadata = build_metadata(args, origin, shape, summarize_track_data(data))
    metadata["track_index"] = track_index
    metadata["target_tokens"] = list(target_tokens)
    metadata["run_config"] = run_config
    metadata["run_config_hash"] = config_hash(run_config)
    write_progress_metadata(save_dir, metadata, "running", completed_tokens, pending_tokens)

    for token in completed_tokens:
        LOGGER.info("Skipping strictly valid snapshot for token %s", token)

    for token in pending_tokens:
        sparse = fuse_target_token(tracks, token, origin, shape, geometry, config)
        write_snapshot_atomically(
            save_dir / "dynamic_snapshots",
            token,
            sparse,
            shape,
            args.fine_res,
            args.tile_size,
        )
        completed_tokens, pending_tokens = record_completed_snapshot(completed_tokens, pending_tokens, token)
        write_progress_metadata(save_dir, metadata, "running", completed_tokens, pending_tokens)
        LOGGER.info("Token %s dynamic voxels=%d", token, sparse["grid_xyz"].shape[0])

    completed_tokens, pending_tokens = plan_snapshot_resume(save_dir, target_tokens, run_config, resume=True)
    if pending_tokens:
        raise RuntimeError(f"Cannot complete dynamic fusion; invalid snapshots remain: {list(pending_tokens)}")
    write_progress_metadata(save_dir, metadata, "complete", completed_tokens, pending_tokens)

    write_json(str(save_dir / "keyframe_tracks_summary.json"), summarize_track_data(data))


if __name__ == "__main__":
    main()
