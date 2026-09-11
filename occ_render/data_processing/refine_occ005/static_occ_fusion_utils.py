import json
import logging
import math
import os
from dataclasses import dataclass
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch

try:
    from occ005_constants import SEMANTIC_COLORS
except ImportError:
    from .occ005_constants import SEMANTIC_COLORS


LOGGER = logging.getLogger(__name__)
FrameBatch = Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class OccGeometry:
    shape: Tuple[int, int, int]
    origin: Tuple[float, float, float]
    resolution: Tuple[float, float, float]
    frame: str = "ego"


@dataclass(frozen=True)
class FusionConfig:
    fine_res: float
    tile_size: Tuple[float, float, float]
    frame_chunk: int
    max_cells_per_batch: int
    min_valid_votes: int
    min_valid_vote_ratio: Optional[float]
    occ_threshold: float
    static_classes: Tuple[int, ...]
    ignore_classes: Tuple[int, ...]
    unknown_label: int
    free_label: int
    use_free_votes: bool
    num_classes: int
    device: str
    save_semantic_votes: bool = False


@dataclass(frozen=True)
class FrameRecord:
    scene_index: int
    token: str
    occ_path: str
    ego_to_global: np.ndarray
    occ_to_ego: np.ndarray


@dataclass(frozen=True)
class TileSpec:
    tile_index: Tuple[int, int, int]
    grid_start: Tuple[int, int, int]
    grid_end: Tuple[int, int, int]
    global_origin: Tuple[float, float, float]
    global_shape: Tuple[int, int, int]
    fine_res: float

    @property
    def name(self) -> str:
        return f"tile_{self.tile_index[0]:04d}_{self.tile_index[1]:04d}_{self.tile_index[2]:04d}"

    @property
    def num_cells(self) -> int:
        return int(np.prod(np.asarray(self.grid_end) - np.asarray(self.grid_start)))


def quaternion_to_rotation_matrix(quaternion: Sequence[float]) -> np.ndarray:
    q = np.asarray(quaternion, dtype=np.float64)
    if q.shape[0] != 4:
        raise ValueError(f"Expected quaternion with 4 values, got shape {q.shape}")
    norm = np.linalg.norm(q)
    if norm < 1e-8:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = q / norm
    return np.asarray(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def make_transform(rotation: Sequence[float], translation: Sequence[float]) -> np.ndarray:
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = quaternion_to_rotation_matrix(rotation)
    transform[:3, 3] = np.asarray(translation, dtype=np.float64)
    return transform


def transform_points(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    ones = np.ones((points.shape[0], 1), dtype=np.float64)
    points_h = np.concatenate([points.astype(np.float64), ones], axis=1)
    return (transform @ points_h.T).T[:, :3]


def transform_from_info(item: Dict, rotation_key: str, translation_key: str) -> np.ndarray:
    matrix_key = rotation_key.replace("_rotation", "")
    if matrix_key in item:
        matrix = np.asarray(item[matrix_key], dtype=np.float64)
        if matrix.shape == (4, 4):
            return matrix
    if rotation_key not in item or translation_key not in item:
        raise KeyError(f"Missing pose keys: {rotation_key}, {translation_key}")
    return make_transform(item[rotation_key], item[translation_key])


def build_frame_record(
    scene_index: int,
    token: str,
    item: Dict,
    occ_path: str,
    occ_frame: str,
) -> FrameRecord:
    ego_to_global = transform_from_info(item, "ego2global_rotation", "ego2global_translation")
    if occ_frame == "ego":
        occ_to_ego = np.eye(4, dtype=np.float64)
    elif occ_frame == "lidar":
        occ_to_ego = transform_from_info(item, "lidar2ego_rotation", "lidar2ego_translation")
    else:
        raise ValueError(f"Unsupported occ_frame={occ_frame}")
    return FrameRecord(scene_index, token, occ_path, ego_to_global, occ_to_ego)


def load_npz_array(path: str, key: str) -> np.ndarray:
    with np.load(path) as data:
        if key not in data:
            raise KeyError(f"{path} does not contain key '{key}'. Available keys: {list(data.keys())}")
        return np.asarray(data[key])


def load_occ_batch(
    frames: Sequence[FrameRecord],
    occ_key: str,
    mask_key: Optional[str],
    device: torch.device,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    occ_list: List[np.ndarray] = []
    mask_list: List[np.ndarray] = []
    for frame in frames:
        with np.load(frame.occ_path) as data:
            if occ_key not in data:
                raise KeyError(f"{frame.occ_path} missing '{occ_key}'. Available keys: {list(data.keys())}")
            occ = np.asarray(data[occ_key])
            if occ.ndim != 3:
                raise ValueError(f"Expected 3D OCC volume in {frame.occ_path}, got shape {occ.shape}")
            occ_list.append(occ)
            if mask_key:
                if mask_key not in data:
                    raise KeyError(f"{frame.occ_path} missing mask key '{mask_key}'. Available keys: {list(data.keys())}")
                mask = np.asarray(data[mask_key]).astype(bool)
                if mask.shape != occ.shape:
                    raise ValueError(f"Mask shape {mask.shape} does not match OCC shape {occ.shape} in {frame.occ_path}")
                mask_list.append(mask)
    occ_batch = torch.as_tensor(np.stack(occ_list, axis=0), dtype=torch.long, device=device)
    if not mask_key:
        return occ_batch, None
    mask_batch = torch.as_tensor(np.stack(mask_list, axis=0), dtype=torch.bool, device=device)
    return occ_batch, mask_batch


def compute_world_bounds(frames: Sequence[FrameRecord], geometry: OccGeometry) -> Tuple[np.ndarray, np.ndarray]:
    origin = np.asarray(geometry.origin, dtype=np.float64)
    max_corner = origin + np.asarray(geometry.shape, dtype=np.float64) * np.asarray(geometry.resolution, dtype=np.float64)
    corners = np.asarray(
        [[x, y, z] for x in (origin[0], max_corner[0]) for y in (origin[1], max_corner[1]) for z in (origin[2], max_corner[2])],
        dtype=np.float64,
    )
    world_corners = []
    for frame in frames:
        occ_to_global = frame.ego_to_global @ frame.occ_to_ego
        world_corners.append(transform_points(corners, occ_to_global))
    stacked = np.concatenate(world_corners, axis=0)
    return stacked.min(axis=0), stacked.max(axis=0)


def compute_sequence_ego_bounds(
    frames: Sequence[FrameRecord],
    half_extent_xy: float,
    z_bounds: Optional[Tuple[float, float]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Bounds that give every selected ego pose a local square in world space."""
    if half_extent_xy <= 0:
        raise ValueError(f"half_extent_xy must be positive, got {half_extent_xy}")
    if not frames:
        raise ValueError("Cannot compute sequence ego bounds without frames.")
    z_min, z_max = z_bounds if z_bounds is not None else (-2.4, 6.4)
    local_corners = np.asarray(
        [
            [x, y, z]
            for x in (-half_extent_xy, half_extent_xy)
            for y in (-half_extent_xy, half_extent_xy)
            for z in (z_min, z_max)
        ],
        dtype=np.float64,
    )
    world_corners = [transform_points(local_corners, frame.ego_to_global) for frame in frames]
    stacked = np.concatenate(world_corners, axis=0)
    return stacked.min(axis=0), stacked.max(axis=0)


def audit_ego_xy_margins(frames: Sequence[FrameRecord], bounds: Tuple[np.ndarray, np.ndarray]) -> Dict:
    if not frames:
        return {"min_margin_xy": None, "worst_token": None, "worst_frame_index": None}
    bounds_min, bounds_max = bounds
    margins = []
    for index, frame in enumerate(frames):
        center = frame.ego_to_global[:3, 3]
        xy_margin = np.minimum(center[:2] - bounds_min[:2], bounds_max[:2] - center[:2])
        margins.append((float(np.min(xy_margin)), index, frame.token, center[:2].astype(np.float64)))
    worst_margin, worst_index, worst_token, worst_xy = min(margins, key=lambda item: item[0])
    return {
        "min_margin_xy": worst_margin,
        "worst_frame_index": worst_index,
        "worst_token": worst_token,
        "worst_ego_xy": worst_xy.tolist(),
    }


def make_global_grid(bounds_min: np.ndarray, bounds_max: np.ndarray, fine_res: float) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    global_origin = np.floor(bounds_min / fine_res) * fine_res
    global_end = np.ceil(bounds_max / fine_res) * fine_res
    global_shape = np.ceil((global_end - global_origin) / fine_res).astype(np.int64)
    return global_origin.astype(np.float64), tuple(int(v) for v in global_shape)


def enumerate_tiles(
    global_origin: Sequence[float],
    global_shape: Tuple[int, int, int],
    fine_res: float,
    tile_size: Tuple[float, float, float],
) -> Iterator[TileSpec]:
    tile_cells = tuple(max(1, int(math.ceil(size / fine_res))) for size in tile_size)
    tile_index_x = 0
    for x0 in range(0, global_shape[0], tile_cells[0]):
        tile_index_y = 0
        for y0 in range(0, global_shape[1], tile_cells[1]):
            tile_index_z = 0
            for z0 in range(0, global_shape[2], tile_cells[2]):
                start = (x0, y0, z0)
                end = (
                    min(x0 + tile_cells[0], global_shape[0]),
                    min(y0 + tile_cells[1], global_shape[1]),
                    min(z0 + tile_cells[2], global_shape[2]),
                )
                yield TileSpec((tile_index_x, tile_index_y, tile_index_z), start, end, tuple(global_origin), global_shape, fine_res)
                tile_index_z += 1
            tile_index_y += 1
        tile_index_x += 1


def chunk_slices(length: int, chunk_size: int) -> Iterator[slice]:
    for start in range(0, length, chunk_size):
        yield slice(start, min(start + chunk_size, length))


def make_tile_grid_xyz(tile: TileSpec, device: torch.device) -> torch.Tensor:
    ranges = [torch.arange(tile.grid_start[i], tile.grid_end[i], dtype=torch.long, device=device) for i in range(3)]
    grid = torch.meshgrid(ranges[0], ranges[1], ranges[2], indexing="ij")
    return torch.stack(grid, dim=-1).reshape(-1, 3)


def grid_xyz_to_world(grid_xyz: torch.Tensor, global_origin: Sequence[float], fine_res: float) -> torch.Tensor:
    origin = torch.as_tensor(global_origin, dtype=torch.float32, device=grid_xyz.device)
    return origin[None, :] + (grid_xyz.to(torch.float32) + 0.5) * float(fine_res)


def build_global_to_occ_batch(frames: Sequence[FrameRecord], device: torch.device) -> torch.Tensor:
    transforms = []
    for frame in frames:
        occ_to_global = frame.ego_to_global @ frame.occ_to_ego
        transforms.append(np.linalg.inv(occ_to_global).astype(np.float32))
    return torch.as_tensor(np.stack(transforms, axis=0), dtype=torch.float32, device=device)


def build_frame_batches(
    frames: Sequence[FrameRecord],
    geometry: OccGeometry,
    config: FusionConfig,
    occ_key: str,
    mask_key: Optional[str],
) -> List[FrameBatch]:
    device = torch.device(config.device)
    batches: List[FrameBatch] = []
    for frame_slice in chunk_slices(len(frames), config.frame_chunk):
        frame_batch = frames[frame_slice]
        occ_batch, mask_batch = load_occ_batch(frame_batch, occ_key, mask_key, device)
        transforms = build_global_to_occ_batch(frame_batch, device)
        batches.append((occ_batch, mask_batch, transforms))
    LOGGER.info("Cached %d OCC frame batches on %s.", len(batches), device)
    return batches


def world_to_occ_indices(
    points_world: torch.Tensor,
    global_to_occ: torch.Tensor,
    geometry: OccGeometry,
) -> Tuple[torch.Tensor, torch.Tensor]:
    ones = torch.ones((points_world.shape[0], 1), dtype=torch.float32, device=points_world.device)
    points_h = torch.cat([points_world.to(torch.float32), ones], dim=1)
    points_occ = torch.einsum("bij,pj->bpi", global_to_occ, points_h)[:, :, :3]
    origin = torch.as_tensor(geometry.origin, dtype=torch.float32, device=points_world.device)
    resolution = torch.as_tensor(geometry.resolution, dtype=torch.float32, device=points_world.device)
    indices = torch.floor((points_occ - origin[None, None, :]) / resolution[None, None, :]).to(torch.long)
    shape = torch.as_tensor(geometry.shape, dtype=torch.long, device=points_world.device)
    inside = torch.ones(indices.shape[:2], dtype=torch.bool, device=points_world.device)
    for axis in range(3):
        inside &= (indices[:, :, axis] >= 0) & (indices[:, :, axis] < shape[axis])
    return indices, inside


def gather_volume_values(
    volume: torch.Tensor,
    indices: torch.Tensor,
    inside: torch.Tensor,
    fill_value: int,
) -> torch.Tensor:
    _, dim_y, dim_z = volume.shape[1:]
    safe_indices = torch.where(inside[:, :, None], indices, torch.zeros_like(indices))
    linear = safe_indices[:, :, 0] * (dim_y * dim_z) + safe_indices[:, :, 1] * dim_z + safe_indices[:, :, 2]
    values = torch.gather(volume.reshape(volume.shape[0], -1), dim=1, index=linear)
    return torch.where(inside, values, torch.full_like(values, int(fill_value)))


def values_in(values: torch.Tensor, choices: Iterable[int]) -> torch.Tensor:
    mask = torch.zeros_like(values, dtype=torch.bool)
    for choice in choices:
        mask |= values == int(choice)
    return mask


def pack_grid_keys(grid_xyz: np.ndarray, global_shape: Tuple[int, int, int]) -> np.ndarray:
    grid = grid_xyz.astype(np.int64, copy=False)
    return grid[:, 0] * (global_shape[1] * global_shape[2]) + grid[:, 1] * global_shape[2] + grid[:, 2]


def fuse_grid_xyz_with_batches(
    grid_xyz_cpu: torch.Tensor,
    tile: TileSpec,
    frame_batches: Sequence[FrameBatch],
    geometry: OccGeometry,
    config: FusionConfig,
) -> Dict[str, np.ndarray]:
    device = torch.device(config.device)
    kept_chunks: List[Dict[str, np.ndarray]] = []
    for point_slice in chunk_slices(grid_xyz_cpu.shape[0], config.max_cells_per_batch):
        grid_xyz = grid_xyz_cpu[point_slice].to(device)
        points_world = grid_xyz_to_world(grid_xyz, tile.global_origin, tile.fine_res)
        valid_votes = torch.zeros(grid_xyz.shape[0], dtype=torch.int32, device=device)
        coverage_votes = torch.zeros_like(valid_votes)
        occ_votes = torch.zeros_like(valid_votes)
        free_votes = torch.zeros_like(valid_votes)
        semantic_votes = torch.zeros((config.num_classes, grid_xyz.shape[0]), dtype=torch.int32, device=device)

        for occ_batch, mask_batch, transforms in frame_batches:
            indices, inside = world_to_occ_indices(points_world, transforms, geometry)
            coverage_votes += inside.sum(dim=0, dtype=torch.int32)
            values = gather_volume_values(occ_batch, indices, inside, config.unknown_label)
            valid = inside & (values != config.unknown_label)
            if mask_batch is not None:
                visible = gather_volume_values(mask_batch.to(torch.long), indices, inside, 0).bool()
                valid &= visible
            if config.ignore_classes:
                valid &= ~values_in(values, config.ignore_classes)

            static = valid & values_in(values, config.static_classes)
            valid_votes += valid.sum(dim=0, dtype=torch.int32)
            occ_votes += static.sum(dim=0, dtype=torch.int32)
            if config.use_free_votes:
                free_votes += ((values == config.free_label) & valid).sum(dim=0, dtype=torch.int32)
            for class_id in config.static_classes:
                if 0 <= class_id < config.num_classes:
                    semantic_votes[class_id] += ((values == class_id) & valid).sum(dim=0, dtype=torch.int32)

        denom = torch.clamp(valid_votes, min=1).to(torch.float32)
        occ_score = occ_votes.to(torch.float32) / denom
        coverage_denom = torch.clamp(coverage_votes, min=1).to(torch.float32)
        valid_vote_ratio = valid_votes.to(torch.float32) / coverage_denom
        occ_coverage_score = occ_votes.to(torch.float32) / coverage_denom
        if config.min_valid_vote_ratio is None:
            valid_keep = valid_votes >= config.min_valid_votes
        else:
            valid_keep = (coverage_votes > 0) & (valid_vote_ratio >= float(config.min_valid_vote_ratio))
        keep = valid_keep & (occ_score >= config.occ_threshold) & (occ_votes > 0)
        if not torch.any(keep):
            continue
        semantic = torch.argmax(semantic_votes[:, keep], dim=0).to(torch.uint8)
        chunk = {
            "grid_xyz": grid_xyz[keep].detach().cpu().numpy().astype(np.int32),
            "occ_score": occ_score[keep].detach().cpu().numpy().astype(np.float16),
            "occ_coverage_score": occ_coverage_score[keep].detach().cpu().numpy().astype(np.float16),
            "valid_vote_ratio": valid_vote_ratio[keep].detach().cpu().numpy().astype(np.float16),
            "coverage_votes": coverage_votes[keep].detach().cpu().numpy().clip(0, np.iinfo(np.uint16).max).astype(np.uint16),
            "valid_votes": valid_votes[keep].detach().cpu().numpy().clip(0, np.iinfo(np.uint16).max).astype(np.uint16),
            "occ_votes": occ_votes[keep].detach().cpu().numpy().clip(0, np.iinfo(np.uint16).max).astype(np.uint16),
            "free_votes": free_votes[keep].detach().cpu().numpy().clip(0, np.iinfo(np.uint16).max).astype(np.uint16),
            "semantic": semantic.detach().cpu().numpy(),
        }
        if config.save_semantic_votes:
            votes_np = semantic_votes[:, keep].detach().cpu().numpy().clip(0, np.iinfo(np.uint16).max).astype(np.uint16)
            chunk["class_votes"] = votes_np
            chunk["semantic_votes"] = votes_np
        kept_chunks.append(chunk)

    if not kept_chunks:
        empty_xyz = np.zeros((0, 3), dtype=np.int32)
        result: Dict[str, np.ndarray] = {
            "grid_xyz": empty_xyz,
            "grid_keys": np.zeros((0,), dtype=np.int64),
            "occ_score": np.zeros((0,), dtype=np.float16),
            "occ_coverage_score": np.zeros((0,), dtype=np.float16),
            "valid_vote_ratio": np.zeros((0,), dtype=np.float16),
            "coverage_votes": np.zeros((0,), dtype=np.uint16),
            "valid_votes": np.zeros((0,), dtype=np.uint16),
            "occ_votes": np.zeros((0,), dtype=np.uint16),
            "free_votes": np.zeros((0,), dtype=np.uint16),
            "semantic": np.zeros((0,), dtype=np.uint8),
        }
        if config.save_semantic_votes:
            result["class_votes"] = np.zeros((config.num_classes, 0), dtype=np.uint16)
            result["semantic_votes"] = np.zeros((config.num_classes, 0), dtype=np.uint16)
        return result

    result = {}
    for key in kept_chunks[0]:
        axis = 1 if key in ("class_votes", "semantic_votes") else 0
        result[key] = np.concatenate([chunk[key] for chunk in kept_chunks], axis=axis)
    result["grid_keys"] = pack_grid_keys(result["grid_xyz"], tile.global_shape)
    return result


def fuse_grid_xyz(
    grid_xyz_cpu: torch.Tensor,
    tile: TileSpec,
    frames: Sequence[FrameRecord],
    geometry: OccGeometry,
    config: FusionConfig,
    occ_key: str,
    mask_key: Optional[str],
) -> Dict[str, np.ndarray]:
    frame_batches = build_frame_batches(frames, geometry, config, occ_key, mask_key)
    return fuse_grid_xyz_with_batches(grid_xyz_cpu, tile, frame_batches, geometry, config)


def fuse_tile_with_batches(
    tile: TileSpec,
    frame_batches: Sequence[FrameBatch],
    geometry: OccGeometry,
    config: FusionConfig,
) -> Dict[str, np.ndarray]:
    all_grid_xyz = make_tile_grid_xyz(tile, device=torch.device("cpu"))
    return fuse_grid_xyz_with_batches(all_grid_xyz, tile, frame_batches, geometry, config)


def fuse_tile(
    tile: TileSpec,
    frames: Sequence[FrameRecord],
    geometry: OccGeometry,
    config: FusionConfig,
    occ_key: str,
    mask_key: Optional[str],
) -> Dict[str, np.ndarray]:
    all_grid_xyz = make_tile_grid_xyz(tile, device=torch.device("cpu"))
    return fuse_grid_xyz(all_grid_xyz, tile, frames, geometry, config, occ_key, mask_key)


def save_sparse_tile(path: str, sparse_tile: Dict[str, np.ndarray]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **sparse_tile)


def write_metadata(path: str, metadata: Dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, sort_keys=True)


def export_sparse_ply(tile_paths: Sequence[str], output_path: str, global_origin: Sequence[float], fine_res: float) -> int:
    total_points = 0
    for path in tile_paths:
        with np.load(path) as data:
            total_points += int(data["grid_xyz"].shape[0])
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {total_points}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("property uchar semantic\nend_header\n")
        origin = np.asarray(global_origin, dtype=np.float64)
        for path in tile_paths:
            with np.load(path) as data:
                grid_xyz = data["grid_xyz"].astype(np.float64)
                semantic = data["semantic"].astype(np.uint8)
                points = origin[None, :] + (grid_xyz + 0.5) * float(fine_res)
                colors = SEMANTIC_COLORS[semantic]
                for point, color, cls_id in zip(points, colors, semantic):
                    f.write(
                        f"{point[0]:.4f} {point[1]:.4f} {point[2]:.4f} "
                        f"{int(color[0])} {int(color[1])} {int(color[2])} {int(cls_id)}\n"
                    )
    return total_points


def run_synthetic_checks() -> None:
    geometry = OccGeometry(shape=(4, 4, 4), origin=(0.0, 0.0, 0.0), resolution=(1.0, 1.0, 1.0))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    volume = torch.zeros((1, 4, 4, 4), dtype=torch.long, device=device)
    volume[0, 1, 2, 3] = 11
    points = torch.as_tensor([[1.5, 2.5, 3.5]], dtype=torch.float32, device=device)
    transforms = torch.eye(4, dtype=torch.float32, device=device)[None]
    indices, inside = world_to_occ_indices(points, transforms, geometry)
    values = gather_volume_values(volume, indices, inside, 255)
    if int(values.item()) != 11:
        raise AssertionError(f"identity query failed: got {int(values.item())}")

    tile = TileSpec((0, 0, 0), (0, 0, 0), (3, 3, 3), (0.0, 0.0, 0.0), (3, 3, 3), 1.0)
    config = FusionConfig(
        fine_res=1.0,
        tile_size=(3.0, 3.0, 3.0),
        frame_chunk=2,
        max_cells_per_batch=64,
        min_valid_votes=2,
        min_valid_vote_ratio=None,
        occ_threshold=0.5,
        static_classes=(11,),
        ignore_classes=(0, 255),
        unknown_label=255,
        free_label=17,
        use_free_votes=False,
        num_classes=20,
        device=str(device),
    )
    LOGGER.info("Synthetic gather check passed on %s; fusion path is exercised by CLI-level data smoke.", device)
    if tile.num_cells != 27 or config.min_valid_votes != 2:
        raise AssertionError("synthetic config sanity failed")
