import os
from typing import Optional, Tuple

import cv2
import numpy as np

try:
    from static_occ_palette import SEMANTIC_COLORS
except ImportError:
    from .static_occ_palette import SEMANTIC_COLORS


def convert_nuscenes_path(raw_path: str, dataset_path: str) -> str:
    candidates = [
        raw_path.replace("../data/nuscenes/samples/", dataset_path + "/imgs/"),
        raw_path.replace("../data/nuscenes/sweeps/", dataset_path + "/sweeps/"),
        raw_path.replace("../data/nuscenes/", dataset_path + "/"),
        raw_path,
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return candidates[0]


def project_world_points(
    points_world: np.ndarray,
    global_to_camera: np.ndarray,
    intrinsic: np.ndarray,
    image_width: int,
    image_height: int,
    min_depth: float,
    max_depth: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    points_h = np.concatenate([points_world, np.ones((points_world.shape[0], 1), dtype=np.float64)], axis=1)
    points_cam = (global_to_camera @ points_h.T).T[:, :3]
    depth = points_cam[:, 2]
    valid_depth = (depth > min_depth) & (depth < max_depth)

    uv = np.zeros((points_world.shape[0], 2), dtype=np.float64)
    uv[valid_depth, 0] = intrinsic[0, 0] * points_cam[valid_depth, 0] / depth[valid_depth] + intrinsic[0, 2]
    uv[valid_depth, 1] = intrinsic[1, 1] * points_cam[valid_depth, 1] / depth[valid_depth] + intrinsic[1, 2]
    px = np.floor(uv[:, 0]).astype(np.int64)
    py = np.floor(uv[:, 1]).astype(np.int64)
    valid = valid_depth & (px >= 0) & (px < image_width) & (py >= 0) & (py < image_height)
    return np.stack([px, py], axis=1), depth, valid


def apply_depth_gate(
    pixels: np.ndarray,
    depth: np.ndarray,
    valid: np.ndarray,
    camera_depth: Optional[np.ndarray],
    margin: float,
    mode: str,
    background: float,
) -> np.ndarray:
    if camera_depth is None:
        return valid
    if not np.any(valid):
        return valid

    gated = valid.copy()
    valid_indices = np.flatnonzero(valid)
    px = pixels[valid_indices, 0]
    py = pixels[valid_indices, 1]
    reference_depth = camera_depth[py, px]
    finite_ref = np.isfinite(reference_depth) & (reference_depth > 0.0) & (reference_depth < background - 1e-3)
    if mode == "surface":
        visible = finite_ref & (np.abs(depth[valid_indices] - reference_depth) <= margin)
    else:
        visible = finite_ref & (depth[valid_indices] <= reference_depth + margin)
    gated[valid_indices] = visible
    return gated


def subdivide_voxel_centers(
    points_world: np.ndarray,
    semantic: np.ndarray,
    voxel_size: float,
    subdivisions: int,
) -> Tuple[np.ndarray, np.ndarray]:
    if subdivisions <= 1 or points_world.shape[0] == 0:
        return points_world, semantic
    offsets_1d = ((np.arange(subdivisions, dtype=np.float64) + 0.5) / subdivisions - 0.5) * float(voxel_size)
    offsets = np.stack(np.meshgrid(offsets_1d, offsets_1d, offsets_1d, indexing="ij"), axis=-1).reshape(-1, 3)
    sub_points = points_world[:, None, :] + offsets[None, :, :]
    sub_semantic = np.repeat(semantic, offsets.shape[0])
    return sub_points.reshape(-1, 3), sub_semantic


def update_projection_buffers(
    color_buffer: np.ndarray,
    depth_buffer: np.ndarray,
    pixels: np.ndarray,
    depth: np.ndarray,
    semantic: np.ndarray,
    color_table: np.ndarray = SEMANTIC_COLORS,
) -> int:
    px = pixels[:, 0]
    py = pixels[:, 1]
    linear = py * color_buffer.shape[1] + px
    order = np.lexsort((depth, linear))
    linear_sorted = linear[order]
    first = np.concatenate([[True], linear_sorted[1:] != linear_sorted[:-1]])
    chosen = order[first]

    chosen_px = px[chosen]
    chosen_py = py[chosen]
    chosen_depth = depth[chosen]
    current_depth = depth_buffer[chosen_py, chosen_px]
    closer = chosen_depth < current_depth
    if not np.any(closer):
        return 0

    update_x = chosen_px[closer]
    update_y = chosen_py[closer]
    update_depth = chosen_depth[closer]
    update_semantic = semantic[chosen[closer]]
    depth_buffer[update_y, update_x] = update_depth
    safe_semantic = np.clip(update_semantic.astype(np.int64), 0, color_table.shape[0] - 1)
    color_buffer[update_y, update_x] = color_table[safe_semantic]
    return int(update_x.shape[0])


def make_overlay(rgb: np.ndarray, color_buffer: np.ndarray, depth_buffer: np.ndarray, alpha: float, point_radius: int) -> np.ndarray:
    mask = np.isfinite(depth_buffer)
    colors = color_buffer.copy()
    if point_radius > 0 and np.any(mask):
        kernel_size = point_radius * 2 + 1
        kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
        mask_u8 = mask.astype(np.uint8)
        dilated_mask = cv2.dilate(mask_u8, kernel, iterations=1).astype(bool)
        colors = cv2.dilate(colors, kernel, iterations=1)
        mask = dilated_mask

    overlay = rgb.copy().astype(np.float32)
    overlay[mask] = overlay[mask] * (1.0 - alpha) + colors[mask].astype(np.float32) * alpha
    return np.clip(overlay, 0, 255).astype(np.uint8)
