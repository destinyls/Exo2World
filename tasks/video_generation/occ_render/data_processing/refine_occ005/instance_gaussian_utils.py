import json
import logging
import os
from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Sequence, Tuple

import cv2
import numpy as np

try:
    from occ005_constants import OCC_CAMERA_INDEX, OCC_CAMERA_INDEX_ORDER, SEMANTIC_COLORS
    from occ_label_mapping import map_nuscenes_category_to_occ
except ImportError:
    from .occ005_constants import OCC_CAMERA_INDEX, OCC_CAMERA_INDEX_ORDER, SEMANTIC_COLORS
    from .occ_label_mapping import map_nuscenes_category_to_occ


LOGGER = logging.getLogger(__name__)
BOX_COLOR_SEMANTIC_FLAT = "semantic_flat"
BOX_COLOR_SEMANTIC_SHADED = "semantic_shaded"
BOX_COLOR_SEMANTIC_FRONTNESS = "semantic_frontness"
BOX_COLOR_SEMANTIC_FRONTNESS_STRONG = "semantic_frontness_strong"
BOX_COLOR_SEMANTIC_FRONTNESS_STRONG_LIGHT = "semantic_frontness_strong_light"
BOX_COLOR_MODES = (
    BOX_COLOR_SEMANTIC_FLAT,
    BOX_COLOR_SEMANTIC_SHADED,
    BOX_COLOR_SEMANTIC_FRONTNESS,
    BOX_COLOR_SEMANTIC_FRONTNESS_STRONG,
    BOX_COLOR_SEMANTIC_FRONTNESS_STRONG_LIGHT,
)

CAM_NAMES = list(OCC_CAMERA_INDEX_ORDER)
CAM_DICT = dict(OCC_CAMERA_INDEX)

CLASS_COLORS = {
    "barrier": tuple(int(v) for v in SEMANTIC_COLORS[1]),
    "bicycle": tuple(int(v) for v in SEMANTIC_COLORS[2]),
    "bus": tuple(int(v) for v in SEMANTIC_COLORS[3]),
    "car": tuple(int(v) for v in SEMANTIC_COLORS[4]),
    "construction_vehicle": tuple(int(v) for v in SEMANTIC_COLORS[5]),
    "motorcycle": tuple(int(v) for v in SEMANTIC_COLORS[6]),
    "pedestrian": tuple(int(v) for v in SEMANTIC_COLORS[7]),
    "traffic_cone": tuple(int(v) for v in SEMANTIC_COLORS[8]),
    "trailer": tuple(int(v) for v in SEMANTIC_COLORS[9]),
    "truck": tuple(int(v) for v in SEMANTIC_COLORS[10]),
}


@dataclass(frozen=True)
class RenderConfig:
    image_height: int
    image_width: int
    grid_resolution: int
    point_radius: int
    min_depth: float
    max_depth: float
    alpha_scale: float
    semantic_weight: float
    box_frame: str
    box_size_order: str
    render_mode: str = "analytic"
    yaw_offset_deg: float = 90.0
    draw_boxes: bool = False
    draw_box_heading: bool = False
    box_line_thickness: int = 2
    front_axis_sign: int = -1
    color_mode: str = BOX_COLOR_SEMANTIC_SHADED


def quaternion_to_rotation_matrix(quaternion: Sequence[float]) -> np.ndarray:
    q = np.asarray(quaternion, dtype=np.float64)
    if q.shape[0] != 4:
        raise ValueError(f"Expected quaternion with 4 values, got shape {q.shape}")

    norm = np.linalg.norm(q)
    if norm < 1e-8:
        return np.eye(3, dtype=np.float64)

    w, x, y, z = q / norm
    return np.array(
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


def rotation_z(yaw: float) -> np.ndarray:
    cos_yaw = np.cos(yaw)
    sin_yaw = np.sin(yaw)
    return np.array(
        [[cos_yaw, -sin_yaw, 0.0], [sin_yaw, cos_yaw, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def normalize_class_name(name: object) -> str:
    if isinstance(name, bytes):
        name = name.decode("utf-8")
    return str(name).split(".")[-1]


def class_color(name: object) -> np.ndarray:
    category = map_nuscenes_category_to_occ(str(name))
    if 0 <= category.semantic_id < SEMANTIC_COLORS.shape[0]:
        return SEMANTIC_COLORS[category.semantic_id].astype(np.float64)
    return np.asarray(CLASS_COLORS.get(normalize_class_name(name), (220, 220, 220)), dtype=np.float64)


def is_occ_renderable_box(name: object) -> bool:
    category = map_nuscenes_category_to_occ(str(name))
    return bool(category.is_dynamic or category.is_static)


def box_frontness_colors(name: object, frontness: np.ndarray, render_cfg: RenderConfig) -> np.ndarray:
    base = class_color(name)
    if render_cfg.color_mode == BOX_COLOR_SEMANTIC_FLAT:
        return np.repeat(base[None, :], frontness.shape[0], axis=0)
    if render_cfg.color_mode in (BOX_COLOR_SEMANTIC_SHADED, BOX_COLOR_SEMANTIC_FRONTNESS):
        rear = base * 0.55
        front = base * 0.65 + 255.0 * 0.35
        return rear[None, :] * (1.0 - frontness[:, None]) + front[None, :] * frontness[:, None]
    if render_cfg.color_mode == BOX_COLOR_SEMANTIC_FRONTNESS_STRONG:
        frontness = np.clip(frontness, 0.0, 1.0)
        frontness = frontness * frontness * (3.0 - 2.0 * frontness)
        rear = base * 0.22
        front = np.clip(base * 0.88 + 255.0 * 0.12, 0.0, 255.0)
        return rear[None, :] * (1.0 - frontness[:, None]) + front[None, :] * frontness[:, None]
    if render_cfg.color_mode == BOX_COLOR_SEMANTIC_FRONTNESS_STRONG_LIGHT:
        frontness = np.clip(frontness, 0.0, 1.0)
        frontness = frontness * frontness * (3.0 - 2.0 * frontness)
        rear = base * 0.16
        front = np.clip(base * 1.08 + 255.0 * 0.28, 0.0, 255.0)
        return rear[None, :] * (1.0 - frontness[:, None]) + front[None, :] * frontness[:, None]
    raise ValueError(f"Unsupported box Gaussian color_mode: {render_cfg.color_mode}")


def parse_box_dimensions(box: np.ndarray, box_size_order: str) -> Tuple[float, float, float]:
    first, second, height = [float(v) for v in box[3:6]]
    if box_size_order == "lwh":
        length, width = first, second
    elif box_size_order == "wlh":
        width, length = first, second
    else:
        length = max(first, second)
        width = min(first, second)
    return max(length, 0.05), max(width, 0.05), max(height, 0.05)


def box_yaw(box: np.ndarray, render_cfg: RenderConfig) -> float:
    return float(box[6]) + np.deg2rad(render_cfg.yaw_offset_deg)


def apply_front_axis_sign(frontness: np.ndarray, render_cfg: RenderConfig) -> np.ndarray:
    if render_cfg.front_axis_sign >= 0:
        return frontness
    return 1.0 - frontness


def build_unit_ellipsoid_grid(resolution: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.linspace(-1.0, 1.0, resolution, dtype=np.float64)
    grid = np.stack(np.meshgrid(values, values, values, indexing="ij"), axis=-1).reshape(-1, 3)
    radius_sq = np.sum(grid * grid, axis=1)
    mask = radius_sq <= 1.0
    grid = grid[mask]
    density = np.exp(-2.0 * radius_sq[mask])
    frontness = (grid[:, 0] + 1.0) * 0.5
    return grid, density, frontness


def transform_points(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    homogeneous = np.concatenate([points, np.ones((points.shape[0], 1), dtype=np.float64)], axis=1)
    return (transform @ homogeneous.T).T[:, :3]


def camera_intrinsic_matrix(cam_info: Dict) -> np.ndarray:
    intrinsic = cam_info.get("camera_intrinsics")
    if intrinsic is None:
        intrinsic = cam_info.get("cam_intrinsic")
    if intrinsic is None:
        raise KeyError("Expected camera_intrinsics or cam_intrinsic in camera info.")
    return np.asarray(intrinsic, dtype=np.float64).copy()


def project_points(
    points_ego: np.ndarray,
    cam_info: Dict,
    image_width: int,
    image_height: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    cam_to_ego = make_transform(cam_info["sensor2ego_rotation"], cam_info["sensor2ego_translation"])
    points_cam = transform_points(points_ego, np.linalg.inv(cam_to_ego))
    depth = points_cam[:, 2]

    intrinsic = camera_intrinsic_matrix(cam_info)
    source_width = float(cam_info.get("image_width") or 1600)
    source_height = float(cam_info.get("image_height") or 900)
    intrinsic[0, :] *= image_width / source_width
    intrinsic[1, :] *= image_height / source_height

    valid_depth = depth > 1e-4
    uv = np.zeros((points_cam.shape[0], 2), dtype=np.float64)
    uv[valid_depth, 0] = intrinsic[0, 0] * points_cam[valid_depth, 0] / depth[valid_depth] + intrinsic[0, 2]
    uv[valid_depth, 1] = intrinsic[1, 1] * points_cam[valid_depth, 1] / depth[valid_depth] + intrinsic[1, 2]

    valid_image = (
        valid_depth
        & (uv[:, 0] >= 0.0)
        & (uv[:, 0] < image_width)
        & (uv[:, 1] >= 0.0)
        & (uv[:, 1] < image_height)
    )
    return uv, depth, valid_image


def depth_to_brightness(depth: np.ndarray, min_depth: float, max_depth: float) -> np.ndarray:
    clipped = np.clip(depth, min_depth, max_depth)
    inv_depth = 1.0 / clipped
    inv_min = 1.0 / max_depth
    inv_max = 1.0 / min_depth
    normalized = (inv_depth - inv_min) / max(inv_max - inv_min, 1e-6)
    return 0.52 + 0.48 * np.clip(normalized, 0.0, 1.0)


def build_box_gaussian_points(
    box: np.ndarray,
    name: object,
    unit_grid: np.ndarray,
    density: np.ndarray,
    frontness: np.ndarray,
    render_cfg: RenderConfig,
    lidar_to_ego: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if box.shape[0] < 7:
        raise ValueError(f"Expected box with at least 7 values, got shape {box.shape}")

    center = box[:3].astype(np.float64)
    length, width, height = parse_box_dimensions(box, render_cfg.box_size_order)
    local_scale = np.asarray([length * 0.5, width * 0.5, height * 0.5], dtype=np.float64)
    box_points = (unit_grid * local_scale[None, :]) @ rotation_z(box_yaw(box, render_cfg)).T + center[None, :]

    if render_cfg.box_frame == "lidar":
        if lidar_to_ego is None:
            raise ValueError("lidar_to_ego is required when box_frame='lidar'")
        points_ego = transform_points(box_points, lidar_to_ego)
    else:
        points_ego = box_points

    signed_frontness = apply_front_axis_sign(frontness, render_cfg)
    colors = box_frontness_colors(name, signed_frontness, render_cfg)
    alpha = np.clip(density * render_cfg.alpha_scale, 0.0, 1.0)
    return points_ego, colors, alpha


def draw_soft_points(
    frame: np.ndarray,
    uv: np.ndarray,
    depth: np.ndarray,
    colors: np.ndarray,
    alpha: np.ndarray,
    render_cfg: RenderConfig,
) -> None:
    radius = max(int(render_cfg.point_radius), 1)
    yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    disk = (xx * xx + yy * yy) <= radius * radius
    soft_mask = np.exp(-0.65 * (xx * xx + yy * yy) / max(radius * radius, 1.0)) * disk

    height, width = frame.shape[:2]
    if render_cfg.color_mode == BOX_COLOR_SEMANTIC_SHADED:
        brightness = depth_to_brightness(depth, render_cfg.min_depth, render_cfg.max_depth)
    else:
        brightness = np.ones((depth.shape[0],), dtype=np.float64)

    for point_idx in np.argsort(depth)[::-1]:
        x = int(round(uv[point_idx, 0]))
        y = int(round(uv[point_idx, 1]))
        x0 = max(x - radius, 0)
        x1 = min(x + radius + 1, width)
        y0 = max(y - radius, 0)
        y1 = min(y + radius + 1, height)
        if x0 >= x1 or y0 >= y1:
            continue

        mask_x0 = x0 - (x - radius)
        mask_y0 = y0 - (y - radius)
        mask = soft_mask[mask_y0 : mask_y0 + (y1 - y0), mask_x0 : mask_x0 + (x1 - x0)]
        local_alpha = alpha[point_idx] * mask
        if np.max(local_alpha) <= 1e-4:
            continue

        color = colors[point_idx] * brightness[point_idx]
        roi = frame[y0:y1, x0:x1]
        roi *= 1.0 - local_alpha[..., None]
        roi += color[None, None, :] * local_alpha[..., None]


def render_gaussian_frame(
    item_data: Dict,
    cam_name: str,
    render_cfg: RenderConfig,
    unit_grid: np.ndarray,
    density: np.ndarray,
    frontness: np.ndarray,
    background: Optional[np.ndarray] = None,
) -> np.ndarray:
    if background is None:
        frame = np.full((render_cfg.image_height, render_cfg.image_width, 3), 255.0, dtype=np.float64)
    else:
        frame = background.astype(np.float64) * render_cfg.semantic_weight

    boxes = np.asarray(item_data.get("gt_boxes", []), dtype=np.float64)
    names = item_data.get("gt_names", [])
    if boxes.size == 0:
        return np.clip(frame, 0.0, 255.0).astype(np.uint8)
    if boxes.ndim == 1:
        boxes = boxes[None, :]
    if len(names) < boxes.shape[0]:
        names = list(names) + ["unknown"] * (boxes.shape[0] - len(names))
    valid_flags = item_data.get("valid_flag", np.ones((boxes.shape[0],), dtype=bool))

    lidar_to_ego = None
    if render_cfg.box_frame == "lidar":
        lidar_to_ego = make_transform(item_data["lidar2ego_rotation"], item_data["lidar2ego_translation"])

    projected = []
    for box, name, is_valid in zip(boxes, names, valid_flags):
        if not bool(is_valid) or not np.all(np.isfinite(box[:7])):
            continue
        if not is_occ_renderable_box(name):
            continue
        points_ego, colors, alpha = build_box_gaussian_points(
            box, name, unit_grid, density, frontness, render_cfg, lidar_to_ego
        )
        uv, depth, valid = project_points(
            points_ego,
            item_data["cams"][cam_name],
            render_cfg.image_width,
            render_cfg.image_height,
        )
        valid &= depth >= render_cfg.min_depth
        valid &= depth <= render_cfg.max_depth
        if np.any(valid):
            projected.append((uv[valid], depth[valid], colors[valid], alpha[valid]))

    if len(projected) == 0:
        return np.clip(frame, 0.0, 255.0).astype(np.uint8)

    uv_all = np.concatenate([item[0] for item in projected], axis=0)
    depth_all = np.concatenate([item[1] for item in projected], axis=0)
    colors_all = np.concatenate([item[2] for item in projected], axis=0)
    alpha_all = np.concatenate([item[3] for item in projected], axis=0)
    draw_soft_points(frame, uv_all, depth_all, colors_all, alpha_all, render_cfg)
    return np.clip(frame, 0.0, 255.0).astype(np.uint8)


def colorize_one_semantic_view(sem_mv: np.ndarray, cam_name: str) -> np.ndarray:
    sem = sem_mv[CAM_DICT[cam_name]].astype(np.int64)
    frame = np.zeros((*sem.shape, 3), dtype=np.uint8)
    valid = (sem >= 0) & (sem < SEMANTIC_COLORS.shape[0])
    frame[valid] = SEMANTIC_COLORS[sem[valid]]
    return np.ascontiguousarray(frame)


def write_repeated_frame(writer: cv2.VideoWriter, frame: np.ndarray, repeat: int) -> None:
    frame = cv2.cvtColor(np.ascontiguousarray(frame.astype(np.uint8)), cv2.COLOR_RGB2BGR)
    for _ in range(repeat):
        writer.write(frame)


def open_writers(save_folder: str, scene_idx: int, prefix: str, render_cfg: RenderConfig, fps: int) -> Dict[str, cv2.VideoWriter]:
    writers = {}
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    for cam_name in CAM_NAMES:
        save_path = os.path.join(save_folder, f"{prefix}_{scene_idx:06d}_{cam_name}.mp4")
        writer = cv2.VideoWriter(save_path, fourcc, fps, (render_cfg.image_width, render_cfg.image_height))
        if not writer.isOpened():
            raise RuntimeError(f"Failed to open VideoWriter: {save_path}")
        writers[cam_name] = writer
    return writers


def close_writers(writers: Dict[str, cv2.VideoWriter]) -> None:
    for writer in writers.values():
        writer.release()


def scene_outputs_exist(save_folder: str, scene_idx: int, prefix: str) -> bool:
    return all(os.path.exists(os.path.join(save_folder, f"{prefix}_{scene_idx:06d}_{cam}.mp4")) for cam in CAM_NAMES)


def save_meta_json(save_folder: str, scene_indices: Iterable[int], control_prefix: str, meta_name: str) -> None:
    meta = []
    for scene_idx in scene_indices:
        item = {"text": "", "type": "video"}
        for cam_name in CAM_NAMES:
            item[f"file_path_{cam_name}"] = f"RGB_{scene_idx:06d}_{cam_name}.mp4"
            item[f"control_file_path_{cam_name}"] = f"{control_prefix}_{scene_idx:06d}_{cam_name}.mp4"
        meta.append(item)

    meta_path = os.path.join(save_folder, meta_name)
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    LOGGER.info("Saved meta file: %s", meta_path)
