#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np


CURRENT_DIR = Path(__file__).resolve().parent
REFINE_DIR = CURRENT_DIR.parent
if str(REFINE_DIR) not in sys.path:
    sys.path.insert(0, str(REFINE_DIR))

from occ005_constants import SEMANTIC_COLORS, SURROUND_CAMERA_ROWS


LOGGER = logging.getLogger(__name__)
SURROUND_LAYOUT: Tuple[Tuple[str, ...], ...] = SURROUND_CAMERA_ROWS
DEFAULT_ROWS = ("rgb", "semantic", "overlay", "depth")
VIDEO_ROW_META_KEYS = {
    "box_gaussian": "box_gaussian_file_path_{cam}",
    "box_gaussian_shaded": "box_gaussian_shaded_file_path_{cam}",
    "box_overlay": "box_gaussian_file_path_{cam}",
    "box_shaded_overlay": "box_gaussian_shaded_file_path_{cam}",
    "occ_box_overlay": "box_gaussian_file_path_{cam}",
}


@dataclass(frozen=True)
class VideoInfo:
    path: str
    frame_count: int
    fps: float
    width: int
    height: int


@dataclass(frozen=True)
class DepthInfo:
    path: str
    depth: np.ndarray
    valid_mask: Optional[np.ndarray]
    min_depth: float
    max_depth: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Visualize GenieDrive OCC005 training conditions: RGB videos, "
            "accumulated semantic OCC videos, and raw accumulated depth npz."
        )
    )
    parser.add_argument("--condition_dir", type=str, required=True)
    parser.add_argument("--meta_name", type=str, default="auto")
    parser.add_argument("--item_index", type=int, default=0)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--cams", nargs="+", default=list(required_surround_cameras()))
    parser.add_argument(
        "--rows",
        nargs="+",
        default=list(DEFAULT_ROWS),
        choices=(
            "rgb",
            "semantic",
            "overlay",
            "depth",
            "box_gaussian",
            "box_gaussian_shaded",
            "box_overlay",
            "box_shaded_overlay",
            "occ_box_overlay",
        ),
    )
    parser.add_argument("--frame_indices", type=str, default="0,60,120,180,-1")
    parser.add_argument("--make_video", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--video_name", type=str, default="training_occ005_condition_preview.mp4")
    parser.add_argument(
        "--video_codec",
        type=str,
        default="avc1",
        help="OpenCV fourcc for preview mp4. Use avc1/H264 for player compatibility; falls back to mp4v if unavailable.",
    )
    parser.add_argument("--video_stride", type=int, default=1)
    parser.add_argument("--max_video_frames", type=int, default=0)
    parser.add_argument("--fps", type=float, default=12.0)
    parser.add_argument(
        "--transcode_h264",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Transcode the preview video with ffmpeg/libx264 for browser-compatible MP4 playback.",
    )
    parser.add_argument("--h264_crf", type=int, default=20)
    parser.add_argument("--h264_preset", type=str, default="veryfast")
    parser.add_argument("--tile_width", type=int, default=800)
    parser.add_argument("--label_height", type=int, default=28)
    parser.add_argument("--section_label_height", type=int, default=32)
    parser.add_argument("--overlay_alpha", type=float, default=0.45)
    parser.add_argument("--box_overlay_alpha", type=float, default=0.55)
    parser.add_argument("--draw_frame_number", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--frame_number_prefix", type=str, default="frame")
    parser.add_argument("--overlay_ignore_class_ids", type=str, default="0,17,18,19,255")
    parser.add_argument("--semantic_ignore_class_ids", type=str, default="0,17,18,19,255")
    parser.add_argument("--hide_ignored_semantic", action="store_true")
    parser.add_argument("--semantic_class_distance_threshold", type=float, default=55.0)
    parser.add_argument("--depth_colormap", choices=("grayscale", "turbo", "raw"), default="grayscale")
    parser.add_argument("--depth_mapping", choices=("linear", "log", "sqrt", "inverse"), default="log")
    parser.add_argument("--depth_min", type=float, default=None)
    parser.add_argument("--depth_max", type=float, default=None)
    parser.add_argument("--save_row_samples", action="store_true")
    parser.add_argument("--summary_name", type=str, default="visualization_summary.json")
    return parser.parse_args()


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def required_surround_cameras() -> List[str]:
    return [cam for row in SURROUND_LAYOUT for cam in row]


def resolve_meta_path(condition_dir: str, meta_name: str) -> str:
    if meta_name != "auto":
        path = os.path.join(condition_dir, meta_name)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Meta file does not exist: {path}")
        return path
    for candidate in ("meta_occ005.json", "meta.json"):
        path = os.path.join(condition_dir, candidate)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"Cannot find meta_occ005.json or meta.json in {condition_dir}")


def load_meta_item(condition_dir: str, meta_name: str, item_index: int) -> Dict[str, str]:
    meta_path = resolve_meta_path(condition_dir, meta_name)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    if not isinstance(meta, list) or not meta:
        raise ValueError(f"Expected non-empty list meta file: {meta_path}")
    if item_index < 0 or item_index >= len(meta):
        raise IndexError(f"item_index={item_index} out of range 0..{len(meta) - 1}")
    item = meta[item_index]
    if not isinstance(item, dict):
        raise ValueError(f"Expected meta item to be a dict, got {type(item)}")
    LOGGER.info("Loaded meta item %d from %s", item_index, meta_path)
    return item


def resolve_data_path(condition_dir: str, value: str) -> str:
    return value if os.path.isabs(value) else os.path.join(condition_dir, value)


def probe_video(path: str) -> VideoInfo:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Video does not exist: {path}")
    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {path}")
        return VideoInfo(
            path=path,
            frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            fps=float(cap.get(cv2.CAP_PROP_FPS)),
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
    finally:
        cap.release()


def load_depth(path: str, depth_min: Optional[float], depth_max: Optional[float]) -> DepthInfo:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Depth npz does not exist: {path}")
    with np.load(path) as data:
        depth = np.asarray(data["depth"])
        valid_mask = np.asarray(data["valid_mask"], dtype=bool) if "valid_mask" in data else None
        file_min = float(data["min_depth"]) if "min_depth" in data else 0.1
        file_max = float(data["max_depth"]) if "max_depth" in data else 80.0
    if depth.ndim != 3:
        raise ValueError(f"Expected depth shape T x H x W, got {depth.shape} from {path}")
    return DepthInfo(
        path=path,
        depth=depth,
        valid_mask=valid_mask,
        min_depth=file_min if depth_min is None else float(depth_min),
        max_depth=file_max if depth_max is None else float(depth_max),
    )


def open_captures(paths: Mapping[str, str]) -> Dict[str, cv2.VideoCapture]:
    captures: Dict[str, cv2.VideoCapture] = {}
    for name, path in paths.items():
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video for {name}: {path}")
        captures[name] = cap
    return captures


def close_captures(captures: Mapping[str, cv2.VideoCapture]) -> None:
    for cap in captures.values():
        cap.release()


def read_video_frame(cap: cv2.VideoCapture, frame_index: int, path: str) -> np.ndarray:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
    ok, frame_bgr = cap.read()
    if not ok or frame_bgr is None:
        raise RuntimeError(f"Failed to read frame {frame_index} from {path}")
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)


def normalize_depth(depth: np.ndarray, min_depth: float, max_depth: float, mapping: str) -> np.ndarray:
    if max_depth <= min_depth:
        raise ValueError(f"Expected max_depth > min_depth, got {min_depth} and {max_depth}")
    depth_map = np.asarray(depth, dtype=np.float32)
    depth_map = np.nan_to_num(depth_map, nan=max_depth, posinf=max_depth, neginf=min_depth)
    depth_map = np.clip(depth_map, min_depth, max_depth)
    if mapping == "linear":
        norm = (depth_map - min_depth) / max(max_depth - min_depth, 1e-8)
    elif mapping == "log":
        norm = (np.log(depth_map) - np.log(min_depth)) / max(np.log(max_depth) - np.log(min_depth), 1e-8)
    elif mapping == "sqrt":
        norm = np.sqrt((depth_map - min_depth) / max(max_depth - min_depth, 1e-8))
    elif mapping == "inverse":
        inv = 1.0 / np.maximum(depth_map, min_depth)
        norm = 1.0 - (inv - 1.0 / max_depth) / max(1.0 / min_depth - 1.0 / max_depth, 1e-8)
    else:
        raise ValueError(f"Unsupported depth mapping: {mapping}")
    return np.clip(norm, 0.0, 1.0).astype(np.float32, copy=False)


def colorize_depth_frame(depth_info: DepthInfo, frame_index: int, colormap: str, mapping: str) -> np.ndarray:
    depth = depth_info.depth[frame_index]
    valid_mask = depth_info.valid_mask[frame_index] if depth_info.valid_mask is not None else None
    norm = normalize_depth(depth, depth_info.min_depth, depth_info.max_depth, mapping)
    if colormap == "grayscale":
        image = np.repeat(((1.0 - norm) * 255.0).round().astype(np.uint8)[..., None], 3, axis=-1)
    elif colormap == "turbo":
        depth_u8 = (norm * 255.0).round().astype(np.uint8)
        image = cv2.cvtColor(cv2.applyColorMap(depth_u8, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    elif colormap == "raw":
        inv = 1.0 - normalize_depth(depth, depth_info.min_depth, depth_info.max_depth, "inverse")
        log = 1.0 - normalize_depth(depth, depth_info.min_depth, depth_info.max_depth, "log")
        valid = np.ones_like(inv) if valid_mask is None else valid_mask.astype(np.float32)
        image = np.stack([inv, log, valid], axis=-1)
        image = (np.clip(image, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    else:
        raise ValueError(f"Unsupported depth colormap: {colormap}")
    if valid_mask is not None:
        image[~valid_mask] = 0
    return image


def resize_tile(image: np.ndarray, tile_width: int) -> np.ndarray:
    if tile_width <= 0 or image.shape[1] == tile_width:
        return image
    tile_height = max(1, int(round(image.shape[0] * tile_width / image.shape[1])))
    return cv2.resize(image, (tile_width, tile_height), interpolation=cv2.INTER_AREA)


def add_label_strip(image: np.ndarray, label: str, label_height: int, font_scale: float = 0.55) -> np.ndarray:
    if label_height <= 0:
        return image
    strip = np.zeros((label_height, image.shape[1], 3), dtype=np.uint8)
    baseline = max(18, label_height - 9)
    cv2.putText(strip, label, (10, baseline), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (235, 235, 235), 1, cv2.LINE_AA)
    return np.concatenate([strip, image], axis=0)


def make_surround(camera_frames: Mapping[str, np.ndarray], cams: Sequence[str], tile_width: int, label_height: int) -> np.ndarray:
    missing = [cam for cam in cams if cam not in camera_frames]
    if missing:
        raise KeyError(f"Missing camera frames: {missing}")
    rows: List[np.ndarray] = []
    for layout_row in SURROUND_LAYOUT:
        row_cams = [cam for cam in layout_row if cam in cams]
        tiles = [add_label_strip(resize_tile(camera_frames[cam], tile_width), cam, label_height) for cam in row_cams]
        target_h = max(tile.shape[0] for tile in tiles)
        target_w = tiles[0].shape[1]
        normalized = [
            cv2.resize(tile, (target_w, target_h), interpolation=cv2.INTER_AREA) if tile.shape[:2] != (target_h, target_w) else tile
            for tile in tiles
        ]
        rows.append(np.concatenate(normalized, axis=1))
    target_w = max(row.shape[1] for row in rows)
    normalized_rows = [
        cv2.copyMakeBorder(row, 0, 0, 0, target_w - row.shape[1], cv2.BORDER_CONSTANT, value=(0, 0, 0))
        for row in rows
    ]
    return np.concatenate(normalized_rows, axis=0)


def parse_int_set(spec: str) -> set[int]:
    values: set[int] = set()
    for raw in str(spec).split(","):
        raw = raw.strip()
        if raw:
            values.add(int(raw))
    return values


def semantic_ignored_mask(
    semantic: np.ndarray,
    ignore_class_ids: set[int],
    max_distance: float,
) -> np.ndarray:
    class_ids = [class_id for class_id in ignore_class_ids if 0 <= class_id < len(SEMANTIC_COLORS)]
    if not class_ids:
        return np.zeros(semantic.shape[:2], dtype=bool)

    flat = semantic.reshape(-1, 3).astype(np.float32, copy=False)
    palette = SEMANTIC_COLORS[class_ids].astype(np.float32)
    min_distance_sq = np.full(flat.shape[0], np.inf, dtype=np.float32)
    chunk_size = 1_000_000
    for start in range(0, flat.shape[0], chunk_size):
        end = min(start + chunk_size, flat.shape[0])
        diff = flat[start:end, None, :] - palette[None, :, :]
        distance_sq = np.sum(diff * diff, axis=-1)
        min_distance_sq[start:end] = np.min(distance_sq, axis=1)
    return min_distance_sq.reshape(semantic.shape[:2]) <= float(max_distance) ** 2


def semantic_foreground_mask(semantic: np.ndarray, ignore_class_ids: set[int], max_distance: float) -> np.ndarray:
    mask = np.sum(semantic, axis=-1) > 5
    if ignore_class_ids:
        mask &= ~semantic_ignored_mask(semantic, ignore_class_ids, max_distance)
    return mask


def hide_ignored_semantic_pixels(semantic: np.ndarray, ignore_class_ids: set[int], max_distance: float) -> np.ndarray:
    filtered = semantic.copy()
    if ignore_class_ids:
        filtered[semantic_ignored_mask(semantic, ignore_class_ids, max_distance)] = 0
    return filtered


def blend_overlay(
    rgb: np.ndarray,
    semantic: np.ndarray,
    alpha: float,
    ignore_class_ids: set[int],
    max_distance: float,
) -> np.ndarray:
    rgb_f = rgb.astype(np.float32)
    if semantic.shape[:2] != rgb.shape[:2]:
        semantic = cv2.resize(semantic, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
    sem_f = semantic.astype(np.float32)
    mask = semantic_foreground_mask(semantic, ignore_class_ids, max_distance)
    blended = rgb_f.copy()
    blended[mask] = (1.0 - alpha) * rgb_f[mask] + alpha * sem_f[mask]
    return np.clip(blended, 0, 255).astype(np.uint8)


def blend_condition_overlay(rgb: np.ndarray, condition: np.ndarray, alpha: float) -> np.ndarray:
    rgb_f = rgb.astype(np.float32)
    if condition.shape[:2] != rgb.shape[:2]:
        condition = cv2.resize(condition, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
    cond_f = condition.astype(np.float32)
    mask = condition_foreground_mask(condition)
    blended = rgb_f.copy()
    blended[mask] = (1.0 - alpha) * rgb_f[mask] + alpha * cond_f[mask]
    return np.clip(blended, 0, 255).astype(np.uint8)


def condition_foreground_mask(condition: np.ndarray) -> np.ndarray:
    """Infer foreground for condition videos with black or white backgrounds."""
    corner_patches = [
        condition[:8, :8],
        condition[:8, -8:],
        condition[-8:, :8],
        condition[-8:, -8:],
    ]
    corner_mean = float(np.mean([patch.mean() for patch in corner_patches if patch.size > 0]))
    if corner_mean > 200.0:
        distance_from_white = np.max(
            np.abs(condition.astype(np.int16) - 255),
            axis=-1,
        )
        return distance_from_white > 12
    return np.sum(condition.astype(np.uint16), axis=-1) > 5


def blend_occ_box_overlay(
    rgb: np.ndarray,
    semantic: np.ndarray,
    box_condition: np.ndarray,
    semantic_alpha: float,
    box_alpha: float,
    ignore_class_ids: set[int],
    max_distance: float,
) -> np.ndarray:
    semantic_overlay = blend_overlay(
        rgb,
        semantic,
        semantic_alpha,
        ignore_class_ids,
        max_distance,
    )
    if box_condition.shape[:2] != rgb.shape[:2]:
        box_condition = cv2.resize(box_condition, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
    mask = condition_foreground_mask(box_condition)
    overlay_f = semantic_overlay.astype(np.float32)
    box_f = box_condition.astype(np.float32)
    overlay_f[mask] = (1.0 - box_alpha) * overlay_f[mask] + box_alpha * box_f[mask]
    return np.clip(overlay_f, 0, 255).astype(np.uint8)


def draw_frame_number(image: np.ndarray, frame_index: int, args: argparse.Namespace) -> np.ndarray:
    if not args.draw_frame_number:
        return image
    labeled = image.copy()
    label = f"{args.frame_number_prefix} {frame_index}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.0
    thickness = 2
    text_size, baseline = cv2.getTextSize(label, font, font_scale, thickness)
    pad = 12
    x0 = max(0, labeled.shape[1] - text_size[0] - 2 * pad)
    y0 = 0
    x1 = labeled.shape[1]
    y1 = text_size[1] + baseline + 2 * pad
    cv2.rectangle(labeled, (x0, y0), (x1, y1), (0, 0, 0), -1)
    cv2.putText(
        labeled,
        label,
        (x0 + pad, y0 + pad + text_size[1]),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )
    return labeled


def section_title(row_name: str) -> str:
    labels = {
        "rgb": "RGB Video",
        "semantic": "Accumulated OCC005 Semantic Condition",
        "overlay": "RGB + Accumulated OCC005 Semantic Overlay",
        "depth": "Accumulated OCC005 Raw Depth",
        "box_gaussian": "Box Gaussian OCC005 Condition",
        "box_gaussian_shaded": "Box Gaussian OCC005 Shaded Condition",
        "box_overlay": "RGB + Box Gaussian OCC005 Overlay",
        "box_shaded_overlay": "RGB + Box Gaussian OCC005 Shaded Overlay",
        "occ_box_overlay": "RGB + Accumulated OCC005 Semantic + Box Gaussian Overlay",
    }
    return labels[row_name]


def write_image(path: str, image: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not cv2.imwrite(path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
        raise RuntimeError(f"Failed to write image: {path}")


def build_paths(
    condition_dir: str,
    meta_item: Mapping[str, str],
    cams: Sequence[str],
    need_depth: bool,
) -> Tuple[Dict[str, str], Dict[str, str], Dict[str, str]]:
    rgb_paths: Dict[str, str] = {}
    semantic_paths: Dict[str, str] = {}
    depth_paths: Dict[str, str] = {}
    for cam in cams:
        rgb_paths[cam] = resolve_data_path(condition_dir, meta_item[f"file_path_{cam}"])
        semantic_paths[cam] = resolve_data_path(condition_dir, meta_item[f"control_file_path_{cam}"])
        if need_depth:
            depth_paths[cam] = resolve_data_path(condition_dir, meta_item[f"depth_raw_file_path_{cam}"])
    return rgb_paths, semantic_paths, depth_paths


def build_extra_video_paths(
    condition_dir: str,
    meta_item: Mapping[str, str],
    cams: Sequence[str],
    rows: Sequence[str],
) -> Dict[str, Dict[str, str]]:
    extra_paths: Dict[str, Dict[str, str]] = {}
    for row_name in rows:
        key_template = VIDEO_ROW_META_KEYS.get(row_name)
        if key_template is None:
            continue
        row_paths: Dict[str, str] = {}
        for cam in cams:
            key = key_template.format(cam=cam)
            if key not in meta_item:
                raise KeyError(f"Requested row {row_name!r}, but meta item is missing {key!r}.")
            row_paths[cam] = resolve_data_path(condition_dir, meta_item[key])
        extra_paths[row_name] = row_paths
    return extra_paths


def collect_infos(paths: Mapping[str, str], depth_paths: Mapping[str, str], args: argparse.Namespace) -> Tuple[Dict[str, VideoInfo], Dict[str, DepthInfo]]:
    video_infos = {name: probe_video(path) for name, path in paths.items()}
    depth_infos = {cam: load_depth(path, args.depth_min, args.depth_max) for cam, path in depth_paths.items()}
    return video_infos, depth_infos


def parse_frame_indices(spec: str, total_frames: int) -> List[int]:
    indices: List[int] = []
    for raw in spec.split(","):
        raw = raw.strip()
        if not raw:
            continue
        idx = int(raw)
        if idx < 0:
            idx = total_frames + idx
        if idx < 0 or idx >= total_frames:
            raise IndexError(f"Frame index {raw} resolved to {idx}, out of range 0..{total_frames - 1}")
        if idx not in indices:
            indices.append(idx)
    return indices


def video_indices(total_frames: int, stride: int, max_frames: int) -> List[int]:
    indices = list(range(0, total_frames, max(1, stride)))
    if max_frames > 0:
        indices = indices[:max_frames]
    return indices


def compose_frame(
    frame_index: int,
    args: argparse.Namespace,
    cams: Sequence[str],
    rgb_caps: Mapping[str, cv2.VideoCapture],
    semantic_caps: Mapping[str, cv2.VideoCapture],
    extra_caps: Mapping[str, Mapping[str, cv2.VideoCapture]],
    rgb_paths: Mapping[str, str],
    semantic_paths: Mapping[str, str],
    extra_paths: Mapping[str, Mapping[str, str]],
    depth_infos: Mapping[str, DepthInfo],
) -> np.ndarray:
    rgb_frames = {cam: read_video_frame(rgb_caps[cam], frame_index, rgb_paths[cam]) for cam in cams}
    semantic_frames = {cam: read_video_frame(semantic_caps[cam], frame_index, semantic_paths[cam]) for cam in cams}
    extra_frames = {
        row_name: {
            cam: read_video_frame(row_caps[cam], frame_index, extra_paths[row_name][cam])
            for cam in cams
        }
        for row_name, row_caps in extra_caps.items()
    }
    semantic_ignore_class_ids = parse_int_set(args.semantic_ignore_class_ids)
    overlay_ignore_class_ids = parse_int_set(args.overlay_ignore_class_ids)
    semantic_display_frames = (
        {
            cam: hide_ignored_semantic_pixels(
                semantic_frames[cam],
                semantic_ignore_class_ids,
                float(args.semantic_class_distance_threshold),
            )
            for cam in cams
        }
        if args.hide_ignored_semantic
        else semantic_frames
    )
    overlay_frames = {
        cam: blend_overlay(
            rgb_frames[cam],
            semantic_frames[cam],
            float(args.overlay_alpha),
            overlay_ignore_class_ids,
            float(args.semantic_class_distance_threshold),
        )
        for cam in cams
    }

    row_sources = {
        "rgb": rgb_frames,
        "semantic": semantic_display_frames,
        "overlay": overlay_frames,
    }
    if "depth" in args.rows:
        row_sources["depth"] = {
            cam: colorize_depth_frame(depth_infos[cam], frame_index, args.depth_colormap, args.depth_mapping)
            for cam in cams
        }
    if "box_overlay" in extra_frames:
        row_sources["box_overlay"] = {
            cam: blend_condition_overlay(rgb_frames[cam], extra_frames["box_overlay"][cam], float(args.overlay_alpha))
            for cam in cams
        }
    if "box_shaded_overlay" in extra_frames:
        row_sources["box_shaded_overlay"] = {
            cam: blend_condition_overlay(rgb_frames[cam], extra_frames["box_shaded_overlay"][cam], float(args.overlay_alpha))
            for cam in cams
        }
    if "occ_box_overlay" in extra_frames:
        row_sources["occ_box_overlay"] = {
            cam: blend_occ_box_overlay(
                rgb_frames[cam],
                semantic_frames[cam],
                extra_frames["occ_box_overlay"][cam],
                float(args.overlay_alpha),
                float(args.box_overlay_alpha),
                overlay_ignore_class_ids,
                float(args.semantic_class_distance_threshold),
            )
            for cam in cams
        }
    for row_name, frames in extra_frames.items():
        if row_name not in row_sources:
            row_sources[row_name] = frames
    rows: List[np.ndarray] = []
    for row_name in args.rows:
        surround = make_surround(row_sources[row_name], cams, args.tile_width, args.label_height)
        rows.append(add_label_strip(surround, section_title(row_name), args.section_label_height, font_scale=0.62))
    target_width = max(row.shape[1] for row in rows)
    normalized_rows = [
        cv2.copyMakeBorder(row, 0, 0, 0, target_width - row.shape[1], cv2.BORDER_CONSTANT, value=(0, 0, 0))
        for row in rows
    ]
    return draw_frame_number(np.concatenate(normalized_rows, axis=0), frame_index, args)


def transcode_h264(input_path: str, output_path: str, crf: int, preset: str) -> bool:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        LOGGER.warning("ffmpeg not found; keeping OpenCV encoded video.")
        return False

    cmd = [
        ffmpeg,
        "-y",
        "-nostdin",
        "-i",
        input_path,
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        preset,
        "-crf",
        str(crf),
        "-movflags",
        "+faststart",
        output_path,
    ]
    completed = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, text=True, check=False)
    if completed.returncode != 0:
        LOGGER.warning("ffmpeg H.264 transcode failed; keeping OpenCV encoded video.\n%s", completed.stderr[-2000:])
        return False
    return True


def write_video(
    output_path: str,
    frame_indices: Sequence[int],
    args: argparse.Namespace,
    cams: Sequence[str],
    rgb_caps: Mapping[str, cv2.VideoCapture],
    semantic_caps: Mapping[str, cv2.VideoCapture],
    extra_caps: Mapping[str, Mapping[str, cv2.VideoCapture]],
    rgb_paths: Mapping[str, str],
    semantic_paths: Mapping[str, str],
    extra_paths: Mapping[str, Mapping[str, str]],
    depth_infos: Mapping[str, DepthInfo],
) -> None:
    if not frame_indices:
        raise ValueError("Cannot write video without frame indices.")
    first = compose_frame(
        frame_indices[0],
        args,
        cams,
        rgb_caps,
        semantic_caps,
        extra_caps,
        rgb_paths,
        semantic_paths,
        extra_paths,
        depth_infos,
    )
    height, width = first.shape[:2]
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    opencv_output_path = output_path
    if args.transcode_h264:
        opencv_output_path = output_path + ".opencv_tmp.mp4"
    codec = args.video_codec
    writer = cv2.VideoWriter(opencv_output_path, cv2.VideoWriter_fourcc(*codec), float(args.fps), (width, height))
    if not writer.isOpened() and codec != "mp4v":
        LOGGER.warning("Failed to open VideoWriter codec=%s; falling back to mp4v.", codec)
        writer = cv2.VideoWriter(opencv_output_path, cv2.VideoWriter_fourcc(*"mp4v"), float(args.fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter: {opencv_output_path}")
    try:
        for offset, frame_index in enumerate(frame_indices):
            frame = (
                first
                if offset == 0
                else compose_frame(
                    frame_index,
                    args,
                    cams,
                    rgb_caps,
                    semantic_caps,
                    extra_caps,
                    rgb_paths,
                    semantic_paths,
                    extra_paths,
                    depth_infos,
                )
            )
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()

    if args.transcode_h264:
        if transcode_h264(opencv_output_path, output_path, int(args.h264_crf), str(args.h264_preset)):
            os.remove(opencv_output_path)
        else:
            shutil.move(opencv_output_path, output_path)
    LOGGER.info("Wrote visualization video: %s", output_path)


def save_row_sample_images(output_dir: str, frame_index: int, combined: np.ndarray, args: argparse.Namespace) -> None:
    if not args.save_row_samples:
        return
    row_count = len(args.rows)
    row_height = combined.shape[0] // row_count
    for i, row_name in enumerate(args.rows):
        row = combined[i * row_height : (i + 1) * row_height]
        write_image(os.path.join(output_dir, f"{row_name}_{frame_index:06d}.png"), row)


def write_summary(
    output_dir: str,
    args: argparse.Namespace,
    video_infos: Mapping[str, VideoInfo],
    semantic_infos: Mapping[str, VideoInfo],
    depth_infos: Mapping[str, DepthInfo],
    total_frames: int,
    sample_indices: Sequence[int],
    preview_indices: Sequence[int],
) -> str:
    summary = {
        "condition_dir": os.path.abspath(args.condition_dir),
        "total_aligned_frames": total_frames,
        "sample_indices": list(sample_indices),
        "preview_indices_count": len(preview_indices),
        "rows": list(args.rows),
        "depth_colormap": args.depth_colormap,
        "depth_mapping": args.depth_mapping,
        "hide_ignored_semantic": args.hide_ignored_semantic,
        "semantic_ignore_class_ids": args.semantic_ignore_class_ids,
        "overlay_ignore_class_ids": args.overlay_ignore_class_ids,
        "semantic_class_distance_threshold": args.semantic_class_distance_threshold,
        "rgb": {cam: info.__dict__ for cam, info in video_infos.items()},
        "semantic": {cam: info.__dict__ for cam, info in semantic_infos.items()},
        "depth": {
            cam: {
                "path": info.path,
                "shape": list(info.depth.shape),
                "dtype": str(info.depth.dtype),
                "min_depth": info.min_depth,
                "max_depth": info.max_depth,
                "has_valid_mask": info.valid_mask is not None,
            }
            for cam, info in depth_infos.items()
        },
    }
    path = os.path.join(output_dir, args.summary_name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    LOGGER.info("Wrote summary: %s", path)
    return path


def main() -> None:
    configure_logging()
    args = parse_args()
    condition_dir = os.path.abspath(args.condition_dir)
    output_dir = args.output_dir or os.path.join(condition_dir, "visualization_occ005")
    os.makedirs(output_dir, exist_ok=True)

    meta_item = load_meta_item(condition_dir, args.meta_name, args.item_index)
    cams = [cam for cam in args.cams if cam in required_surround_cameras()]
    if sorted(cams) != sorted(required_surround_cameras()):
        LOGGER.warning("Using non-standard camera subset/order: %s", cams)
    rgb_paths, semantic_paths, depth_paths = build_paths(condition_dir, meta_item, cams, need_depth="depth" in args.rows)
    extra_paths = build_extra_video_paths(condition_dir, meta_item, cams, args.rows)
    video_infos, depth_infos = collect_infos(rgb_paths, depth_paths, args)
    semantic_infos = {cam: probe_video(path) for cam, path in semantic_paths.items()}
    extra_infos = {
        row_name: {cam: probe_video(path) for cam, path in row_paths.items()}
        for row_name, row_paths in extra_paths.items()
    }
    total_frames = min(
        [info.frame_count for info in video_infos.values()]
        + [info.frame_count for info in semantic_infos.values()]
        + [info.frame_count for row_infos in extra_infos.values() for info in row_infos.values()]
        + [info.depth.shape[0] for info in depth_infos.values()]
    )
    if total_frames <= 0:
        raise ValueError("No aligned frames available for visualization.")
    sample_indices = parse_frame_indices(args.frame_indices, total_frames)
    preview_indices = video_indices(total_frames, args.video_stride, args.max_video_frames)

    rgb_caps = open_captures(rgb_paths)
    semantic_caps = open_captures(semantic_paths)
    extra_caps = {row_name: open_captures(row_paths) for row_name, row_paths in extra_paths.items()}
    try:
        sample_dir = os.path.join(output_dir, "samples")
        for idx in sample_indices:
            combined = compose_frame(
                idx,
                args,
                cams,
                rgb_caps,
                semantic_caps,
                extra_caps,
                rgb_paths,
                semantic_paths,
                extra_paths,
                depth_infos,
            )
            write_image(os.path.join(sample_dir, f"{idx:06d}_combined.png"), combined)
            save_row_sample_images(sample_dir, idx, combined, args)
        if args.make_video:
            write_video(
                os.path.join(output_dir, args.video_name),
                preview_indices,
                args,
                cams,
                rgb_caps,
                semantic_caps,
                extra_caps,
                rgb_paths,
                semantic_paths,
                extra_paths,
                depth_infos,
            )
    finally:
        close_captures(rgb_caps)
        close_captures(semantic_caps)
        for row_caps in extra_caps.values():
            close_captures(row_caps)

    write_summary(output_dir, args, video_infos, semantic_infos, depth_infos, total_frames, sample_indices, preview_indices)
    LOGGER.info("Visualization complete: %s", output_dir)


if __name__ == "__main__":
    main()
