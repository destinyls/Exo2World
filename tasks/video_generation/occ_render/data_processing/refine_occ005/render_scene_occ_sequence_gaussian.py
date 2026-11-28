#!/usr/bin/env python3
import argparse
import glob
import json
import logging
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from tqdm import tqdm

try:
    from pipeline_state import validate_dynamic_cache_preflight
    from instance_ellipsoid_renderer import (
        draw_box_wireframes as draw_instance_box_wireframes,
        render_analytic_ellipsoid_frame,
        render_nuscenes_camera_ellipsoid_frame,
    )
    from instance_gaussian_utils import (
        RenderConfig as BoxRenderConfig,
        build_unit_ellipsoid_grid as build_box_unit_ellipsoid_grid,
        render_gaussian_frame as render_box_gaussian_frame,
    )
    from occ005_constants import LEGACY_OPENCV_SEMANTIC_COLORS, OCC_CAMERA_INDEX
    from occ_label_mapping import DYNAMIC_CLASS_IDS
    from project_scene_occ_snapshot_to_rgb_gaussian import (
        SEMANTIC_COLORS,
        camera_intrinsic,
        convert_nuscenes_path,
        import_gaussian_renderer,
        item_by_token,
        load_cfg,
        make_transform,
        parse_class_thresholds,
        transform_from_info,
        transform_points,
    )
    from static_occ_surround_view import make_surround_image, required_surround_cameras
except ImportError:
    from .pipeline_state import validate_dynamic_cache_preflight
    from .instance_ellipsoid_renderer import (
        draw_box_wireframes as draw_instance_box_wireframes,
        render_analytic_ellipsoid_frame,
        render_nuscenes_camera_ellipsoid_frame,
    )
    from .instance_gaussian_utils import (
        RenderConfig as BoxRenderConfig,
        build_unit_ellipsoid_grid as build_box_unit_ellipsoid_grid,
        render_gaussian_frame as render_box_gaussian_frame,
    )
    from .occ005_constants import LEGACY_OPENCV_SEMANTIC_COLORS, OCC_CAMERA_INDEX
    from .occ_label_mapping import DYNAMIC_CLASS_IDS
    from .project_scene_occ_snapshot_to_rgb_gaussian import (
        SEMANTIC_COLORS,
        camera_intrinsic,
        convert_nuscenes_path,
        import_gaussian_renderer,
        item_by_token,
        load_cfg,
        make_transform,
        parse_class_thresholds,
        transform_from_info,
        transform_points,
    )
    from .static_occ_surround_view import make_surround_image, required_surround_cameras


LOGGER = logging.getLogger(__name__)
DEFAULT_CLASS_MIN_VALID_VOTES = (
    "1:22,8:22,11:22,12:22,13:20,14:20,15:20,16:20"
)
DEFAULT_CLASS_MIN_VOTE_RATIOS = (
    "1:0.55,8:0.55,11:0.55,12:0.55,13:0.50,14:0.50,15:0.50,16:0.50,"
    "2:0.80,3:0.80,4:0.80,5:0.80,6:0.80,7:0.80,9:0.80,10:0.80"
)
CAM_DICT = dict(OCC_CAMERA_INDEX)
DEPTH_COLORMAPS = {
    "grayscale": "grayscale",
    "blue_red": None,
    "turbo": cv2.COLORMAP_TURBO,
    "jet": cv2.COLORMAP_JET,
    "rainbow": cv2.COLORMAP_RAINBOW,
    "viridis": cv2.COLORMAP_VIRIDIS,
    "plasma": cv2.COLORMAP_PLASMA,
    "inferno": cv2.COLORMAP_INFERNO,
    "magma": cv2.COLORMAP_MAGMA,
}


@dataclass(frozen=True)
class CameraRenderResult:
    rendered_pixels: int
    depth: Optional[np.ndarray] = None
    valid_mask: Optional[np.ndarray] = None
    image: Optional[np.ndarray] = None


@dataclass(frozen=True)
class SemanticRenderArrays:
    semantic: np.ndarray
    alpha: np.ndarray
    depth: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Lightweight sequence renderer for static+dynamic scene OCC without writing composed snapshots."
    )
    parser.add_argument("--static_occ_dir", type=str, required=True)
    parser.add_argument("--dynamic_occ_dir", type=str, default=None)
    parser.add_argument("--info_file", type=str, required=True)
    parser.add_argument("--dataset_path", type=str, default="occ_render/data")
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--target_tokens", type=str, default="all")
    parser.add_argument("--scene_index", type=int, default=0)
    parser.add_argument("--token_stride", type=int, default=1)
    parser.add_argument("--max_tokens", type=int, default=0)
    parser.add_argument("--cams", nargs="+", default=list(required_surround_cameras()))

    parser.add_argument("--class_min_valid_votes", type=str, default=DEFAULT_CLASS_MIN_VALID_VOTES)
    parser.add_argument("--default_min_valid_votes", type=int, default=0)
    parser.add_argument(
        "--class_min_vote_ratios",
        type=str,
        default=DEFAULT_CLASS_MIN_VOTE_RATIOS,
        help=(
            "Per-class ratio thresholds such as '11:0.25'. When a class has a non-negative ratio threshold, "
            "render filtering uses class_votes / coverage_votes instead of --class_min_valid_votes."
        ),
    )
    parser.add_argument(
        "--allow_legacy_count_fallback",
        action="store_true",
        help=(
            "Allow old static OCC tile caches that do not contain coverage_votes to fall back to count thresholds. "
            "Dynamic OCC is always ratio-only and still requires coverage_votes."
        ),
    )
    parser.add_argument(
        "--combine_count_and_ratio_thresholds",
        action="store_true",
        help=(
            "When ratio fields are available, require both class_min_valid_votes and class_min_vote_ratios "
            "instead of using ratio thresholds as a replacement for count thresholds."
        ),
    )
    parser.add_argument(
        "--dynamic_priority",
        dest="dynamic_priority",
        action="store_true",
        default=True,
        help="Composite dynamic OCC over static OCC at render time when dynamic pixels pass alpha filtering.",
    )
    parser.add_argument(
        "--no_dynamic_priority",
        dest="dynamic_priority",
        action="store_false",
        help="Disable render-stage dynamic-over-static priority and merge static/dynamic class votes directly.",
    )
    parser.add_argument(
        "--dynamic_priority_depth_margin",
        type=float,
        default=-1.0,
        help=(
            "Depth-aware dynamic priority margin in meters. Negative keeps unconditional dynamic-over-static "
            "compositing; non-negative only lets dynamic pixels override static pixels when they are closer "
            "than static depth plus this margin, or when no static pixel was rendered."
        ),
    )
    parser.add_argument(
        "--default_min_vote_ratio",
        type=float,
        default=-1.0,
        help="Default class vote ratio threshold. Negative disables ratio filtering for unspecified classes.",
    )
    parser.add_argument("--num_classes", type=int, default=20)
    parser.add_argument("--gaussian_opacity", type=float, default=0.95)
    parser.add_argument("--gaussian_scale", type=float, default=None)
    parser.add_argument("--alpha_threshold", type=float, default=0.10)
    parser.add_argument("--image_width", type=int, default=1280)
    parser.add_argument("--image_height", type=int, default=704)
    parser.add_argument("--min_depth", type=float, default=0.51)
    parser.add_argument("--max_depth", type=float, default=120.0)
    parser.add_argument("--frustum_margin_px", type=float, default=64.0)
    parser.add_argument("--max_points_per_camera", type=int, default=0)
    parser.add_argument("--rasterizer_path", type=str, default="occ_rasterizer")
    parser.add_argument(
        "--require_ego_margin_xy",
        type=float,
        default=0.0,
        help="Abort if any target token ego pose has less than this XY margin inside the static world grid.",
    )

    parser.add_argument("--compare_single_frame", action="store_true")
    parser.add_argument("--render_rgb_overlay", action="store_true")
    parser.add_argument("--render_depth_rgb", action="store_true")
    parser.add_argument("--overlay_alpha", type=float, default=0.45)
    parser.add_argument(
        "--depth_color_min",
        type=float,
        default=None,
        help="Metric depth mapped to the low end of the depth colormap. Defaults to --min_depth.",
    )
    parser.add_argument(
        "--depth_color_max",
        type=float,
        default=None,
        help="Metric depth mapped to the high end of the depth colormap. Defaults to --max_depth.",
    )
    parser.add_argument(
        "--depth_mapping",
        choices=("linear", "log", "sqrt", "inverse", "gamma"),
        default="log",
        help="Depth normalization before colorization. log/sqrt/inverse emphasize near-depth differences.",
    )
    parser.add_argument(
        "--depth_mapping_gamma",
        type=float,
        default=0.45,
        help="Gamma exponent used when --depth_mapping gamma. Values below 1 emphasize near depth.",
    )
    parser.add_argument(
        "--depth_colormap",
        choices=tuple(DEPTH_COLORMAPS.keys()),
        default="grayscale",
        help=(
            "Depth color palette. grayscale maps near depth to bright and far depth to dark; "
            "turbo/jet use many colors; blue_red preserves the old two-color mapping."
        ),
    )
    parser.add_argument("--occ_render_folder", type=str, default="gt_occ_conditions")
    parser.add_argument("--eval_mode", type=str, default="train")
    parser.add_argument("--semantic_npz_name", type=str, default="semantic.npz")
    parser.add_argument("--semantic_key", type=str, default="arr_0")
    parser.add_argument("--driveable_class_id", type=int, default=11)
    parser.add_argument("--driveable_color", type=str, default=None)

    parser.add_argument("--surround_tile_width", type=int, default=800)
    parser.add_argument("--surround_label_height", type=int, default=28)
    parser.add_argument("--no_surround_labels", action="store_true")
    parser.add_argument(
        "--skip_surround_outputs",
        action="store_true",
        help="Skip surround/debug image composition when only per-camera training exports are needed.",
    )
    parser.add_argument("--make_video", action="store_true")
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--ffmpeg_path", type=str, default="ffmpeg")
    parser.add_argument("--video_name", type=str, default="accumulated_occ_sequence.mp4")
    parser.add_argument("--semantic_video_name", type=str, default="semantic_occ_sequence.mp4")
    parser.add_argument("--overlay_video_name", type=str, default="semantic_overlay_sequence.mp4")
    parser.add_argument("--depth_video_name", type=str, default="depth_rgb_occ_sequence.mp4")
    parser.add_argument("--combined_video_name", type=str, default="semantic_overlay_depth_sequence.mp4")
    parser.add_argument("--box_gaussian_video_name", type=str, default="box_gaussian_sequence.mp4")
    parser.add_argument(
        "--export_training_conditions",
        action="store_true",
        help=(
            "Export GenieDrive training conditions from the same accumulated OCC render pass: "
            "per-camera semantic videos, per-camera raw metric depth npz, and a meta json."
        ),
    )
    parser.add_argument(
        "--training_condition_dir",
        type=str,
        default=None,
        help="Directory for training condition videos/npz/meta. Defaults to --save_dir.",
    )
    parser.add_argument("--training_scene_id", type=int, default=None)
    parser.add_argument("--training_rgb_prefix", type=str, default="RGB")
    parser.add_argument("--training_semantic_prefix", type=str, default="SEMANTIC_OCC005")
    parser.add_argument("--training_depth_raw_prefix", type=str, default="DEPTH_RAW_OCC005")
    parser.add_argument(
        "--training_box_gaussian_prefix",
        type=str,
        default="BOX_GAUSSIAN_NUSC_FRONTNESS_OCC005",
    )
    parser.add_argument("--training_meta_name", type=str, default="meta_occ005.json")
    parser.add_argument("--training_repeat", type=int, default=6)
    parser.add_argument("--training_fps", type=int, default=12)
    parser.add_argument(
        "--training_video_backend",
        choices=("opencv", "ffmpeg"),
        default="opencv",
        help=(
            "Encoder for exported GenieDrive training condition videos. "
            "opencv matches the legacy 0.4m SEMANTIC video path by writing mp4v with cv2.VideoWriter; "
            "ffmpeg writes H.264/libx264 and is kept as an optional path."
        ),
    )
    parser.add_argument(
        "--stream_training_videos",
        action="store_true",
        help=(
            "Write exported training condition videos directly during rendering instead of materializing "
            "per-frame PNG caches first. This is intended for production runs with --skip_surround_outputs."
        ),
    )
    parser.add_argument(
        "--semantic_condition_color_order",
        choices=("legacy_opencv", "rgb"),
        default="rgb",
        help=(
            "Channel order used for exported SEMANTIC_OCC005 condition frames. rgb matches the decoded "
            "colors of the original 0.4m SEMANTIC videos by converting palette-colored RGB frames before "
            "OpenCV image/video writing; legacy_opencv keeps the raw palette channel order."
        ),
    )
    parser.add_argument("--training_depth_raw_dtype", choices=("float16", "float32"), default="float16")
    parser.add_argument(
        "--skip_training_depth_raw",
        action="store_true",
        help="Do not export per-camera DEPTH_RAW_OCC005 raw depth npz files.",
    )
    parser.add_argument(
        "--skip_training_semantic_video",
        action="store_true",
        help="Do not export per-camera SEMANTIC_OCC005 videos; useful when only supplementing raw depth.",
    )
    parser.add_argument(
        "--skip_training_box_videos",
        action="store_true",
        help="Do not export per-camera BOX_GAUSSIAN videos; useful when only supplementing raw depth.",
    )
    parser.add_argument(
        "--skip_training_meta",
        action="store_true",
        help="Do not write a single-scene training meta file; useful when a parent builder writes full-dataset meta.",
    )
    parser.add_argument(
        "--render_box_gaussian",
        action="store_true",
        help="Render nuScenes 3D boxes as per-camera Gaussian ellipsoid videos alongside OCC/Depth.",
    )
    parser.add_argument(
        "--box_gaussian_color_mode",
        choices=(
            "semantic_flat",
            "semantic_shaded",
            "semantic_frontness",
            "semantic_frontness_strong",
            "semantic_frontness_strong_light",
        ),
        default="semantic_frontness_strong_light",
        help=(
            "Color mode for the main Box Gaussian condition. Defaults to the frontness-light variant so "
            "vehicle front/rear direction is encoded through brightness variation."
        ),
    )
    parser.add_argument(
        "--box_source",
        choices=("nuscenes", "info"),
        default="nuscenes",
        help=(
            "Source for 3D boxes used by Box Gaussian rendering. nuscenes uses the official nuScenes "
            "get_sample_data camera boxes and is the preferred path; info keeps the legacy gt_boxes path."
        ),
    )
    parser.add_argument(
        "--nuscenes_dataroot",
        type=str,
        default=None,
        help="nuScenes dataroot used when --box_source=nuscenes. Defaults to --dataset_path.",
    )
    parser.add_argument("--nuscenes_version", type=str, default="v1.0-trainval")
    parser.add_argument("--box_gaussian_render_mode", choices=("analytic", "splat"), default="analytic")
    parser.add_argument("--box_gaussian_grid_resolution", type=int, default=9)
    parser.add_argument("--box_gaussian_point_radius", type=int, default=2)
    parser.add_argument("--box_gaussian_alpha_scale", type=float, default=0.72)
    parser.add_argument("--box_gaussian_box_frame", choices=("lidar", "ego"), default="lidar")
    parser.add_argument("--box_gaussian_box_size_order", choices=("auto", "lwh", "wlh"), default="wlh")
    parser.add_argument("--box_gaussian_yaw_offset_deg", type=float, default=90.0)
    parser.add_argument("--box_gaussian_front_axis_sign", type=int, choices=(-1, 1), default=1)
    parser.add_argument("--box_gaussian_draw_boxes", action="store_true")
    parser.add_argument(
        "--box_gaussian_draw_heading",
        action="store_true",
        help=(
            "Draw heading arrows inside Box Gaussian objects. Disabled by default because front/rear "
            "direction is encoded by frontness brightness."
        ),
    )
    return parser.parse_args()


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")


def export_training_depth_raw(args: argparse.Namespace) -> bool:
    return bool(args.export_training_conditions and not args.skip_training_depth_raw)


def stream_training_videos(args: argparse.Namespace) -> bool:
    return bool(args.export_training_conditions and args.stream_training_videos)


def write_training_frame_cache(args: argparse.Namespace) -> bool:
    if not stream_training_videos(args):
        return True
    return bool((not args.skip_surround_outputs) or args.make_video or args.compare_single_frame)


def load_json(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def ensure_matching_world_grid(static_metadata: Dict, dynamic_occ_dir: Optional[str], tokens: Sequence[str]) -> None:
    if not dynamic_occ_dir:
        return
    dynamic_metadata_path = os.path.join(dynamic_occ_dir, "metadata.json")
    if not os.path.exists(dynamic_metadata_path):
        raise FileNotFoundError(f"Missing dynamic OCC metadata: {dynamic_metadata_path}")
    dynamic_metadata = load_json(dynamic_metadata_path)
    static_grid = static_metadata.get("world_grid", {})
    dynamic_grid = dynamic_metadata.get("world_grid", {})
    static_origin = np.asarray(static_grid.get("origin", []), dtype=np.float64)
    dynamic_origin = np.asarray(dynamic_grid.get("origin", []), dtype=np.float64)
    static_shape = tuple(int(value) for value in static_grid.get("shape", []))
    dynamic_shape = tuple(int(value) for value in dynamic_grid.get("shape", []))
    if static_origin.shape != (3,) or dynamic_origin.shape != (3,):
        raise ValueError("Static/dynamic OCC metadata must both contain world_grid.origin with 3 values.")
    if not np.allclose(static_origin, dynamic_origin, atol=1e-6) or static_shape != dynamic_shape:
        raise ValueError(
            "Dynamic OCC world grid does not match static OCC world grid: "
            f"static_origin={static_origin.tolist()} dynamic_origin={dynamic_origin.tolist()} "
            f"static_shape={static_shape} dynamic_shape={dynamic_shape}"
        )
    static_res = float(static_metadata.get("fusion", {}).get("fine_res", np.nan))
    dynamic_res = float(dynamic_metadata.get("fusion", {}).get("fine_res", np.nan))
    if not np.isfinite(static_res) or not np.isfinite(dynamic_res) or abs(static_res - dynamic_res) > 1e-6:
        raise ValueError(f"Static/dynamic OCC fine_res mismatch: static={static_res} dynamic={dynamic_res}")
    dynamic_tokens = tuple(dynamic_metadata.get("target_tokens", []))
    dynamic_token_set = set(dynamic_tokens)
    if dynamic_tokens and any(token not in dynamic_token_set for token in tokens):
        raise ValueError(
            "Dynamic OCC target tokens do not match render target tokens: "
            f"render={len(tokens)} dynamic={len(dynamic_tokens)}"
        )


def clean_render_frame_dirs(save_dir: str) -> None:
    for name in (
        "frames",
        "overlay_frames",
        "depth_frames",
        "surround",
        "overlay_surround",
        "depth_surround",
        "combined_surround",
        "single_frame",
        "compare",
        "box_gaussian_frames",
        "box_gaussian_surround",
    ):
        shutil.rmtree(os.path.join(save_dir, name), ignore_errors=True)


def parse_rgb(value: str) -> Tuple[int, int, int]:
    parts = [int(part.strip()) for part in value.split(",")]
    if len(parts) != 3 or any(channel < 0 or channel > 255 for channel in parts):
        raise ValueError(f"RGB color must be three values in [0,255], got: {value}")
    return parts[0], parts[1], parts[2]


def resolve_depth_color_range(args: argparse.Namespace) -> Tuple[float, float]:
    depth_min = float(args.depth_color_min) if args.depth_color_min is not None else float(args.min_depth)
    depth_max = float(args.depth_color_max) if args.depth_color_max is not None else float(args.max_depth)
    if depth_max <= depth_min:
        raise ValueError(f"Expected depth_color_max > depth_color_min, got {depth_min} >= {depth_max}")
    return depth_min, depth_max


def make_depth_rgb_image(depth: np.ndarray, alpha: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    """Map metric depth to a stable RGB image, with optional near-depth emphasis."""
    depth_min, depth_max = resolve_depth_color_range(args)
    depth_map = np.nan_to_num(
        np.asarray(depth, dtype=np.float32),
        nan=depth_max,
        posinf=depth_max,
        neginf=depth_min,
    )
    depth_map = np.clip(depth_map, depth_min, depth_max)
    depth_norm = normalize_depth_for_color(depth_map, depth_min, depth_max, args)

    if args.depth_colormap == "blue_red":
        image = np.zeros((*depth_map.shape, 3), dtype=np.uint8)
        image[..., 0] = np.round(depth_norm * 255.0).astype(np.uint8)
        image[..., 2] = np.round((1.0 - depth_norm) * 255.0).astype(np.uint8)
    elif args.depth_colormap == "grayscale":
        intensity = np.round((1.0 - depth_norm) * 255.0).astype(np.uint8)
        image = np.repeat(intensity[..., None], 3, axis=2)
    else:
        depth_u8 = np.round(depth_norm * 255.0).astype(np.uint8)
        image_bgr = cv2.applyColorMap(depth_u8, DEPTH_COLORMAPS[args.depth_colormap])
        image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    valid_alpha = max(float(args.alpha_threshold), 0.10)
    image[alpha < valid_alpha] = 0
    return image


def make_accumulated_depth_raw(depth: np.ndarray, alpha: np.ndarray, args: argparse.Namespace) -> Tuple[np.ndarray, np.ndarray]:
    depth_map = np.nan_to_num(
        np.asarray(depth, dtype=np.float32),
        nan=float(args.max_depth),
        posinf=float(args.max_depth),
        neginf=float(args.min_depth),
    )
    depth_map = np.clip(depth_map, float(args.min_depth), float(args.max_depth))
    valid_mask = np.asarray(alpha >= float(args.alpha_threshold), dtype=np.uint8)
    depth_map[valid_mask == 0] = float(args.max_depth)
    return depth_map.astype(np.float32, copy=False), valid_mask


def normalize_depth_for_color(
    depth_map: np.ndarray,
    depth_min: float,
    depth_max: float,
    args: argparse.Namespace,
) -> np.ndarray:
    linear = (depth_map - depth_min) / max(depth_max - depth_min, 1e-8)
    linear = np.clip(linear, 0.0, 1.0)
    if args.depth_mapping == "linear":
        return linear
    if args.depth_mapping == "sqrt":
        return np.sqrt(linear)
    if args.depth_mapping == "gamma":
        gamma = max(float(args.depth_mapping_gamma), 1e-6)
        return np.power(linear, gamma)

    safe_min = max(float(depth_min), 1e-6)
    safe_max = max(float(depth_max), safe_min + 1e-6)
    safe_depth = np.clip(depth_map, safe_min, safe_max)
    if args.depth_mapping == "log":
        return np.clip(np.log(safe_depth / safe_min) / max(np.log(safe_max / safe_min), 1e-8), 0.0, 1.0)
    if args.depth_mapping == "inverse":
        inv_min = 1.0 / safe_min
        inv_max = 1.0 / safe_max
        return np.clip((inv_min - 1.0 / safe_depth) / max(inv_min - inv_max, 1e-8), 0.0, 1.0)
    raise ValueError(f"Unsupported depth mapping: {args.depth_mapping}")


def parse_class_ratio_thresholds(spec: str, num_classes: int, default: float) -> np.ndarray:
    thresholds = np.full((num_classes,), float(default), dtype=np.float32)
    if not spec:
        return thresholds
    for item in spec.split(","):
        if not item.strip():
            continue
        class_text, value_text = item.split(":", 1)
        class_id = int(class_text)
        if 0 <= class_id < num_classes:
            thresholds[class_id] = float(value_text)
    return thresholds


def make_palette(args: argparse.Namespace) -> np.ndarray:
    if args.semantic_condition_color_order == "legacy_opencv":
        palette = LEGACY_OPENCV_SEMANTIC_COLORS.copy()
    else:
        palette = SEMANTIC_COLORS.copy()
    if args.driveable_color:
        palette[int(args.driveable_class_id)] = np.asarray(parse_rgb(args.driveable_color), dtype=np.uint8)
    return palette


def build_box_render_config(args: argparse.Namespace, color_mode: Optional[str] = None) -> BoxRenderConfig:
    return BoxRenderConfig(
        image_height=int(args.image_height),
        image_width=int(args.image_width),
        grid_resolution=int(args.box_gaussian_grid_resolution),
        point_radius=int(args.box_gaussian_point_radius),
        min_depth=float(args.min_depth),
        max_depth=float(args.max_depth),
        alpha_scale=float(args.box_gaussian_alpha_scale),
        semantic_weight=1.0,
        box_frame=args.box_gaussian_box_frame,
        box_size_order=args.box_gaussian_box_size_order,
        render_mode=args.box_gaussian_render_mode,
        yaw_offset_deg=float(args.box_gaussian_yaw_offset_deg),
        draw_boxes=bool(args.box_gaussian_draw_boxes),
        draw_box_heading=bool(args.box_gaussian_draw_heading),
        box_line_thickness=2,
        front_axis_sign=int(args.box_gaussian_front_axis_sign),
        color_mode=color_mode or args.box_gaussian_color_mode,
    )


def load_nuscenes(args: argparse.Namespace) -> Optional[Any]:
    if args.box_source != "nuscenes":
        return None
    dataroot = args.nuscenes_dataroot or args.dataset_path
    try:
        from nuscenes.nuscenes import NuScenes
    except ImportError as exc:
        raise ImportError("nuscenes-devkit is required when --box_source=nuscenes.") from exc
    return NuScenes(version=args.nuscenes_version, dataroot=str(dataroot), verbose=False)


def render_box_condition_frame(
    item: Dict,
    cam_name: str,
    render_cfg: BoxRenderConfig,
    unit_grid: Optional[np.ndarray],
    density: Optional[np.ndarray],
    frontness: Optional[np.ndarray],
    box_source: str = "nuscenes",
    nusc: Optional[Any] = None,
) -> np.ndarray:
    if box_source == "nuscenes":
        if nusc is None:
            raise ValueError("--box_source=nuscenes requires a loaded NuScenes instance.")
        if render_cfg.render_mode != "analytic":
            raise ValueError("--box_source=nuscenes currently supports --box_gaussian_render_mode=analytic only.")
        sample_data_token = item["cams"][cam_name].get("sample_data_token")
        if sample_data_token is None:
            raise KeyError(f"{cam_name} is missing sample_data_token required by --box_source=nuscenes.")
        _, boxes, camera_intrinsic = nusc.get_sample_data(sample_data_token)
        sample_data = nusc.get("sample_data", sample_data_token)
        frame = render_nuscenes_camera_ellipsoid_frame(
            boxes, camera_intrinsic, render_cfg,
            source_width=int(sample_data["width"]),
            source_height=int(sample_data["height"]),
        )
        return frame

    if render_cfg.render_mode == "analytic":
        frame = render_analytic_ellipsoid_frame(item, cam_name, render_cfg)
    else:
        if unit_grid is None or density is None or frontness is None:
            raise ValueError("Splat box Gaussian rendering requires a precomputed unit ellipsoid grid.")
        frame = render_box_gaussian_frame(
            item_data=item,
            cam_name=cam_name,
            render_cfg=render_cfg,
            unit_grid=unit_grid,
            density=density,
            frontness=frontness,
        )
    if render_cfg.draw_boxes:
        frame = draw_instance_box_wireframes(frame, item, cam_name, render_cfg)
    return frame


def world_grid_bounds(metadata: Dict) -> Tuple[np.ndarray, np.ndarray]:
    origin = np.asarray(metadata["world_grid"]["origin"], dtype=np.float64)
    shape = np.asarray(metadata["world_grid"]["shape"], dtype=np.float64)
    fine_res = float(metadata["fusion"]["fine_res"])
    return origin, origin + shape * fine_res


def check_required_ego_margin(tokens: Sequence[str], cfg: Dict, metadata: Dict, required_margin: float) -> None:
    if required_margin <= 0:
        return
    bounds_min, bounds_max = world_grid_bounds(metadata)
    worst_margin = float("inf")
    worst_token = None
    worst_index = -1
    for index, token in enumerate(tokens):
        item = item_by_token(cfg, token)
        ego_xy = np.asarray(item["ego2global_translation"], dtype=np.float64)[:2]
        xy_margin = np.minimum(ego_xy - bounds_min[:2], bounds_max[:2] - ego_xy)
        margin = float(np.min(xy_margin))
        if margin < worst_margin:
            worst_margin = margin
            worst_token = token
            worst_index = index
    LOGGER.info(
        "Static world-grid ego XY margin audit: required=%.2fm worst=%.2fm token_index=%d token=%s",
        required_margin,
        worst_margin,
        worst_index,
        worst_token,
    )
    if worst_margin + 1e-6 < required_margin:
        raise ValueError(
            "Static OCC world grid does not satisfy the requested sequence ROI margin: "
            f"required={required_margin:.2f}m worst={worst_margin:.2f}m "
            f"token_index={worst_index} token={worst_token}. "
            "Regenerate static OCC with a larger sequence-level ROI."
        )


def scene_tokens_from_cfg(cfg: Dict, scene_index: int) -> List[str]:
    if "scene_tokens" in cfg:
        return list(cfg["scene_tokens"][scene_index])
    infos = cfg.get("infos", [])
    return [item["token"] for item in infos if "token" in item]


def select_tokens(args: argparse.Namespace, cfg: Dict) -> List[str]:
    if args.target_tokens != "all":
        tokens = [token.strip() for token in args.target_tokens.split(",") if token.strip()]
    else:
        scene_tokens = scene_tokens_from_cfg(cfg, args.scene_index)
        metadata_path = os.path.join(args.dynamic_occ_dir or "", "metadata.json")
        if args.dynamic_occ_dir and os.path.exists(metadata_path):
            dynamic_tokens = [token for token in load_json(metadata_path).get("target_tokens", []) if token]
            dynamic_token_set = set(dynamic_tokens)
            ordered_dynamic_tokens = [token for token in scene_tokens if token in dynamic_token_set]
            if ordered_dynamic_tokens:
                tokens = ordered_dynamic_tokens
            else:
                LOGGER.warning(
                    "Falling back to dynamic metadata target token order because scene order has no overlap."
                )
                tokens = dynamic_tokens
        else:
            tokens = scene_tokens
    tokens = tokens[:: max(1, args.token_stride)]
    if args.max_tokens > 0:
        tokens = tokens[: args.max_tokens]
    if not tokens:
        raise ValueError("No tokens selected for sequence rendering.")
    return tokens


def tile_map(snapshot_dir: Optional[str]) -> Dict[str, str]:
    if not snapshot_dir:
        return {}
    return {os.path.basename(path): path for path in sorted(glob.glob(os.path.join(snapshot_dir, "tiles", "tile_*.npz")))}


def dynamic_snapshot_dir(dynamic_occ_dir: Optional[str], token: str) -> Optional[str]:
    if not dynamic_occ_dir:
        return None
    path = os.path.join(dynamic_occ_dir, "dynamic_snapshots", token)
    return path if os.path.isdir(path) else None


def validate_dynamic_snapshots(dynamic_occ_dir: Optional[str], tokens: Sequence[str]) -> None:
    """Reject incomplete dynamic inputs before initializing CUDA rendering."""
    if not dynamic_occ_dir:
        return
    error = validate_dynamic_cache_preflight(Path(dynamic_occ_dir), tokens)
    if error is not None:
        raise RuntimeError(error)


def parse_tile_index(path: str) -> Tuple[int, int, int]:
    stem = os.path.splitext(os.path.basename(path))[0]
    parts = stem.split("_")
    if len(parts) != 4 or parts[0] != "tile":
        raise ValueError(f"Unexpected tile filename: {path}")
    return int(parts[1]), int(parts[2]), int(parts[3])


def tile_cells_from_metadata(metadata: Dict, fine_res: float) -> np.ndarray:
    tile_size = metadata.get("fusion", {}).get("tile_size", (10.0, 10.0, 4.0))
    return np.asarray([max(1, int(np.ceil(float(size) / fine_res))) for size in tile_size], dtype=np.int64)


def tile_corners_world(
    path: str,
    origin: np.ndarray,
    global_shape: np.ndarray,
    tile_cells: np.ndarray,
    fine_res: float,
) -> np.ndarray:
    tile_index = np.asarray(parse_tile_index(path), dtype=np.int64)
    start = tile_index * tile_cells
    end = np.minimum(start + tile_cells, global_shape)
    lower = origin + start.astype(np.float64) * fine_res
    upper = origin + end.astype(np.float64) * fine_res
    return np.asarray(
        [[x, y, z] for x in (lower[0], upper[0]) for y in (lower[1], upper[1]) for z in (lower[2], upper[2])],
        dtype=np.float64,
    )


def points_to_camera(points_world: np.ndarray, global_to_camera: np.ndarray) -> np.ndarray:
    points_h = np.concatenate([points_world, np.ones((points_world.shape[0], 1), dtype=np.float64)], axis=1)
    return (global_to_camera @ points_h.T).T[:, :3]


def camera_frustum_mask(
    points_world: np.ndarray,
    global_to_camera: np.ndarray,
    intrinsic: np.ndarray,
    width: int,
    height: int,
    min_depth: float,
    max_depth: float,
    margin_px: float,
) -> np.ndarray:
    points_cam = points_to_camera(points_world.astype(np.float64), global_to_camera)
    depth = points_cam[:, 2]
    valid_depth = (depth > min_depth) & (depth < max_depth)
    valid_indices = np.flatnonzero(valid_depth)
    valid = np.zeros((points_world.shape[0],), dtype=bool)
    if valid_indices.size == 0:
        return valid
    cam = points_cam[valid_indices]
    z = cam[:, 2]
    u = intrinsic[0, 0] * cam[:, 0] / z + intrinsic[0, 2]
    v = intrinsic[1, 1] * cam[:, 1] / z + intrinsic[1, 2]
    in_image = (u >= -margin_px) & (u < width + margin_px) & (v >= -margin_px) & (v < height + margin_px)
    valid[valid_indices[in_image]] = True
    return valid


def tile_may_be_visible(
    path: str,
    origin: np.ndarray,
    global_shape: np.ndarray,
    tile_cells: np.ndarray,
    fine_res: float,
    global_to_camera: np.ndarray,
    intrinsic: np.ndarray,
    args: argparse.Namespace,
) -> bool:
    corners = tile_corners_world(path, origin, global_shape, tile_cells, fine_res)
    return bool(
        camera_frustum_mask(
            corners,
            global_to_camera,
            intrinsic,
            args.image_width,
            args.image_height,
            args.min_depth,
            args.max_depth,
            args.frustum_margin_px,
        ).any()
    )


def load_tile_votes(
    path: str,
    global_shape: Sequence[int],
    num_classes: int,
    require_ratio_fields: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path) as data:
        grid_xyz = data["grid_xyz"].astype(np.int32)
        if "grid_keys" in data:
            grid_keys = data["grid_keys"].astype(np.int64)
        else:
            shape = np.asarray(global_shape, dtype=np.int64)
            grid = grid_xyz.astype(np.int64)
            grid_keys = grid[:, 0] * (shape[1] * shape[2]) + grid[:, 1] * shape[2] + grid[:, 2]
        if "class_votes" in data:
            class_votes = data["class_votes"].astype(np.uint32)[:num_classes]
        elif "semantic_votes" in data:
            class_votes = data["semantic_votes"].astype(np.uint32)[:num_classes]
        else:
            raise KeyError(f"{path} does not contain class_votes or semantic_votes.")
        if "coverage_votes" in data:
            vote_denominator = data["coverage_votes"].astype(np.uint32)
            ratio_available = np.ones((grid_xyz.shape[0],), dtype=np.uint8)
        elif require_ratio_fields:
            raise KeyError(
                f"{path} is missing coverage_votes. Ratio filtering is configured, so rebuild the OCC cache "
                "with the current accumulator. Dynamic OCC does not support count-threshold fallback."
            )
        elif "valid_votes" in data:
            vote_denominator = data["valid_votes"].astype(np.uint32)
            ratio_available = np.zeros((grid_xyz.shape[0],), dtype=np.uint8)
        else:
            vote_denominator = class_votes.max(axis=0).astype(np.uint32)
            ratio_available = np.zeros((grid_xyz.shape[0],), dtype=np.uint8)
    return grid_xyz, grid_keys, class_votes, vote_denominator, ratio_available


def filter_merged_votes(
    merged_votes: np.ndarray,
    merged_denominator: np.ndarray,
    merged_ratio_available: np.ndarray,
    thresholds: np.ndarray,
    ratio_thresholds: np.ndarray,
    combine_count_and_ratio_thresholds: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    winner_class = np.argmax(merged_votes, axis=0).astype(np.uint8)
    winner_votes = np.max(merged_votes, axis=0).astype(np.int32)
    clipped_class = np.clip(winner_class, 0, thresholds.shape[0] - 1)
    winner_ratio = winner_votes.astype(np.float32) / np.maximum(merged_denominator, 1).astype(np.float32)
    per_class_ratio_threshold = ratio_thresholds[clipped_class]
    use_ratio = (per_class_ratio_threshold >= 0.0) & (merged_ratio_available > 0)
    keep_by_count = winner_votes >= thresholds[clipped_class]
    keep_by_ratio = winner_ratio >= per_class_ratio_threshold
    if combine_count_and_ratio_thresholds:
        keep = np.where(use_ratio, keep_by_count & keep_by_ratio, keep_by_count)
    else:
        keep = np.where(use_ratio, keep_by_ratio, keep_by_count)
    return winner_class, winner_votes, winner_ratio, keep


def filter_visible_rows(
    grid_xyz: np.ndarray,
    class_votes: np.ndarray,
    vote_denominator: np.ndarray,
    ratio_available: np.ndarray,
    source_type: np.ndarray,
    thresholds: np.ndarray,
    ratio_thresholds: np.ndarray,
    combine_count_and_ratio_thresholds: bool,
    max_points: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    winner_class, winner_votes, winner_ratio, keep = filter_merged_votes(
        class_votes,
        vote_denominator,
        ratio_available,
        thresholds,
        ratio_thresholds,
        combine_count_and_ratio_thresholds,
    )
    candidates = np.flatnonzero(keep & (winner_votes > 0))
    if candidates.size == 0:
        return (
            np.zeros((0, 3), dtype=np.int32),
            np.zeros((0,), dtype=np.uint8),
            np.zeros((0,), dtype=np.int32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.uint8),
        )
    chosen = candidates
    if max_points > 0 and chosen.shape[0] > max_points:
        chosen = chosen[:max_points]
    return grid_xyz[chosen], winner_class[chosen], winner_votes[chosen], winner_ratio[chosen], source_type[chosen]


def merge_visible_tiles(
    paths: Sequence[Tuple[str, int]],
    origin: np.ndarray,
    fine_res: float,
    global_shape: np.ndarray,
    global_to_camera: np.ndarray,
    intrinsic: np.ndarray,
    thresholds: np.ndarray,
    ratio_thresholds: np.ndarray,
    args: argparse.Namespace,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    grids: List[np.ndarray] = []
    keys: List[np.ndarray] = []
    votes: List[np.ndarray] = []
    denominators: List[np.ndarray] = []
    ratio_flags: List[np.ndarray] = []
    sources: List[np.ndarray] = []
    ratio_thresholds = np.asarray(ratio_thresholds)
    dynamic_ids = np.asarray(DYNAMIC_CLASS_IDS, dtype=np.int64)
    static_ratio_required = bool(np.any(ratio_thresholds >= 0.0)) and not args.allow_legacy_count_fallback
    if any(int(source_type) == 2 for _, source_type in paths) and np.any(ratio_thresholds[dynamic_ids] < 0.0):
        raise ValueError("Dynamic OCC rendering is ratio-only; all dynamic classes must have ratio thresholds.")
    for path, source_type in paths:
        require_ratio_fields = static_ratio_required or int(source_type) == 2
        grid_xyz, grid_keys, class_votes, vote_denominator, ratio_available = load_tile_votes(
            path,
            global_shape,
            args.num_classes,
            require_ratio_fields,
        )
        points_world = origin[None, :] + (grid_xyz.astype(np.float32) + 0.5) * fine_res
        visible = camera_frustum_mask(
            points_world,
            global_to_camera,
            intrinsic,
            args.image_width,
            args.image_height,
            args.min_depth,
            args.max_depth,
            args.frustum_margin_px,
        )
        if np.any(visible):
            grids.append(grid_xyz[visible])
            keys.append(grid_keys[visible])
            votes.append(class_votes[:, visible])
            denominators.append(vote_denominator[visible])
            ratio_flags.append(ratio_available[visible])
            sources.append(np.full((int(visible.sum()),), int(source_type), dtype=np.uint8))
    if not grids:
        return (
            np.zeros((0, 3), dtype=np.int32),
            np.zeros((0,), dtype=np.uint8),
            np.zeros((0,), dtype=np.int32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.uint8),
        )

    grid_xyz = np.concatenate(grids, axis=0)
    grid_keys = np.concatenate(keys, axis=0)
    class_votes = np.concatenate(votes, axis=1)
    vote_denominator = np.concatenate(denominators, axis=0)
    ratio_available = np.concatenate(ratio_flags, axis=0)
    source_type = np.concatenate(sources, axis=0)
    if args.dynamic_priority:
        return filter_visible_rows(
            grid_xyz,
            class_votes,
            vote_denominator,
            ratio_available,
            source_type,
            thresholds,
            ratio_thresholds,
            bool(args.combine_count_and_ratio_thresholds),
            int(args.max_points_per_camera),
        )

    unique_keys, first, inverse = np.unique(grid_keys, return_index=True, return_inverse=True)
    merged_votes = np.zeros((args.num_classes, unique_keys.shape[0]), dtype=np.uint32)
    for class_id in range(args.num_classes):
        np.add.at(merged_votes[class_id], inverse, class_votes[class_id])
    merged_denominator = np.zeros((unique_keys.shape[0],), dtype=np.uint32)
    np.maximum.at(merged_denominator, inverse, vote_denominator)
    merged_ratio_available = np.zeros((unique_keys.shape[0],), dtype=np.uint8)
    np.maximum.at(merged_ratio_available, inverse, ratio_available)
    winner_class, winner_votes, winner_ratio, keep = filter_merged_votes(
        merged_votes,
        merged_denominator,
        merged_ratio_available,
        thresholds,
        ratio_thresholds,
        bool(args.combine_count_and_ratio_thresholds),
    )
    if args.max_points_per_camera > 0 and int(keep.sum()) > args.max_points_per_camera:
        chosen = np.flatnonzero(keep)[: args.max_points_per_camera]
    else:
        chosen = np.flatnonzero(keep)
    return (
        grid_xyz[first][chosen],
        winner_class[chosen],
        winner_votes[chosen],
        winner_ratio[chosen],
        np.ones((chosen.shape[0],), dtype=np.uint8),
    )


@torch.inference_mode()
def rasterize_semantic_arrays(
    render,
    points_ego: np.ndarray,
    winner_class: np.ndarray,
    gaussian_scale: float,
    cam_to_ego: np.ndarray,
    intrinsic: np.ndarray,
    args: argparse.Namespace,
) -> SemanticRenderArrays:
    if points_ego.shape[0] == 0:
        return SemanticRenderArrays(
            semantic=np.zeros((args.image_height, args.image_width), dtype=np.uint8),
            alpha=np.zeros((args.image_height, args.image_width), dtype=np.float32),
            depth=np.full((args.image_height, args.image_width), float(args.max_depth), dtype=np.float32),
        )
    device = torch.device("cuda")
    xyz = torch.from_numpy(points_ego).to(device=device, dtype=torch.float32)
    rgb_feat = torch.zeros((xyz.shape[0], 3), device=device, dtype=torch.float32)
    sem_feat = torch.zeros((xyz.shape[0], args.num_classes), device=device, dtype=torch.float32)
    classes = torch.from_numpy(np.clip(winner_class, 0, args.num_classes - 1)).to(device=device, dtype=torch.long)
    sem_feat[torch.arange(classes.numel(), device=device), classes] = 1.0
    rotations = torch.zeros((xyz.shape[0], 4), device=device, dtype=torch.float32)
    rotations[:, 0] = 1.0
    scales = torch.full((xyz.shape[0], 3), float(gaussian_scale), device=device, dtype=torch.float32)
    opacity = torch.full((xyz.shape[0], 1), float(args.gaussian_opacity), device=device, dtype=torch.float32)
    package = render(
        torch.from_numpy(cam_to_ego).to(device=device, dtype=torch.float32),
        torch.from_numpy(intrinsic).to(device=device, dtype=torch.float32),
        (args.image_height, args.image_width),
        xyz,
        rgb_feat,
        sem_feat,
        rotations,
        scales,
        opacity,
        bg_color=[0, 0, 0],
    )
    semantic = torch.argmax(package["render_feat"], dim=0).detach().cpu().numpy().astype(np.uint8)
    alpha = package["render_alpha"][0].detach().cpu().numpy()
    depth = package["render_depth"][0].detach().cpu().numpy()
    del package, xyz, rgb_feat, sem_feat, classes, rotations, scales, opacity
    torch.cuda.empty_cache()
    return SemanticRenderArrays(semantic=semantic, alpha=alpha, depth=depth)


def compose_dynamic_over_static(
    static_render: SemanticRenderArrays,
    dynamic_render: SemanticRenderArrays,
    args: argparse.Namespace,
) -> SemanticRenderArrays:
    semantic = static_render.semantic.copy()
    alpha = static_render.alpha.copy()
    depth = static_render.depth.copy()
    dynamic_valid = dynamic_render.alpha >= args.alpha_threshold
    depth_margin = float(args.dynamic_priority_depth_margin)
    if depth_margin >= 0.0:
        static_valid = static_render.alpha >= args.alpha_threshold
        dynamic_valid &= (~static_valid) | (dynamic_render.depth <= static_render.depth + depth_margin)
    semantic[dynamic_valid] = dynamic_render.semantic[dynamic_valid]
    alpha[dynamic_valid] = dynamic_render.alpha[dynamic_valid]
    depth[dynamic_valid] = dynamic_render.depth[dynamic_valid]
    return SemanticRenderArrays(semantic=semantic, alpha=alpha, depth=depth)


def semantic_condition_bgr_frame(image: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    if args.semantic_condition_color_order == "legacy_opencv":
        return np.ascontiguousarray(image)
    if args.semantic_condition_color_order == "rgb":
        return np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    raise ValueError(f"Unsupported semantic condition color order: {args.semantic_condition_color_order}")


def write_semantic_condition_image(path: str, image: np.ndarray, args: argparse.Namespace) -> bool:
    return cv2.imwrite(path, semantic_condition_bgr_frame(image, args))


class TrainingVideoStreamWriters:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self._writers: Dict[Tuple[str, str], cv2.VideoWriter] = {}
        self._paths: Dict[Tuple[str, str], str] = {}

    def _write(self, kind: str, cam_name: str, output_path: str, frame_bgr: np.ndarray) -> None:
        frame = np.ascontiguousarray(frame_bgr)
        height, width = frame.shape[:2]
        key = (kind, cam_name)
        writer = self._writers.get(key)
        if writer is None:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            writer = cv2.VideoWriter(
                output_path,
                cv2.VideoWriter_fourcc(*"mp4v"),
                float(self.args.training_fps),
                (width, height),
            )
            if not writer.isOpened():
                raise RuntimeError(f"Failed to open streaming VideoWriter: {output_path}")
            self._writers[key] = writer
            self._paths[key] = output_path
        for _ in range(max(1, int(self.args.training_repeat))):
            writer.write(frame)

    def write_semantic(self, cam_name: str, image_rgb: np.ndarray) -> None:
        output_path = os.path.join(
            training_condition_dir(self.args),
            f"{self.args.training_semantic_prefix}_{training_scene_id(self.args):06d}_{cam_name}.mp4",
        )
        self._write("semantic", cam_name, output_path, semantic_condition_bgr_frame(image_rgb, self.args))

    def write_box(self, cam_name: str, image_rgb: np.ndarray) -> None:
        output_path = os.path.join(
            training_condition_dir(self.args),
            f"{self.args.training_box_gaussian_prefix}_{training_scene_id(self.args):06d}_{cam_name}.mp4",
        )
        self._write("box", cam_name, output_path, cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))

    def close(self) -> None:
        paths = list(self._paths.values())
        for writer in self._writers.values():
            writer.release()
        self._writers.clear()
        self._paths.clear()
        for path in paths:
            if not os.path.exists(path) or os.path.getsize(path) <= 0:
                raise RuntimeError(f"Streaming training video output is empty: {path}")


@torch.inference_mode()
def render_semantic_camera(
    render,
    points_ego: np.ndarray,
    winner_class: np.ndarray,
    gaussian_scale: float,
    cam_to_ego: np.ndarray,
    intrinsic: np.ndarray,
    palette: np.ndarray,
    args: argparse.Namespace,
    output_path: Optional[str],
    overlay_output_path: Optional[str] = None,
    rgb_path: Optional[str] = None,
    depth_output_path: Optional[str] = None,
    source_type: Optional[np.ndarray] = None,
) -> CameraRenderResult:
    if points_ego.shape[0] == 0:
        image = np.zeros((args.image_height, args.image_width, 3), dtype=np.uint8)
        if output_path is not None:
            write_semantic_condition_image(output_path, image, args)
        if overlay_output_path is not None and rgb_path is not None:
            rgb = load_rgb_image(rgb_path, args)
            cv2.imwrite(overlay_output_path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if depth_output_path is not None:
            cv2.imwrite(depth_output_path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        if export_training_depth_raw(args):
            depth = np.full((args.image_height, args.image_width), float(args.max_depth), dtype=np.float32)
            valid_mask = np.zeros((args.image_height, args.image_width), dtype=np.uint8)
            return CameraRenderResult(rendered_pixels=0, depth=depth, valid_mask=valid_mask, image=image)
        return CameraRenderResult(rendered_pixels=0, image=image)
    if args.dynamic_priority and source_type is not None and np.any(source_type == 2):
        dynamic_mask = source_type == 2
        static_mask = ~dynamic_mask
        static_render = rasterize_semantic_arrays(
            render,
            points_ego[static_mask],
            winner_class[static_mask],
            gaussian_scale,
            cam_to_ego,
            intrinsic,
            args,
        )
        dynamic_render = rasterize_semantic_arrays(
            render,
            points_ego[dynamic_mask],
            winner_class[dynamic_mask],
            gaussian_scale,
            cam_to_ego,
            intrinsic,
            args,
        )
        rendered_arrays = compose_dynamic_over_static(static_render, dynamic_render, args)
    else:
        rendered_arrays = rasterize_semantic_arrays(render, points_ego, winner_class, gaussian_scale, cam_to_ego, intrinsic, args)
    semantic = rendered_arrays.semantic
    alpha = rendered_arrays.alpha
    semantic[alpha < args.alpha_threshold] = 0
    image = palette[np.clip(semantic, 0, palette.shape[0] - 1)].astype(np.uint8)
    if output_path is not None and not write_semantic_condition_image(output_path, image, args):
        raise RuntimeError(f"Failed to write camera render: {output_path}")
    raw_depth = None
    valid_mask = None
    if depth_output_path is not None or export_training_depth_raw(args):
        depth = rendered_arrays.depth
        raw_depth, valid_mask = make_accumulated_depth_raw(depth, alpha, args)
        if depth_output_path is not None:
            depth_image = make_depth_rgb_image(raw_depth, alpha, args)
            if not cv2.imwrite(depth_output_path, cv2.cvtColor(depth_image, cv2.COLOR_RGB2BGR)):
                raise RuntimeError(f"Failed to write Depth RGB render: {depth_output_path}")
    if overlay_output_path is not None and rgb_path is not None:
        rgb = load_rgb_image(rgb_path, args)
        overlay = make_rgb_overlay(rgb, semantic, alpha, palette, args)
        if not cv2.imwrite(overlay_output_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)):
            raise RuntimeError(f"Failed to write RGB overlay render: {overlay_output_path}")
    rendered = int((alpha >= args.alpha_threshold).sum())
    if export_training_depth_raw(args):
        return CameraRenderResult(rendered_pixels=rendered, depth=raw_depth, valid_mask=valid_mask, image=image)
    return CameraRenderResult(rendered_pixels=rendered, image=image)


def load_single_frame_semantic(args: argparse.Namespace, token: str, cam_name: str, palette: np.ndarray) -> str:
    path = os.path.join(args.dataset_path, args.occ_render_folder, args.eval_mode, token, args.semantic_npz_name)
    with np.load(path) as data:
        semantic = np.asarray(data[args.semantic_key])[CAM_DICT[cam_name]]
    image = palette[np.clip(semantic, 0, palette.shape[0] - 1)].astype(np.uint8)
    if image.shape[:2] != (args.image_height, args.image_width):
        image = cv2.resize(image, (args.image_width, args.image_height), interpolation=cv2.INTER_NEAREST)
    output_path = os.path.join(args.save_dir, "single_frame", f"{token}_{cam_name}.png")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    write_semantic_condition_image(output_path, image, args)
    return output_path


def add_title(image_path: str, title: str) -> np.ndarray:
    image = cv2.cvtColor(cv2.imread(image_path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    title_bar = np.zeros((36, image.shape[1], 3), dtype=np.uint8)
    cv2.putText(title_bar, title, (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (235, 235, 235), 1, cv2.LINE_AA)
    return np.concatenate([title_bar, image], axis=0)


def make_combined_surround_image(
    semantic_path: str,
    overlay_path: str,
    depth_path: str,
    output_path: str,
) -> str:
    sections = [
        add_title(semantic_path, "Accumulated OCC Semantic"),
        add_title(overlay_path, "Accumulated OCC Projected on RGB"),
        add_title(depth_path, "Accumulated OCC Depth RGB"),
    ]
    target_width = max(section.shape[1] for section in sections)
    normalized = []
    for section in sections:
        if section.shape[1] != target_width:
            target_height = max(1, int(round(section.shape[0] * target_width / section.shape[1])))
            section = cv2.resize(section, (target_width, target_height), interpolation=cv2.INTER_AREA)
        normalized.append(section)
    combined = np.concatenate(normalized, axis=0)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    if not cv2.imwrite(output_path, cv2.cvtColor(combined, cv2.COLOR_RGB2BGR)):
        raise RuntimeError(f"Failed to write combined surround image: {output_path}")
    return output_path


def load_rgb_image(rgb_path: str, args: argparse.Namespace) -> np.ndarray:
    image_bgr = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise FileNotFoundError(f"Failed to read RGB image: {rgb_path}")
    image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    if image.shape[:2] != (args.image_height, args.image_width):
        image = cv2.resize(image, (args.image_width, args.image_height), interpolation=cv2.INTER_AREA)
    return image


def make_rgb_overlay(
    rgb: np.ndarray,
    semantic: np.ndarray,
    alpha: np.ndarray,
    palette: np.ndarray,
    args: argparse.Namespace,
) -> np.ndarray:
    colors = palette[np.clip(semantic, 0, palette.shape[0] - 1)].astype(np.float32)
    mask = (alpha >= args.alpha_threshold) & (semantic > 0)
    overlay = rgb.astype(np.float32).copy()
    overlay[mask] = overlay[mask] * (1.0 - float(args.overlay_alpha)) + colors[mask] * float(args.overlay_alpha)
    return np.clip(overlay, 0, 255).astype(np.uint8)


def render_token(
    token_index: int,
    token: str,
    cfg: Dict,
    static_tiles: Dict[str, str],
    metadata: Dict,
    render,
    palette: np.ndarray,
    thresholds: np.ndarray,
    ratio_thresholds: np.ndarray,
    args: argparse.Namespace,
    box_render_cfg: Optional[BoxRenderConfig] = None,
    nusc: Optional[Any] = None,
    box_unit_grid: Optional[np.ndarray] = None,
    box_density: Optional[np.ndarray] = None,
    box_frontness: Optional[np.ndarray] = None,
    training_depth_buffers: Optional[Dict[str, List[np.ndarray]]] = None,
    training_valid_buffers: Optional[Dict[str, List[np.ndarray]]] = None,
    training_video_writers: Optional[TrainingVideoStreamWriters] = None,
) -> Dict[str, str]:
    item = item_by_token(cfg, token)
    fine_res = float(metadata["fusion"]["fine_res"])
    gaussian_scale = float(args.gaussian_scale) if args.gaussian_scale is not None else fine_res * 0.5
    origin = np.asarray(metadata["world_grid"]["origin"], dtype=np.float64)
    global_shape = np.asarray(metadata["world_grid"]["shape"], dtype=np.int64)
    tile_cells = tile_cells_from_metadata(metadata, fine_res)
    dynamic_tiles = tile_map(dynamic_snapshot_dir(args.dynamic_occ_dir, token))
    all_tile_names = sorted(set(static_tiles) | set(dynamic_tiles))
    ego_to_global = transform_from_info(item, "ego2global_rotation", "ego2global_translation")

    cam_outputs: Dict[str, str] = {}
    overlay_outputs: Dict[str, str] = {}
    depth_outputs: Dict[str, str] = {}
    box_outputs: Dict[str, str] = {}
    single_outputs: Dict[str, str] = {}
    cache_training_frames = write_training_frame_cache(args)
    for cam_name in args.cams:
        cam_info = item["cams"][cam_name]
        cam_to_ego = make_transform(cam_info["sensor2ego_rotation"], cam_info["sensor2ego_translation"])
        global_to_camera = np.linalg.inv(ego_to_global @ cam_to_ego)
        intrinsic = camera_intrinsic(cam_info, args.image_width, args.image_height)
        paths = [
            (path, source_type)
            for name in all_tile_names
            for path, source_type in ((static_tiles.get(name), 1), (dynamic_tiles.get(name), 2))
            if path
            and tile_may_be_visible(path, origin, global_shape, tile_cells, fine_res, global_to_camera, intrinsic, args)
        ]
        grid_xyz, winner_class, winner_votes, winner_ratio, source_type = merge_visible_tiles(
            paths, origin, fine_res, global_shape, global_to_camera, intrinsic, thresholds, ratio_thresholds, args
        )
        points_world = origin[None, :] + (grid_xyz.astype(np.float32) + 0.5) * fine_res
        points_ego = transform_points(points_world, np.linalg.inv(ego_to_global)).astype(np.float32)
        output_path = (
            os.path.join(args.save_dir, "frames", f"{token_index:06d}_{cam_name}.png")
            if cache_training_frames
            else None
        )
        overlay_path = (
            os.path.join(args.save_dir, "overlay_frames", f"{token_index:06d}_{cam_name}_overlay.png")
            if args.render_rgb_overlay
            else None
        )
        depth_path = (
            os.path.join(args.save_dir, "depth_frames", f"{token_index:06d}_{cam_name}_depth.png")
            if args.render_depth_rgb
            else None
        )
        if overlay_path is not None:
            os.makedirs(os.path.dirname(overlay_path), exist_ok=True)
        if depth_path is not None:
            os.makedirs(os.path.dirname(depth_path), exist_ok=True)
        rgb_path = convert_nuscenes_path(cam_info["data_path"], args.dataset_path) if args.render_rgb_overlay else None
        if output_path is not None:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
        camera_result = render_semantic_camera(
            render,
            points_ego,
            winner_class,
            gaussian_scale,
            cam_to_ego,
            intrinsic,
            palette,
            args,
            output_path,
            overlay_path,
            rgb_path,
            depth_path,
            source_type=source_type,
        )
        rendered = camera_result.rendered_pixels
        if (
            training_video_writers is not None
            and not args.skip_training_semantic_video
            and camera_result.image is not None
        ):
            training_video_writers.write_semantic(cam_name, camera_result.image)
        if export_training_depth_raw(args):
            if camera_result.depth is None or camera_result.valid_mask is None:
                raise RuntimeError(f"Missing raw accumulated depth for token={token}, cam={cam_name}.")
            if training_depth_buffers is not None:
                training_depth_buffers[cam_name].append(camera_result.depth)
            if training_valid_buffers is not None:
                training_valid_buffers[cam_name].append(camera_result.valid_mask)
        vote_range = (int(winner_votes.min()), int(winner_votes.max())) if winner_votes.size else (0, 0)
        ratio_range = (float(winner_ratio.min()), float(winner_ratio.max())) if winner_ratio.size else (0.0, 0.0)
        LOGGER.info(
            "%06d %s voxels=%d rendered_pixels=%d votes=%s vote_ratio=(%.3f, %.3f)",
            token_index,
            cam_name,
            grid_xyz.shape[0],
            rendered,
            vote_range,
            ratio_range[0],
            ratio_range[1],
        )
        cam_outputs[cam_name] = output_path or ""
        if overlay_path is not None:
            overlay_outputs[cam_name] = overlay_path
        if depth_path is not None:
            depth_outputs[cam_name] = depth_path
        if args.compare_single_frame:
            single_outputs[cam_name] = load_single_frame_semantic(args, token, cam_name, palette)
        if args.render_box_gaussian:
            if box_render_cfg is None:
                raise ValueError("--render_box_gaussian requires box_render_cfg.")
            box_path = (
                os.path.join(args.save_dir, "box_gaussian_frames", f"{token_index:06d}_{cam_name}.png")
                if cache_training_frames
                else None
            )
            box_frame = render_box_condition_frame(
                item,
                cam_name,
                box_render_cfg,
                box_unit_grid,
                box_density,
                box_frontness,
                args.box_source,
                nusc,
            )
            if box_path is not None:
                os.makedirs(os.path.dirname(box_path), exist_ok=True)
            if box_path is not None and not cv2.imwrite(box_path, cv2.cvtColor(box_frame, cv2.COLOR_RGB2BGR)):
                raise RuntimeError(f"Failed to write box Gaussian frame: {box_path}")
            if training_video_writers is not None and not args.skip_training_box_videos:
                training_video_writers.write_box(cam_name, box_frame)
            box_outputs[cam_name] = box_path or ""

    if args.skip_surround_outputs:
        return {"semantic": next(iter(cam_outputs.values()), "")}

    surround_path = os.path.join(args.save_dir, "surround", f"{token_index:06d}_surround.png")
    make_surround_image(cam_outputs, surround_path, args.surround_tile_width, not args.no_surround_labels, args.surround_label_height)
    result = {"semantic": surround_path}
    if args.render_rgb_overlay:
        overlay_surround_path = os.path.join(args.save_dir, "overlay_surround", f"{token_index:06d}_overlay_surround.png")
        make_surround_image(
            overlay_outputs,
            overlay_surround_path,
            args.surround_tile_width,
            not args.no_surround_labels,
            args.surround_label_height,
        )
        result["overlay"] = overlay_surround_path
    if args.render_depth_rgb:
        depth_surround_path = os.path.join(args.save_dir, "depth_surround", f"{token_index:06d}_depth_surround.png")
        make_surround_image(
            depth_outputs,
            depth_surround_path,
            args.surround_tile_width,
            not args.no_surround_labels,
            args.surround_label_height,
        )
        result["depth"] = depth_surround_path
    if args.render_box_gaussian:
        box_surround_path = os.path.join(args.save_dir, "box_gaussian_surround", f"{token_index:06d}_box_gaussian_surround.png")
        make_surround_image(
            box_outputs,
            box_surround_path,
            args.surround_tile_width,
            not args.no_surround_labels,
            args.surround_label_height,
        )
        result["box_gaussian"] = box_surround_path
    if args.render_rgb_overlay and args.render_depth_rgb:
        combined_path = os.path.join(args.save_dir, "combined_surround", f"{token_index:06d}_combined_surround.png")
        result["combined"] = make_combined_surround_image(
            semantic_path=surround_path,
            overlay_path=result["overlay"],
            depth_path=result["depth"],
            output_path=combined_path,
        )
    if not args.compare_single_frame:
        return result

    single_surround = os.path.join(args.save_dir, "single_frame", f"{token_index:06d}_single_surround.png")
    make_surround_image(single_outputs, single_surround, args.surround_tile_width, not args.no_surround_labels, args.surround_label_height)
    comparison = np.concatenate(
        [
            add_title(single_surround, "Single-frame Semantic Condition (0.4m voxel)"),
            add_title(surround_path, f"Multi-frame Accumulated Semantic (voxel={fine_res:g}m, lightweight)"),
        ],
        axis=0,
    )
    compare_path = os.path.join(args.save_dir, "compare", f"{token_index:06d}_compare.png")
    os.makedirs(os.path.dirname(compare_path), exist_ok=True)
    cv2.imwrite(compare_path, cv2.cvtColor(comparison, cv2.COLOR_RGB2BGR))
    result["compare"] = compare_path
    return result


def write_metadata(path: str, args: argparse.Namespace, tokens: Sequence[str], source_metadata: Dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "method": "lightweight_scene_occ_sequence_gaussian",
                "static_occ_dir": args.static_occ_dir,
                "dynamic_occ_dir": args.dynamic_occ_dir,
                "tokens": list(tokens),
                "fusion": source_metadata.get("fusion", {}),
                "world_grid": source_metadata.get("world_grid", {}),
                "class_min_valid_votes": args.class_min_valid_votes,
                "class_min_vote_ratios": args.class_min_vote_ratios,
                "default_min_vote_ratio": args.default_min_vote_ratio,
                "dynamic_priority": args.dynamic_priority,
                "dynamic_priority_depth_margin": args.dynamic_priority_depth_margin,
                "compare_single_frame": args.compare_single_frame,
                "render_rgb_overlay": args.render_rgb_overlay,
                "overlay_alpha": args.overlay_alpha,
                "render_depth_rgb": args.render_depth_rgb,
                "depth_color_min": resolve_depth_color_range(args)[0],
                "depth_color_max": resolve_depth_color_range(args)[1],
                "depth_mapping": args.depth_mapping,
                "depth_mapping_gamma": args.depth_mapping_gamma,
                "depth_colormap": args.depth_colormap,
                "combined_view": args.render_rgb_overlay and args.render_depth_rgb,
                "export_training_conditions": args.export_training_conditions,
                "training_condition_dir": training_condition_dir(args) if args.export_training_conditions else None,
                "training_semantic_prefix": args.training_semantic_prefix,
                "training_depth_raw_prefix": args.training_depth_raw_prefix,
                "export_training_depth_raw": export_training_depth_raw(args),
                "training_box_gaussian_prefix": args.training_box_gaussian_prefix,
                "training_repeat": args.training_repeat,
                "training_fps": args.training_fps,
                "training_video_backend": args.training_video_backend,
                "stream_training_videos": args.stream_training_videos,
                "semantic_condition_color_order": args.semantic_condition_color_order,
                "render_box_gaussian": args.render_box_gaussian,
                "box_source": args.box_source,
                "nuscenes_dataroot": args.nuscenes_dataroot or args.dataset_path,
                "nuscenes_version": args.nuscenes_version,
                "box_gaussian_color_mode": args.box_gaussian_color_mode,
                "box_gaussian_render_mode": args.box_gaussian_render_mode,
                "box_gaussian_grid_resolution": args.box_gaussian_grid_resolution,
                "box_gaussian_point_radius": args.box_gaussian_point_radius,
                "box_gaussian_alpha_scale": args.box_gaussian_alpha_scale,
                "box_gaussian_box_frame": args.box_gaussian_box_frame,
                "box_gaussian_box_size_order": args.box_gaussian_box_size_order,
                "box_gaussian_yaw_offset_deg": args.box_gaussian_yaw_offset_deg,
                "box_gaussian_front_axis_sign": args.box_gaussian_front_axis_sign,
                "box_gaussian_draw_boxes": args.box_gaussian_draw_boxes,
                "box_gaussian_draw_heading": args.box_gaussian_draw_heading,
                "box_gaussian_background_color": "255,255,255",
            },
            f,
            indent=2,
            sort_keys=True,
        )


def make_video(args: argparse.Namespace, frame_paths: Sequence[str], video_name: str) -> Optional[str]:
    if not args.make_video:
        return None
    if not frame_paths:
        LOGGER.warning("Skip video %s because no rendered frames were collected.", video_name)
        return None
    output_path = os.path.join(args.save_dir, video_name)
    if shutil.which(args.ffmpeg_path) is None:
        write_cv2_video(frame_paths, output_path, args.fps)
        LOGGER.info("Wrote video with OpenCV fallback: %s", output_path)
        return output_path
    pattern = os.path.join(os.path.dirname(frame_paths[0]), "%06d_" + os.path.basename(frame_paths[0]).split("_", 1)[1])
    cmd = [
        args.ffmpeg_path,
        "-y",
        "-nostdin",
        "-framerate",
        f"{args.fps:g}",
        "-i",
        pattern,
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        output_path,
    ]
    subprocess.run(cmd, check=True, stdin=subprocess.DEVNULL)
    LOGGER.info("Wrote video: %s", output_path)
    return output_path


def write_cv2_video(
    frame_paths: Sequence[str],
    output_path: str,
    fps: float,
    repeat: int = 1,
) -> None:
    if not frame_paths:
        raise ValueError("Cannot write video without frames.")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    first = cv2.imread(frame_paths[0], cv2.IMREAD_COLOR)
    if first is None:
        raise RuntimeError(f"Failed to read video frame: {frame_paths[0]}")
    height, width = first.shape[:2]
    writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter: {output_path}")
    try:
        for frame_path in frame_paths:
            frame = cv2.imread(frame_path, cv2.IMREAD_COLOR)
            if frame is None:
                raise RuntimeError(f"Failed to read video frame: {frame_path}")
            if frame.shape[:2] != (height, width):
                frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            frame = np.ascontiguousarray(frame)
            for _ in range(max(1, int(repeat))):
                writer.write(frame)
    finally:
        writer.release()


def training_condition_dir(args: argparse.Namespace) -> str:
    return args.training_condition_dir or args.save_dir


def training_scene_id(args: argparse.Namespace) -> int:
    return int(args.training_scene_id) if args.training_scene_id is not None else int(args.scene_index)


def repeat_axis0(values: np.ndarray, repeat: int) -> np.ndarray:
    if repeat <= 1:
        return values
    return np.repeat(values, repeat, axis=0)


def save_training_depth_npz(
    path: str,
    depth_frames: Sequence[np.ndarray],
    valid_frames: Sequence[np.ndarray],
    tokens: Sequence[str],
    cam_name: str,
    metadata: Dict,
    args: argparse.Namespace,
) -> None:
    if len(depth_frames) != len(tokens) or len(valid_frames) != len(tokens):
        raise ValueError(
            f"Depth/token count mismatch for {cam_name}: "
            f"depth={len(depth_frames)} valid={len(valid_frames)} tokens={len(tokens)}"
        )
    raw_dtype = np.float16 if args.training_depth_raw_dtype == "float16" else np.float32
    depth = repeat_axis0(np.stack(depth_frames, axis=0), int(args.training_repeat)).astype(raw_dtype, copy=False)
    valid_mask = repeat_axis0(np.stack(valid_frames, axis=0), int(args.training_repeat)).astype(np.uint8, copy=False)
    frame_tokens = np.repeat(np.asarray(tokens), int(args.training_repeat))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(
        path,
        depth=depth,
        valid_mask=valid_mask,
        frame_tokens=frame_tokens,
        keyframe_tokens=np.asarray(tokens),
        camera_name=np.asarray(cam_name),
        min_depth=np.float32(args.min_depth),
        max_depth=np.float32(args.max_depth),
        fps=np.int32(args.training_fps),
        repeat=np.int32(args.training_repeat),
        depth_unit=np.asarray("meter"),
        depth_storage_dtype=np.asarray(args.training_depth_raw_dtype),
        source=np.asarray("accumulated_occ_gaussian_render"),
        fine_res=np.float32(metadata.get("fusion", {}).get("fine_res", np.nan)),
        static_occ_dir=np.asarray(args.static_occ_dir),
        dynamic_occ_dir=np.asarray(args.dynamic_occ_dir or ""),
    )
    LOGGER.info("Wrote accumulated OCC raw depth: %s shape=%s", path, depth.shape)


def make_training_camera_video(
    args: argparse.Namespace,
    cam_name: str,
    output_path: str,
    frame_dir_name: str = "frames",
    description: str = "accumulated OCC semantic",
) -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    pattern = os.path.join(args.save_dir, frame_dir_name, f"%06d_{cam_name}.png")
    frame_paths = sorted(glob.glob(os.path.join(args.save_dir, frame_dir_name, f"*_{cam_name}.png")))
    if not frame_paths:
        raise ValueError(f"No rendered training frames found for {cam_name}: {pattern}")
    if args.training_video_backend == "opencv":
        write_cv2_video(
            frame_paths,
            output_path,
            float(args.training_fps),
            repeat=int(args.training_repeat),
        )
        LOGGER.info("Wrote %s training video with OpenCV/mp4v: %s", description, output_path)
        return
    if args.training_video_backend != "ffmpeg":
        raise ValueError(f"Unsupported training video backend: {args.training_video_backend}")
    if shutil.which(args.ffmpeg_path) is None:
        raise RuntimeError(
            f"--training_video_backend=ffmpeg was requested, but ffmpeg was not found: {args.ffmpeg_path}"
        )
    keyframe_fps = float(args.training_fps) / max(int(args.training_repeat), 1)
    cmd = [
        args.ffmpeg_path,
        "-y",
        "-nostdin",
        "-framerate",
        f"{keyframe_fps:g}",
        "-i",
        pattern,
        "-vf",
        f"fps={int(args.training_fps)}",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
    ]
    cmd.append(output_path)
    subprocess.run(cmd, check=True, stdin=subprocess.DEVNULL)
    LOGGER.info("Wrote %s training video with ffmpeg/libx264: %s", description, output_path)


def write_training_meta(args: argparse.Namespace) -> str:
    output_dir = training_condition_dir(args)
    scene_id = training_scene_id(args)
    item: Dict[str, str] = {"text": "", "type": "video"}
    for cam_name in args.cams:
        item[f"file_path_{cam_name}"] = f"{args.training_rgb_prefix}_{scene_id:06d}_{cam_name}.mp4"
        item[f"control_file_path_{cam_name}"] = f"{args.training_semantic_prefix}_{scene_id:06d}_{cam_name}.mp4"
        if export_training_depth_raw(args):
            item[f"depth_raw_file_path_{cam_name}"] = f"{args.training_depth_raw_prefix}_{scene_id:06d}_{cam_name}.npz"
        if args.render_box_gaussian:
            box_filename = f"{args.training_box_gaussian_prefix}_{scene_id:06d}_{cam_name}.mp4"
            item[f"box_gaussian_file_path_{cam_name}"] = box_filename
            item[f"box_control_file_path_{cam_name}"] = box_filename
    meta_path = os.path.join(output_dir, args.training_meta_name)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump([item], f, indent=2)
    LOGGER.info("Wrote GenieDrive training meta: %s", meta_path)
    return meta_path


def export_training_conditions(
    args: argparse.Namespace,
    tokens: Sequence[str],
    metadata: Dict,
    training_depth_buffers: Dict[str, List[np.ndarray]],
    training_valid_buffers: Dict[str, List[np.ndarray]],
) -> None:
    output_dir = training_condition_dir(args)
    scene_id = training_scene_id(args)
    os.makedirs(output_dir, exist_ok=True)
    for cam_name in args.cams:
        semantic_path = os.path.join(output_dir, f"{args.training_semantic_prefix}_{scene_id:06d}_{cam_name}.mp4")
        if not args.skip_training_semantic_video and not stream_training_videos(args):
            make_training_camera_video(args, cam_name, semantic_path)
        if args.render_box_gaussian and not args.skip_training_box_videos:
            box_path = os.path.join(output_dir, f"{args.training_box_gaussian_prefix}_{scene_id:06d}_{cam_name}.mp4")
            if not stream_training_videos(args):
                make_training_camera_video(
                    args,
                    cam_name,
                    box_path,
                    frame_dir_name="box_gaussian_frames",
                    description="box Gaussian ellipsoid",
                )
        if export_training_depth_raw(args):
            depth_path = os.path.join(output_dir, f"{args.training_depth_raw_prefix}_{scene_id:06d}_{cam_name}.npz")
            save_training_depth_npz(
                depth_path,
                training_depth_buffers[cam_name],
                training_valid_buffers[cam_name],
                tokens,
                cam_name,
                metadata,
                args,
            )
    if not args.skip_training_meta:
        write_training_meta(args)


def main() -> None:
    configure_logging()
    args = parse_args()
    if args.export_training_conditions:
        if int(args.training_repeat) <= 0:
            raise ValueError(f"Expected --training_repeat > 0, got {args.training_repeat}")
        if int(args.training_fps) <= 0:
            raise ValueError(f"Expected --training_fps > 0, got {args.training_fps}")
        if stream_training_videos(args) and args.training_video_backend != "opencv":
            raise ValueError("--stream_training_videos currently requires --training_video_backend=opencv.")
    depth_color_range = resolve_depth_color_range(args)
    cfg = load_cfg(args.info_file)
    tokens = select_tokens(args, cfg)
    validate_dynamic_snapshots(args.dynamic_occ_dir, tokens)
    if not torch.cuda.is_available():
        raise RuntimeError("Gaussian sequence rendering requires CUDA.")
    metadata = load_json(os.path.join(args.static_occ_dir, "metadata.json"))
    ensure_matching_world_grid(metadata, args.dynamic_occ_dir, tokens)
    check_required_ego_margin(tokens, cfg, metadata, args.require_ego_margin_xy)
    thresholds = parse_class_thresholds(args.class_min_valid_votes, args.num_classes, args.default_min_valid_votes)
    ratio_thresholds = parse_class_ratio_thresholds(args.class_min_vote_ratios, args.num_classes, args.default_min_vote_ratio)
    static_tiles = tile_map(args.static_occ_dir)
    render = import_gaussian_renderer(args.rasterizer_path)
    palette = make_palette(args)
    nusc = load_nuscenes(args) if args.render_box_gaussian else None
    box_render_cfg = build_box_render_config(args) if args.render_box_gaussian else None
    box_unit_grid = box_density = box_frontness = None
    if args.render_box_gaussian and args.box_gaussian_render_mode == "splat":
        box_unit_grid, box_density, box_frontness = build_box_unit_ellipsoid_grid(args.box_gaussian_grid_resolution)
    os.makedirs(args.save_dir, exist_ok=True)
    clean_render_frame_dirs(args.save_dir)
    write_metadata(os.path.join(args.save_dir, "metadata.json"), args, tokens, metadata)
    LOGGER.info(
        "Depth RGB color range: %.2fm -> %.2fm, mapping=%s, colormap=%s",
        depth_color_range[0],
        depth_color_range[1],
        args.depth_mapping,
        args.depth_colormap,
    )

    semantic_paths: List[str] = []
    compare_paths: List[str] = []
    overlay_paths: List[str] = []
    depth_paths: List[str] = []
    combined_paths: List[str] = []
    box_paths: List[str] = []
    training_depth_buffers: Dict[str, List[np.ndarray]] = (
        {cam_name: [] for cam_name in args.cams} if export_training_depth_raw(args) else {}
    )
    training_valid_buffers: Dict[str, List[np.ndarray]] = (
        {cam_name: [] for cam_name in args.cams} if export_training_depth_raw(args) else {}
    )
    training_video_writers = TrainingVideoStreamWriters(args) if stream_training_videos(args) else None
    try:
        for idx, token in enumerate(tqdm(tokens, desc="Render sequence", dynamic_ncols=True)):
            outputs = render_token(
                idx,
                token,
                cfg,
                static_tiles,
                metadata,
                render,
                palette,
                thresholds,
                ratio_thresholds,
                args,
                box_render_cfg,
                nusc,
                box_unit_grid,
                box_density,
                box_frontness,
                training_depth_buffers if export_training_depth_raw(args) else None,
                training_valid_buffers if export_training_depth_raw(args) else None,
                training_video_writers,
            )
            semantic_paths.append(outputs["semantic"])
            if "compare" in outputs:
                compare_paths.append(outputs["compare"])
            if "overlay" in outputs:
                overlay_paths.append(outputs["overlay"])
            if "depth" in outputs:
                depth_paths.append(outputs["depth"])
            if "combined" in outputs:
                combined_paths.append(outputs["combined"])
            if "box_gaussian" in outputs:
                box_paths.append(outputs["box_gaussian"])
    finally:
        if training_video_writers is not None:
            training_video_writers.close()
    if args.export_training_conditions:
        export_training_conditions(args, tokens, metadata, training_depth_buffers, training_valid_buffers)
    if args.compare_single_frame:
        make_video(args, compare_paths, args.video_name)
    else:
        make_video(args, semantic_paths, args.video_name)
    make_video(args, semantic_paths, args.semantic_video_name)
    if args.render_rgb_overlay:
        make_video(args, overlay_paths, args.overlay_video_name)
    if args.render_depth_rgb:
        make_video(args, depth_paths, args.depth_video_name)
    make_video(args, combined_paths, args.combined_video_name)
    make_video(args, box_paths, args.box_gaussian_video_name)
    LOGGER.info("Rendered %d sequence frames to %s", len(semantic_paths), args.save_dir)


if __name__ == "__main__":
    main()
