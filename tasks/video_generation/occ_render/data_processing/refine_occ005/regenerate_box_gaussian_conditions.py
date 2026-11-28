#!/usr/bin/env python3
"""Regenerate Box Gaussian OCC005 videos with a non-destructive prefix."""

import argparse
import copy
import json
import logging
import os
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from instance_ellipsoid_renderer import render_analytic_ellipsoid_frame, render_nuscenes_camera_ellipsoid_frame
from instance_gaussian_utils import BOX_COLOR_MODES, RenderConfig
from occ005_constants import SURROUND_CAMERA_ORDER


LOGGER = logging.getLogger("regenerate_box_gaussian_conditions")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Regenerate OCC005 Box Gaussian condition videos without overwriting "
            "existing BOX_GAUSSIAN_OCC005 files."
        )
    )
    parser.add_argument("--dataset_dir", type=Path, required=True)
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=None,
        help="Directory for generated videos/meta. Defaults to --dataset_dir for backward compatibility.",
    )
    parser.add_argument("--info_file", type=Path, required=True)
    parser.add_argument("--input_meta_name", type=str, default="meta_occ005_box_prompt_fun_control.json")
    parser.add_argument("--output_meta_name", type=str, default="meta_occ005_box_regen_prompt_fun_control.json")
    parser.add_argument("--output_prefix", type=str, default="BOX_GAUSSIAN_REGEN_OCC005")
    parser.add_argument("--box_source", choices=("info", "nuscenes"), default="info")
    parser.add_argument("--nuscenes_dataroot", type=Path, default=None)
    parser.add_argument("--nuscenes_version", type=str, default="v1.0-trainval")
    parser.add_argument("--scene_start", type=int, default=0)
    parser.add_argument("--num_scenes", type=int, default=None)
    parser.add_argument("--worker_id", type=int, default=0)
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--frame_stride", type=int, default=6)
    parser.add_argument("--max_keyframes", type=int, default=40)
    parser.add_argument(
        "--cameras",
        type=str,
        default=None,
        help="Comma-separated camera names to render. Defaults to all surround cameras.",
    )
    parser.add_argument("--repeat", type=int, default=6)
    parser.add_argument("--fps", type=float, default=12.0)
    parser.add_argument("--height", type=int, default=704)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--min_depth", type=float, default=0.51)
    parser.add_argument("--max_depth", type=float, default=120.0)
    parser.add_argument("--alpha_scale", type=float, default=0.72)
    parser.add_argument("--grid_resolution", type=int, default=9)
    parser.add_argument("--point_radius", type=int, default=2)
    parser.add_argument("--box_frame", type=str, default="lidar")
    parser.add_argument("--box_size_order", type=str, default="wlh")
    parser.add_argument("--yaw_offset_deg", type=float, default=90.0)
    parser.add_argument("--front_axis_sign", type=int, default=1)
    parser.add_argument(
        "--box_gaussian_color_mode",
        choices=BOX_COLOR_MODES,
        default="semantic_frontness_strong_light",
        help=(
            "Box Gaussian color mode. Defaults to frontness-light so vehicle fronts are brighter "
            "and tails are darker without drawing arrows."
        ),
    )
    parser.add_argument(
        "--disable_box_heading",
        action="store_true",
        help="Deprecated compatibility flag. Box heading arrows are disabled unless --draw_box_heading is set.",
    )
    parser.add_argument("--draw_box_heading", action="store_true")
    parser.add_argument(
        "--skip_meta",
        action="store_true",
        help="Render videos only and do not read or write meta json. Used by the main OCC005 builder.",
    )
    parser.add_argument("--skip_existing", action="store_true", default=True)
    parser.add_argument("--no_skip_existing", dest="skip_existing", action="store_false")
    parser.add_argument(
        "--link_referenced_inputs",
        action="store_true",
        help="Symlink input videos referenced by the source meta into --output_dir.",
    )
    parser.add_argument("--overwrite_meta", action="store_true")
    return parser.parse_args()


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")


def load_pickle(path: Path) -> Dict[str, Any]:
    with path.open("rb") as handle:
        return pickle.load(handle)


def load_json(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise TypeError(f"Expected a list of metadata items in {path}.")
    return data


def selected_scene_indices(
    scene_count: int,
    scene_start: int,
    num_scenes: int | None,
    worker_id: int,
    num_workers: int,
) -> List[int]:
    scene_end = scene_count if num_scenes is None else min(scene_count, scene_start + num_scenes)
    indices = list(range(scene_start, scene_end))
    if num_workers <= 1:
        return indices
    if worker_id < 0 or worker_id >= num_workers:
        raise ValueError(f"worker_id must be in [0, {num_workers}), got {worker_id}.")
    return [idx for idx in indices if idx % num_workers == worker_id]


def select_keyframes(tokens: Sequence[str], frame_stride: int, max_keyframes: int) -> List[str]:
    selected = list(tokens[:: max(1, frame_stride)])
    if max_keyframes > 0:
        return selected[:max_keyframes]
    return selected


def make_render_config(args: argparse.Namespace) -> RenderConfig:
    return RenderConfig(
        image_height=args.height,
        image_width=args.width,
        grid_resolution=args.grid_resolution,
        point_radius=args.point_radius,
        min_depth=args.min_depth,
        max_depth=args.max_depth,
        alpha_scale=args.alpha_scale,
        semantic_weight=1.0,
        box_frame=args.box_frame,
        box_size_order=args.box_size_order,
        render_mode="analytic",
        yaw_offset_deg=args.yaw_offset_deg,
        draw_boxes=False,
        draw_box_heading=bool(args.draw_box_heading and not args.disable_box_heading),
        box_line_thickness=2,
        front_axis_sign=args.front_axis_sign,
        color_mode=args.box_gaussian_color_mode,
    )


def selected_cameras(cameras: str | None) -> List[str]:
    if cameras is None:
        return list(SURROUND_CAMERA_ORDER)
    selected = [camera.strip() for camera in cameras.split(",") if camera.strip()]
    if not selected:
        raise ValueError("--cameras was provided but no camera names were parsed.")
    invalid = [camera for camera in selected if camera not in SURROUND_CAMERA_ORDER]
    if invalid:
        raise ValueError(f"Unsupported camera names in --cameras: {invalid}")
    return selected


def write_video(frames: Sequence[np.ndarray], output_path: Path, fps: float, repeat: int) -> None:
    if not frames:
        raise ValueError(f"No frames to write for {output_path}.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {output_path}.")
    for frame in frames:
        if frame.shape[:2] != (height, width):
            raise ValueError(f"Inconsistent frame shape {frame.shape}; expected {(height, width)}.")
        bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        for _ in range(max(1, repeat)):
            writer.write(bgr)
    writer.release()
    if not output_path.exists() or output_path.stat().st_size == 0:
        raise RuntimeError(f"Video output is empty: {output_path}.")


def render_scene_camera(
    scene_idx: int,
    cam_name: str,
    keyframe_tokens: Sequence[str],
    info_by_token: Dict[str, Dict[str, Any]],
    render_cfg: RenderConfig,
) -> List[np.ndarray]:
    frames: List[np.ndarray] = []
    for token in keyframe_tokens:
        item = info_by_token.get(token)
        if item is None:
            raise KeyError(f"Scene {scene_idx:06d} token not found in info file: {token}")
        frames.append(render_analytic_ellipsoid_frame(item, cam_name, render_cfg))
    return frames


def load_nuscenes(args: argparse.Namespace) -> Any:
    if args.box_source != "nuscenes":
        return None
    if args.nuscenes_dataroot is None:
        raise ValueError("--nuscenes_dataroot is required when --box_source=nuscenes.")
    try:
        from nuscenes.nuscenes import NuScenes
    except ImportError as exc:
        raise ImportError("nuscenes-devkit is required for --box_source=nuscenes.") from exc
    return NuScenes(version=args.nuscenes_version, dataroot=str(args.nuscenes_dataroot), verbose=False)


def render_scene_camera_nuscenes(
    scene_idx: int,
    cam_name: str,
    keyframe_tokens: Sequence[str],
    info_by_token: Dict[str, Dict[str, Any]],
    nusc: Any,
    render_cfg: RenderConfig,
) -> List[np.ndarray]:
    frames: List[np.ndarray] = []
    for token in keyframe_tokens:
        item = info_by_token.get(token)
        if item is None:
            raise KeyError(f"Scene {scene_idx:06d} token not found in info file: {token}")
        sample_data_token = item["cams"][cam_name].get("sample_data_token")
        if sample_data_token is None:
            raise KeyError(f"Scene {scene_idx:06d} {cam_name} missing sample_data_token.")
        _, boxes, camera_intrinsic = nusc.get_sample_data(sample_data_token)
        sample_data = nusc.get("sample_data", sample_data_token)
        frames.append(render_nuscenes_camera_ellipsoid_frame(
            boxes, camera_intrinsic, render_cfg,
            source_width=int(sample_data["width"]),
            source_height=int(sample_data["height"]),
        ))
    return frames


def update_meta_items(meta_items: List[Dict[str, Any]], output_prefix: str) -> List[Dict[str, Any]]:
    updated_items = copy.deepcopy(meta_items)
    for scene_idx, item in enumerate(updated_items):
        for key, value in list(item.items()):
            if isinstance(value, str) and value.endswith(".mp4"):
                item[key] = Path(value).name
            if key.startswith("box_gaussian_shaded_file_path_"):
                item.pop(key, None)
        for cam_name in SURROUND_CAMERA_ORDER:
            filename = f"{output_prefix}_{scene_idx:06d}_{cam_name}.mp4"
            item[f"box_gaussian_file_path_{cam_name}"] = filename
            item[f"box_control_file_path_{cam_name}"] = filename
    return updated_items


def iter_referenced_video_paths(meta_items: Sequence[Dict[str, Any]]) -> Sequence[str]:
    paths: List[str] = []
    seen: set[str] = set()
    for item in meta_items:
        for value in item.values():
            if not isinstance(value, str) or not value.endswith(".mp4"):
                continue
            filename = Path(value).name
            if filename in seen:
                continue
            seen.add(filename)
            paths.append(filename)
    return paths


def link_referenced_inputs(meta_items: Sequence[Dict[str, Any]], dataset_dir: Path, output_dir: Path) -> None:
    if dataset_dir == output_dir:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    missing_count = 0
    for relative_path in iter_referenced_video_paths(meta_items):
        source_path = dataset_dir / relative_path
        target_path = output_dir / relative_path
        if target_path.exists() or target_path.is_symlink():
            continue
        if not source_path.exists():
            missing_count += 1
            continue
        target_path.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(source_path, target_path)
    if missing_count:
        LOGGER.warning("Skipped %d referenced input videos that are missing in %s.", missing_count, dataset_dir)


def write_meta(meta_items: List[Dict[str, Any]], output_path: Path, overwrite: bool) -> None:
    if output_path.exists() and not overwrite:
        LOGGER.info("Meta already exists and will be preserved: %s", output_path)
        return
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(meta_items, handle, ensure_ascii=False, indent=2)
    tmp_path.replace(output_path)
    LOGGER.info("Wrote meta: %s", output_path)


def main() -> None:
    args = parse_args()
    configure_logging()

    info_file = args.info_file.resolve()
    dataset_dir = args.dataset_dir.resolve()
    output_dir = args.output_dir.resolve() if args.output_dir is not None else dataset_dir
    output_meta_path = output_dir / args.output_meta_name

    cfg = load_pickle(info_file)
    scene_tokens = cfg.get("scene_tokens")
    infos = cfg.get("infos")
    if scene_tokens is None or infos is None:
        raise KeyError(f"{info_file} must contain scene_tokens and infos.")
    meta_items = [] if args.skip_meta else load_json(dataset_dir / args.input_meta_name)
    if args.link_referenced_inputs and not args.skip_meta:
        link_referenced_inputs(meta_items, dataset_dir, output_dir)
    info_by_token = {item["token"]: item for item in infos}
    render_cfg = make_render_config(args)
    camera_names = selected_cameras(args.cameras)
    nusc = load_nuscenes(args)

    total_scenes = len(scene_tokens) if args.skip_meta else min(len(scene_tokens), len(meta_items))
    scene_indices = selected_scene_indices(
        total_scenes,
        args.scene_start,
        args.num_scenes,
        args.worker_id,
        args.num_workers,
    )
    LOGGER.info(
        "Regenerating %d scenes from %s into %s with yaw_offset_deg=%s (worker %d/%d).",
        len(scene_indices),
        dataset_dir,
        output_dir,
        args.yaw_offset_deg,
        args.worker_id,
        args.num_workers,
    )

    for scene_idx in scene_indices:
        keyframe_tokens = select_keyframes(scene_tokens[scene_idx], args.frame_stride, args.max_keyframes)
        if not keyframe_tokens:
            raise ValueError(f"Scene {scene_idx:06d} has no selected keyframes.")
        LOGGER.info("Scene %06d: %d keyframes.", scene_idx, len(keyframe_tokens))
        for cam_name in camera_names:
            output_path = output_dir / f"{args.output_prefix}_{scene_idx:06d}_{cam_name}.mp4"
            if args.skip_existing and output_path.exists() and output_path.stat().st_size > 0:
                LOGGER.info("Skip existing: %s", output_path.name)
                continue
            if args.box_source == "nuscenes":
                frames = render_scene_camera_nuscenes(
                    scene_idx,
                    cam_name,
                    keyframe_tokens,
                    info_by_token,
                    nusc,
                    render_cfg,
                )
            else:
                frames = render_scene_camera(scene_idx, cam_name, keyframe_tokens, info_by_token, render_cfg)
            write_video(frames, output_path, args.fps, args.repeat)
            LOGGER.info("Wrote %s", output_path.name)

    if args.skip_meta:
        LOGGER.info("Skipped meta read/write by request.")
    elif args.scene_start == 0 and args.num_scenes in (None, total_scenes) and args.worker_id == 0:
        write_meta(update_meta_items(meta_items, args.output_prefix), output_meta_path, args.overwrite_meta)
    else:
        LOGGER.info("Partial scene range requested; meta was not rewritten.")


if __name__ == "__main__":
    main()
