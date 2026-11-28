#!/usr/bin/env python3
"""Render Box Gaussian videos for the direct single-frame OCC condition path."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REFINE_OCC005_DIR = Path(__file__).resolve().parent / "refine_occ005"
if str(REFINE_OCC005_DIR) not in sys.path:
    sys.path.insert(0, str(REFINE_OCC005_DIR))

from condition_contract import CONDITION_PROFILES, condition_output_size, validate_training_condition_settings  # noqa: E402
from condition_metadata import validate_video_size  # noqa: E402
from exo2world_geometry import SOURCE_IMAGE_HEIGHT, SOURCE_IMAGE_WIDTH  # noqa: E402
from instance_gaussian_utils import RenderConfig  # noqa: E402
from nuscenes_api_index import build_nuscenes_api_cfg, parse_camera_names  # noqa: E402
from project_scene_occ_snapshot_to_rgb_gaussian import item_by_token  # noqa: E402
from render_scene_occ_sequence_gaussian import load_nuscenes, render_box_condition_frame  # noqa: E402

LOGGER = logging.getLogger("render_single_frame_box_gaussian")
DEFAULT_BOX_PREFIX = "BOX_GAUSSIAN_NUSC_FRONTNESS"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Render per-camera Box Gaussian condition videos for datasets prepared by "
            "render_single_frame_occ_gaussian.py. The script preserves the existing RGB/Semantic "
            "OCC meta fields and appends box_gaussian_file_path_* plus "
            "box_control_file_path_* entries."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset_path", type=Path, default=Path("data"))
    parser.add_argument("--eval_mode", type=str, default="train")
    parser.add_argument("--index_source", choices=("nuscenes",), default="nuscenes")
    parser.add_argument("--camera_names", type=str, default="CAM_FRONT,CAM_RIGHT,CAM_BACK,CAM_LEFT")
    parser.add_argument("--ego_pose_channel", type=str, default="LIDAR_TOP")
    parser.add_argument("--allow_missing_cameras", action="store_true")
    parser.add_argument("--save_folder", type=Path, default=Path("videos_train"))
    parser.add_argument("--meta_in", type=Path, default=None)
    parser.add_argument("--meta_out", type=Path, default=None)
    parser.add_argument("--scene_start", type=int, default=0)
    parser.add_argument("--num_scenes", type=int, default=None)
    parser.add_argument("--semantic_repeat", type=int, default=1)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--box_prefix", type=str, default=DEFAULT_BOX_PREFIX)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument(
        "--allow_approximate_semantic_render", action="store_true", help="Allow diagnostic non-native sizes."
    )

    parser.add_argument("--image_width", type=int, default=0, help="0 means match the semantic OCC video width.")
    parser.add_argument("--image_height", type=int, default=0, help="0 means match the semantic OCC video height.")
    parser.add_argument("--condition_profile", choices=CONDITION_PROFILES, default="native")
    parser.add_argument("--min_depth", type=float, default=0.51)
    parser.add_argument("--max_depth", type=float, default=120.0)
    parser.add_argument("--box_source", choices=("nuscenes",), default="nuscenes")
    parser.add_argument("--nuscenes_dataroot", type=Path, default=None)
    parser.add_argument("--nuscenes_version", type=str, default="v1.0-trainval")
    parser.add_argument("--box_gaussian_color_mode", type=str, default="semantic_frontness_strong_light")
    parser.add_argument("--box_gaussian_render_mode", choices=("analytic", "splat"), default="analytic")
    parser.add_argument("--box_gaussian_grid_resolution", type=int, default=9)
    parser.add_argument("--box_gaussian_point_radius", type=int, default=2)
    parser.add_argument("--box_gaussian_alpha_scale", type=float, default=0.72)
    parser.add_argument("--box_gaussian_box_frame", choices=("lidar", "ego"), default="lidar")
    parser.add_argument("--box_gaussian_box_size_order", choices=("auto", "lwh", "wlh"), default="wlh")
    parser.add_argument(
        "--box_gaussian_yaw_offset_deg",
        type=float,
        default=0.0,
        help="Extra yaw offset for debug rendering. The direct Exo2World path defaults to official camera boxes.",
    )
    parser.add_argument("--box_gaussian_front_axis_sign", type=int, choices=(-1, 1), default=1)
    parser.add_argument("--box_gaussian_draw_boxes", action="store_true")
    return parser.parse_args()


def resolve_output_dir(dataset_path: Path, save_folder: Path) -> Path:
    return save_folder if save_folder.is_absolute() else dataset_path / save_folder


def load_index_cfg(args: argparse.Namespace, dataset_path: Path) -> dict[str, Any]:
    LOGGER.info(
        "Loading cfg from official nuScenes API: dataroot=%s version=%s",
        dataset_path,
        args.nuscenes_version,
    )
    return build_nuscenes_api_cfg(
        dataset_path=dataset_path,
        version=args.nuscenes_version,
        camera_names=args.camera_names,
        ego_pose_channel=args.ego_pose_channel,
        allow_missing_cameras=bool(args.allow_missing_cameras),
        eval_mode=args.eval_mode,
    )


def load_meta(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        meta = json.load(handle)
    if not isinstance(meta, list):
        raise ValueError(f"Expected list metadata in {path}, got {type(meta).__name__}")
    return meta


def write_meta(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def row_camera_names(row: dict[str, Any]) -> tuple[str, ...]:
    return parse_camera_names(row.get("camera_names"))


def resolve_media_path(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def video_spec(path: Path) -> tuple[int, int, float]:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise FileNotFoundError(f"Failed to open video: {path}")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid video size for {path}: {width}x{height}")
        return width, height, fps
    finally:
        cap.release()


def render_config(args: argparse.Namespace, width: int, height: int) -> RenderConfig:
    validate_training_condition_settings(args, kind="box")
    return RenderConfig(
        image_height=height,
        image_width=width,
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
        box_line_thickness=2,
        front_axis_sign=int(args.box_gaussian_front_axis_sign),
        color_mode=args.box_gaussian_color_mode,
    )


def selected_tokens(scene_tokens: Iterable[str], semantic_repeat: int) -> list[str]:
    return list(scene_tokens)[:: max(int(semantic_repeat), 1)]


def make_writer(path: Path, width: int, height: int, fps: float, overwrite: bool) -> cv2.VideoWriter | None:
    if path.exists() and path.stat().st_size > 0 and not overwrite:
        validate_video_size(path, width, height)
        LOGGER.info("Skip existing Box Gaussian video: %s", path)
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter: {path}")
    return writer


def render_scene_boxes(
    row: dict[str, Any],
    scene_index: int,
    output_index: int,
    cfg: dict[str, Any],
    nusc: Any,
    output_dir: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    scene_tokens = cfg["scene_tokens"][scene_index]
    tokens = selected_tokens(scene_tokens, args.semantic_repeat)
    if not tokens:
        raise ValueError(f"No tokens selected for scene_index={scene_index}")

    updated = dict(row)
    updated["camera_names"] = list(row_camera_names(row))
    updated["view_count"] = len(updated["camera_names"])
    updated["condition_box_source"] = args.box_source
    updated["condition_box_prefix"] = args.box_prefix

    for cam_name in row_camera_names(row):
        semantic_value = row.get(f"control_file_path_{cam_name}")
        if not semantic_value:
            raise KeyError(f"Missing control_file_path_{cam_name} in metadata row {output_index}")
        semantic_path = resolve_media_path(output_dir, str(semantic_value))
        semantic_width, semantic_height, semantic_fps = video_spec(semantic_path)
        width = int(args.image_width) if int(args.image_width) > 0 else semantic_width
        height = int(args.image_height) if int(args.image_height) > 0 else semantic_height
        if (width, height) != (semantic_width, semantic_height):
            raise ValueError("Box and Semantic OCC conditions must have the same resolution.")
        if not args.allow_approximate_semantic_render:
            if (width, height) != condition_output_size(args):
                raise ValueError(f"Box output size differs from profile {args.condition_profile}.")
            if row.get("condition_profile", "native") != args.condition_profile:
                raise ValueError("Box and OCC condition profiles differ.")
            for token in tokens:
                camera = item_by_token(cfg, token)["cams"][cam_name]
                if (camera["image_width"], camera["image_height"]) != (SOURCE_IMAGE_WIDTH, SOURCE_IMAGE_HEIGHT):
                    raise ValueError(f"Native camera size mismatch for {token}/{cam_name}")
        fps = float(args.fps or semantic_fps or 10.0)
        box_name = f"{args.box_prefix}_{output_index:06d}_{cam_name}.mp4"
        box_path = output_dir / box_name

        if args.dry_run:
            LOGGER.info("DRY RUN scene=%06d cam=%s tokens=%d -> %s", scene_index, cam_name, len(tokens), box_path)
        else:
            writer = make_writer(box_path, width, height, fps, args.overwrite)
            if writer is not None:
                cfg_for_camera = render_config(args, width=width, height=height)
                try:
                    for token in tokens:
                        item = item_by_token(cfg, token)
                        frame_rgb = render_box_condition_frame(
                            item=item,
                            cam_name=cam_name,
                            render_cfg=cfg_for_camera,
                            unit_grid=None,
                            density=None,
                            frontness=None,
                            box_source=args.box_source,
                            nusc=nusc,
                        )
                        writer.write(cv2.cvtColor(np.ascontiguousarray(frame_rgb), cv2.COLOR_RGB2BGR))
                finally:
                    writer.release()

        updated[f"box_gaussian_file_path_{cam_name}"] = box_name
        updated[f"box_control_file_path_{cam_name}"] = box_name

    return updated


def main() -> None:
    args = parse_args()
    validate_training_condition_settings(args, kind="box")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    dataset_path = args.dataset_path.resolve()
    output_dir = resolve_output_dir(dataset_path, args.save_folder).resolve()
    meta_in = args.meta_in or output_dir / "meta.json"
    meta_out = args.meta_out or output_dir / "meta_box_gaussian.json"

    cfg = load_index_cfg(args, dataset_path)
    rows = load_meta(meta_in)
    start = int(args.scene_start)
    end = len(rows) if args.num_scenes is None else min(len(rows), int(args.num_scenes))
    nusc_args = argparse.Namespace(
        box_source=args.box_source,
        nuscenes_dataroot=str(args.nuscenes_dataroot or dataset_path),
        dataset_path=str(dataset_path),
        nuscenes_version=args.nuscenes_version,
    )
    nusc = load_nuscenes(nusc_args) if args.box_source == "nuscenes" else None

    updated_rows = [dict(row) for row in rows]
    for output_index in range(end):
        scene_index = start + output_index
        if scene_index >= len(cfg["scene_tokens"]):
            raise IndexError(f"scene_index={scene_index} is outside cfg scene_tokens length={len(cfg['scene_tokens'])}")
        LOGGER.info("Render Box Gaussian scene=%06d output=%06d", scene_index, output_index)
        updated_rows[output_index] = render_scene_boxes(
            row=rows[output_index],
            scene_index=scene_index,
            output_index=output_index,
            cfg=cfg,
            nusc=nusc,
            output_dir=output_dir,
            args=args,
        )

    if not args.dry_run:
        write_meta(meta_out, updated_rows)
        LOGGER.info("Wrote Box Gaussian metadata: %s", meta_out)


if __name__ == "__main__":
    main()
