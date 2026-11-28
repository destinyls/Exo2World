#!/usr/bin/env python3
"""Render single-frame Semantic OCC videos from raw OCC volumes.

This path is the direct-condition counterpart of refine_occ005: raw
``labels.npz`` volumes are converted to 3D points, transformed with the frame
pose from the official nuScenes API index, and rasterized into each surround camera with
``occ_rasterizer``. The output metadata stays compatible with the existing
OCC + Box training code.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from tqdm import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
REFINE_OCC005_DIR = SCRIPT_DIR / "refine_occ005"
REFINE_TOOLS_DIR = REFINE_OCC005_DIR / "tools"
for path in (SCRIPT_DIR, REFINE_OCC005_DIR, REFINE_TOOLS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from condition_contract import CONDITION_PROFILES, condition_output_size, validate_training_condition_settings  # noqa: E402
from condition_metadata import save_meta_json, validate_video_size  # noqa: E402
from driving_prompt_utils import build_info_lookup  # noqa: E402
from exo2world_geometry import (  # noqa: E402
    OCC_COARSE_ORIGIN,
    OCC_COARSE_RES,
    SOURCE_IMAGE_HEIGHT,
    SOURCE_IMAGE_WIDTH,
    preprocess_frame,
)
from nuscenes_api_index import build_nuscenes_api_cfg, build_rgb_path_list  # noqa: E402
from occ005_constants import LEGACY_OPENCV_SEMANTIC_COLORS, SEMANTIC_COLORS  # noqa: E402
from project_raw_occ_to_rgb import occ_to_world, raw_occ_points, resolve_occ_path  # noqa: E402
from project_scene_occ_snapshot_to_rgb_gaussian import (  # noqa: E402
    camera_intrinsic,
    import_gaussian_renderer,
    make_transform,
    transform_from_info,
    transform_points,
)

LOGGER = logging.getLogger("render_single_frame_occ_gaussian")
DEFAULT_SEMANTIC_PREFIX = "SEMANTIC"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render RGB and Semantic OCC videos from raw single-frame OCC volumes.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset_path", type=Path, default=Path("data"))
    parser.add_argument("--eval_mode", type=str, default="train")
    parser.add_argument("--index_source", choices=("nuscenes",), default="nuscenes")
    parser.add_argument("--nuscenes_version", type=str, default="v1.0-trainval")
    parser.add_argument("--camera_names", type=str, default="CAM_FRONT,CAM_RIGHT,CAM_BACK,CAM_LEFT")
    parser.add_argument("--ego_pose_channel", type=str, default="LIDAR_TOP")
    parser.add_argument("--allow_missing_cameras", action="store_true")
    parser.add_argument("--occ_base_path", type=Path, default=None)
    parser.add_argument("--occ_render_folder", type=str, default="gt_occ_conditions")
    parser.add_argument("--save_folder", type=Path, default=Path("videos_train_single_frame_occ_box_1920x1080"))
    parser.add_argument("--max_workers", type=int, default=16)
    parser.add_argument("--semantic_repeat", type=int, default=1)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--num_scenes", type=int, default=None)
    parser.add_argument("--scene_start", type=int, default=0)
    parser.add_argument("--max_frames_per_scene", type=int, default=None)
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--dry_run", action="store_true")

    parser.add_argument("--prompt_mode", choices=("empty", "generic", "semantic"), default="semantic")
    parser.add_argument("--prompt_prefix", type=str, default="")
    parser.add_argument("--prompt_suffix", type=str, default="")
    parser.add_argument("--prompt_max_semantic_frames", type=int, default=4)
    parser.add_argument("--prompt_min_class_pixels", type=int, default=200)

    parser.add_argument("--semantic_prefix", type=str, default=DEFAULT_SEMANTIC_PREFIX)
    parser.add_argument("--image_width", type=int, default=SOURCE_IMAGE_WIDTH)
    parser.add_argument("--image_height", type=int, default=SOURCE_IMAGE_HEIGHT)
    parser.add_argument("--condition_profile", choices=CONDITION_PROFILES, default="native")
    parser.add_argument("--num_classes", type=int, default=20)
    parser.add_argument("--rasterizer_path", type=Path, default=Path("occ_rasterizer"))
    parser.add_argument(
        "--semantic_render_backend",
        choices=("gaussian", "point_splat"),
        default="gaussian",
        help="Use the CUDA Gaussian extension or a portable depth-buffer point splat.",
    )
    parser.add_argument(
        "--point_splat_radius",
        type=int,
        default=1,
        help="Pixel radius used by the point_splat backend.",
    )
    parser.add_argument("--gaussian_opacity", type=float, default=0.90)
    parser.add_argument("--gaussian_scale", type=float, default=0.08)
    parser.add_argument("--alpha_threshold", type=float, default=0.15)
    parser.add_argument("--max_points", type=int, default=0)
    parser.add_argument("--semantic_condition_color_order", choices=("rgb", "legacy_opencv"), default="rgb")
    parser.add_argument(
        "--allow_approximate_semantic_render",
        action="store_true",
        help="Allow point_splat, point thinning, or non-original raster settings for diagnostics only.",
    )

    parser.add_argument("--occ_key", type=str, default="semantics")
    parser.add_argument("--mask_key", type=str, default=None)
    parser.add_argument("--occ_frame", choices=("ego", "lidar"), default="ego")
    parser.add_argument("--coarse_origin", nargs=3, type=float, default=OCC_COARSE_ORIGIN)
    parser.add_argument("--coarse_res", nargs=3, type=float, default=OCC_COARSE_RES)
    parser.add_argument("--static_classes", type=str, default="")
    parser.add_argument(
        "--ignore_classes",
        type=str,
        default="0,17,255",
        help="Classes filtered from raw occupancy labels before rendering.",
    )
    return parser.parse_args()


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def default_occ_base_path(dataset_path: Path) -> Path:
    return dataset_path / "gts"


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


def resolve_output_dir(dataset_path: Path, save_folder: Path) -> Path:
    return save_folder if save_folder.is_absolute() else dataset_path / save_folder


def parse_int_list(value: str) -> tuple[int, ...]:
    if not value.strip():
        return tuple()
    return tuple(int(item.strip()) for item in value.split(",") if item.strip())


def validate_semantic_render_contract(args: argparse.Namespace) -> None:
    if args.allow_approximate_semantic_render:
        return

    validate_training_condition_settings(args, kind="semantic")

    if (args.image_width, args.image_height) != condition_output_size(args):
        raise ValueError(
            "Conditions must be rendered at native 1920x1080, or at 1280x704 with --condition_profile training_1280. "
            "Use --allow_approximate_semantic_render only for diagnostic outputs."
        )


def selected_scene_tokens(cfg: dict[str, Any], scene_start: int, num_scenes: int | None) -> list[list[str]]:
    scene_tokens = cfg["scene_tokens"]
    if num_scenes is None:
        return scene_tokens[scene_start:]
    return scene_tokens[scene_start : scene_start + num_scenes]


def limit_scene_frames(scene_tokens: list[list[str]], max_frames_per_scene: int | None) -> list[list[str]]:
    if max_frames_per_scene is None:
        return scene_tokens
    if max_frames_per_scene <= 0:
        raise ValueError("max_frames_per_scene must be positive")
    return [tokens[:max_frames_per_scene] for tokens in scene_tokens]


def semantic_outputs_exist(
    save_folder: Path,
    scene_idx: int,
    semantic_prefix: str,
    camera_names: Sequence[str],
) -> bool:
    for cam_name in camera_names:
        path = save_folder / f"{semantic_prefix}_{scene_idx:06d}_{cam_name}.mp4"
        if not path.exists() or path.stat().st_size <= 0:
            return False
    return True


def make_writer(path: Path, width: int, height: int, fps: float) -> cv2.VideoWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter: {path}")
    return writer


def rgb_outputs_exist(save_folder: Path, scene_idx: int, camera_names: Sequence[str]) -> bool:
    for cam_name in camera_names:
        path = save_folder / f"RGB_{scene_idx:06d}_{cam_name}.mp4"
        if not path.exists() or path.stat().st_size <= 0:
            return False
    return True


def save_one_rgb_video_resized(
    frame_paths: Sequence[str],
    save_path: Path,
    width: int,
    height: int,
    fps: float,
    skip_existing: bool,
    allow_resize: bool = False,
) -> Path:
    if skip_existing and save_path.exists() and save_path.stat().st_size > 0:
        validate_video_size(save_path, width, height)
        return save_path
    if not frame_paths:
        raise ValueError(f"Empty RGB frame list for {save_path}")

    writer = make_writer(save_path, width, height, fps)
    try:
        for frame_path in frame_paths:
            image = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(f"Failed to read RGB image: {frame_path}")
            if image.shape[:2] != (height, width):
                if not allow_resize:
                    raise ValueError(
                        f"RGB frame {frame_path} has size {image.shape[:2]}, expected native {(height, width)}"
                    )
                image = preprocess_frame(image, target_width=width, target_height=height)
            writer.write(np.ascontiguousarray(image))
    finally:
        writer.release()
    return save_path


def save_rgb_videos_resized(
    rgb_path_list: list[dict[str, list[str]]],
    save_folder: Path,
    width: int,
    height: int,
    fps: float,
    max_workers: int,
    skip_existing: bool,
    camera_names: Sequence[str],
    allow_resize: bool = False,
) -> None:
    tasks = []
    for scene_idx, scene_cams in enumerate(rgb_path_list):
        if skip_existing and rgb_outputs_exist(save_folder, scene_idx, camera_names):
            for camera in camera_names:
                validate_video_size(save_folder / f"RGB_{scene_idx:06d}_{camera}.mp4", width, height)
            LOGGER.info("Skip existing RGB videos for scene %06d", scene_idx)
            continue
        for cam_name in camera_names:
            tasks.append((scene_cams[cam_name], save_folder / f"RGB_{scene_idx:06d}_{cam_name}.mp4"))

    if not tasks:
        return
    with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as executor:
        futures = [
            executor.submit(
                save_one_rgb_video_resized,
                frame_paths,
                save_path,
                width,
                height,
                fps,
                skip_existing,
                allow_resize,
            )
            for frame_paths, save_path in tasks
        ]
        progress = tqdm(
            as_completed(futures),
            total=len(futures),
            desc="Saving resized RGB videos",
            dynamic_ncols=True,
        )
        for future in progress:
            future.result()


def maybe_limit_points(points: np.ndarray, semantic: np.ndarray, max_points: int) -> tuple[np.ndarray, np.ndarray]:
    if max_points <= 0 or points.shape[0] <= max_points:
        return points, semantic
    indices = np.linspace(0, points.shape[0] - 1, int(max_points), dtype=np.int64)
    return points[indices], semantic[indices]


def palette_for_args(args: argparse.Namespace) -> np.ndarray:
    if args.semantic_condition_color_order == "legacy_opencv":
        return LEGACY_OPENCV_SEMANTIC_COLORS.copy()
    return SEMANTIC_COLORS.copy()


def condition_bgr_frame(image_rgb: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    if args.semantic_condition_color_order == "legacy_opencv":
        return np.ascontiguousarray(image_rgb)
    return np.ascontiguousarray(cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))


@torch.inference_mode()
def rasterize_semantic_frame(
    render: Any,
    points_ego: np.ndarray,
    semantic: np.ndarray,
    gaussian_scale: float,
    cam_to_ego: np.ndarray,
    intrinsic: np.ndarray,
    palette: np.ndarray,
    args: argparse.Namespace,
) -> np.ndarray:
    if points_ego.shape[0] == 0:
        image_rgb = np.zeros((args.image_height, args.image_width, 3), dtype=np.uint8)
        return condition_bgr_frame(image_rgb, args)

    device = torch.device("cuda")
    xyz = torch.from_numpy(points_ego).to(device=device, dtype=torch.float32)
    rgb_feat = torch.zeros((xyz.shape[0], 3), device=device, dtype=torch.float32)
    sem_feat = torch.zeros((xyz.shape[0], args.num_classes), device=device, dtype=torch.float32)
    classes = torch.from_numpy(np.clip(semantic, 0, args.num_classes - 1)).to(device=device, dtype=torch.long)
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
    semantic_image = torch.argmax(package["render_feat"], dim=0).detach().cpu().numpy().astype(np.uint8)
    alpha = package["render_alpha"][0].detach().cpu().numpy()
    semantic_image[alpha < args.alpha_threshold] = 0
    image_rgb = palette[np.clip(semantic_image, 0, palette.shape[0] - 1)].astype(np.uint8)

    del package, xyz, rgb_feat, sem_feat, classes, rotations, scales, opacity
    torch.cuda.empty_cache()
    return condition_bgr_frame(image_rgb, args)


def rasterize_point_splat_frame(
    points_ego: np.ndarray,
    semantic: np.ndarray,
    cam_to_ego: np.ndarray,
    intrinsic: np.ndarray,
    palette: np.ndarray,
    args: argparse.Namespace,
) -> np.ndarray:
    """Project voxel centers with a z-buffer when the Gaussian extension is unavailable."""

    ego_to_cam = np.linalg.inv(cam_to_ego).astype(np.float32)
    points_h = np.concatenate(
        [points_ego.astype(np.float32, copy=False), np.ones((points_ego.shape[0], 1), dtype=np.float32)],
        axis=1,
    )
    points_cam = (ego_to_cam @ points_h.T).T[:, :3]
    depth = points_cam[:, 2]
    valid = np.isfinite(depth) & (depth > 0.05)
    if not np.any(valid):
        return condition_bgr_frame(
            np.zeros((int(args.image_height), int(args.image_width), 3), dtype=np.uint8),
            args,
        )

    points_cam = points_cam[valid]
    depth = depth[valid]
    classes = np.clip(semantic[valid], 0, palette.shape[0] - 1).astype(np.int64, copy=False)
    projected = (intrinsic @ points_cam.T).T
    u = np.rint(projected[:, 0] / projected[:, 2]).astype(np.int32)
    v = np.rint(projected[:, 1] / projected[:, 2]).astype(np.int32)

    height = int(args.image_height)
    width = int(args.image_width)
    radius = max(0, int(args.point_splat_radius))
    depth_buffer = np.full(height * width, np.inf, dtype=np.float32)
    semantic_buffer = np.zeros(height * width, dtype=np.int64)

    for dv in range(-radius, radius + 1):
        vv = v + dv
        for du in range(-radius, radius + 1):
            uu = u + du
            in_image = (uu >= 0) & (uu < width) & (vv >= 0) & (vv < height)
            if not np.any(in_image):
                continue
            flat = vv[in_image].astype(np.int64) * width + uu[in_image].astype(np.int64)
            candidate_depth = depth[in_image]
            candidate_class = classes[in_image]
            order = np.lexsort((candidate_depth, flat))
            sorted_flat = flat[order]
            first = np.empty(sorted_flat.shape[0], dtype=bool)
            first[0] = True
            first[1:] = sorted_flat[1:] != sorted_flat[:-1]
            chosen = order[first]
            chosen_flat = flat[chosen]
            nearer = candidate_depth[chosen] < depth_buffer[chosen_flat]
            chosen = chosen[nearer]
            chosen_flat = flat[chosen]
            depth_buffer[chosen_flat] = candidate_depth[chosen]
            semantic_buffer[chosen_flat] = candidate_class[chosen]

    image_rgb = palette[semantic_buffer].reshape(height, width, 3).astype(np.uint8)
    image_rgb[np.isinf(depth_buffer).reshape(height, width)] = 0
    return condition_bgr_frame(image_rgb, args)


def points_for_token(
    item: dict[str, Any],
    token: str,
    args: argparse.Namespace,
    occ_base_path: Path,
) -> tuple[np.ndarray, np.ndarray]:
    occ_path = resolve_occ_path(str(occ_base_path), token)
    points_occ, semantic = raw_occ_points(
        occ_path=occ_path,
        occ_key=args.occ_key,
        mask_key=args.mask_key,
        origin=args.coarse_origin,
        resolution=args.coarse_res,
        static_classes=parse_int_list(args.static_classes),
        ignore_classes=parse_int_list(args.ignore_classes),
    )
    points_occ, semantic = maybe_limit_points(points_occ, semantic, int(args.max_points))
    points_world = occ_to_world(points_occ, item, args.occ_frame)
    ego_to_global = transform_from_info(item, "ego2global_rotation", "ego2global_translation")
    points_ego = transform_points(points_world, np.linalg.inv(ego_to_global)).astype(np.float32)
    return points_ego, semantic


def render_scene_semantic_videos(
    render: Any,
    info_by_token: dict[str, dict[str, Any]],
    cfg_scene: Sequence[str],
    output_scene_idx: int,
    save_folder: Path,
    occ_base_path: Path,
    args: argparse.Namespace,
    camera_names: Sequence[str],
) -> None:
    if args.skip_existing and semantic_outputs_exist(
        save_folder,
        output_scene_idx,
        args.semantic_prefix,
        camera_names,
    ):
        for camera in camera_names:
            validate_video_size(
                save_folder / f"{args.semantic_prefix}_{output_scene_idx:06d}_{camera}.mp4",
                args.image_width, args.image_height,
            )
        LOGGER.info("Skip existing Semantic OCC videos for scene %06d", output_scene_idx)
        return

    tokens = list(cfg_scene)[:: max(int(args.semantic_repeat), 1)]
    if not tokens:
        raise ValueError(f"No tokens selected for output scene {output_scene_idx}")

    writers = {
        cam_name: make_writer(
            save_folder / f"{args.semantic_prefix}_{output_scene_idx:06d}_{cam_name}.mp4",
            int(args.image_width),
            int(args.image_height),
            float(args.fps),
        )
        for cam_name in camera_names
    }
    palette = palette_for_args(args)
    gaussian_scale = (
        float(args.gaussian_scale)
        if args.gaussian_scale is not None
        else float(max(args.coarse_res)) * 0.5
    )

    try:
        for token in tokens:
            item = info_by_token[token]
            points_ego, semantic = points_for_token(item, token, args, occ_base_path)
            LOGGER.info(
                "Render Semantic OCC scene=%06d token=%s points=%d scale=%.3f",
                output_scene_idx,
                token,
                points_ego.shape[0],
                gaussian_scale,
            )
            for cam_name in camera_names:
                cam_info = item["cams"][cam_name]
                cam_to_ego = make_transform(cam_info["sensor2ego_rotation"], cam_info["sensor2ego_translation"])
                intrinsic = camera_intrinsic(cam_info, int(args.image_width), int(args.image_height))
                if args.semantic_render_backend == "gaussian":
                    frame = rasterize_semantic_frame(
                        render=render,
                        points_ego=points_ego,
                        semantic=semantic,
                        gaussian_scale=gaussian_scale,
                        cam_to_ego=cam_to_ego,
                        intrinsic=intrinsic,
                        palette=palette,
                        args=args,
                    )
                else:
                    frame = rasterize_point_splat_frame(
                        points_ego=points_ego,
                        semantic=semantic,
                        cam_to_ego=cam_to_ego,
                        intrinsic=intrinsic,
                        palette=palette,
                        args=args,
                    )
                for _ in range(max(int(args.semantic_repeat), 1)):
                    writers[cam_name].write(frame)
    finally:
        for writer in writers.values():
            writer.release()


def render_semantic_videos(
    info_by_token: dict[str, dict[str, Any]],
    scene_tokens: list[list[str]],
    save_folder: Path,
    occ_base_path: Path,
    args: argparse.Namespace,
    camera_names: Sequence[str],
) -> None:
    if args.dry_run:
        LOGGER.info("DRY RUN Semantic OCC Gaussian render scenes=%d -> %s", len(scene_tokens), save_folder)
        return
    render = None
    if args.semantic_render_backend == "gaussian":
        if not torch.cuda.is_available():
            raise RuntimeError("Single-frame OCC Gaussian rendering requires CUDA.")
        render = import_gaussian_renderer(str(args.rasterizer_path))
    for output_scene_idx, cfg_scene in enumerate(tqdm(scene_tokens, desc="Rendering Semantic OCC", dynamic_ncols=True)):
        render_scene_semantic_videos(
            render,
            info_by_token,
            cfg_scene,
            output_scene_idx,
            save_folder,
            occ_base_path,
            args,
            camera_names,
        )


def rewrite_meta_semantic_prefix(
    save_folder: Path,
    semantic_prefix: str,
    camera_names: Sequence[str],
) -> None:
    if semantic_prefix == DEFAULT_SEMANTIC_PREFIX:
        return
    meta_path = save_folder / "meta.json"
    with meta_path.open("r", encoding="utf-8") as handle:
        rows = json.load(handle)
    for scene_idx, row in enumerate(rows):
        for cam_name in row.get("camera_names", camera_names):
            row[f"control_file_path_{cam_name}"] = f"{semantic_prefix}_{scene_idx:06d}_{cam_name}.mp4"
    with meta_path.open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def main() -> None:
    configure_logging()
    args = parse_args()
    validate_semantic_render_contract(args)
    cv2.setNumThreads(1)

    dataset_path = args.dataset_path.resolve()
    occ_base_path = (args.occ_base_path or default_occ_base_path(dataset_path)).resolve()
    save_folder = resolve_output_dir(dataset_path, args.save_folder).resolve()
    save_folder.mkdir(parents=True, exist_ok=True)

    cfg = load_index_cfg(args, dataset_path)
    camera_names = tuple(str(name) for name in cfg.get("metadata", {}).get("camera_names", ()))
    if not camera_names:
        raise ValueError("Official API index returned no camera_names metadata.")
    scene_tokens = selected_scene_tokens(cfg, int(args.scene_start), args.num_scenes)
    scene_tokens = limit_scene_frames(scene_tokens, args.max_frames_per_scene)
    info_by_token = build_info_lookup(cfg.get("infos"))

    if not args.allow_approximate_semantic_render:
        for tokens in scene_tokens:
            for token in tokens:
                for cam_name in camera_names:
                    cam_info = info_by_token[token]["cams"][cam_name]
                    native_size = (cam_info["image_width"], cam_info["image_height"])
                    if native_size != (SOURCE_IMAGE_WIDTH, SOURCE_IMAGE_HEIGHT):
                        raise ValueError(f"Native camera size {native_size} is not 1920x1080 for {token}/{cam_name}")

    LOGGER.info("Scenes=%d save_folder=%s occ_base_path=%s", len(scene_tokens), save_folder, occ_base_path)
    selected_cfg = dict(cfg)
    selected_cfg["scene_tokens"] = scene_tokens
    rgb_path_list = build_rgb_path_list(
        cfg=selected_cfg,
        dataset_path=str(dataset_path),
        scene_start=0,
        num_scenes=None,
        camera_names=camera_names,
    )
    if args.dry_run:
        LOGGER.info(
            "DRY RUN resized RGB video export scenes=%d size=%dx%d -> %s",
            len(rgb_path_list),
            int(args.image_width),
            int(args.image_height),
            save_folder,
        )
    else:
        save_rgb_videos_resized(
            rgb_path_list=rgb_path_list,
            save_folder=save_folder,
            width=int(args.image_width),
            height=int(args.image_height),
            fps=float(args.fps),
            max_workers=int(args.max_workers),
            skip_existing=bool(args.skip_existing),
            camera_names=camera_names,
            allow_resize=bool(args.allow_approximate_semantic_render or args.condition_profile == "training_1280"),
        )
    render_semantic_videos(
        info_by_token,
        scene_tokens,
        save_folder,
        occ_base_path,
        args,
        camera_names,
    )
    if not args.dry_run:
        save_meta_json(
            save_folder=str(save_folder),
            scene_tokens=scene_tokens,
            dataset_path=str(dataset_path),
            occ_render_folder=args.occ_render_folder,
            eval_mode=args.eval_mode,
            semantic_repeat=int(args.semantic_repeat),
            prompt_mode=args.prompt_mode,
            prompt_prefix=args.prompt_prefix,
            prompt_suffix=args.prompt_suffix,
            prompt_max_semantic_frames=int(args.prompt_max_semantic_frames),
            prompt_min_class_pixels=int(args.prompt_min_class_pixels),
            info_by_token=info_by_token,
            camera_names=camera_names,
            image_width=int(args.image_width),
            image_height=int(args.image_height),
            condition_profile=args.condition_profile,
        )
        rewrite_meta_semantic_prefix(save_folder, args.semantic_prefix, camera_names)
    LOGGER.info("Done.")


if __name__ == "__main__":
    main()
