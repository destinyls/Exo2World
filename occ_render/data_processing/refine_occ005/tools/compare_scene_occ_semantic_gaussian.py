#!/usr/bin/env python3
import argparse
import logging
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
import torch

PARENT_DIR = Path(__file__).resolve().parent.parent
if str(PARENT_DIR) not in sys.path:
    sys.path.append(str(PARENT_DIR))

try:
    from occ005_constants import OCC_CAMERA_INDEX
    from project_scene_occ_snapshot_to_rgb_gaussian import (
        CAM_NAMES,
        DEFAULT_CLASS_MIN_VALID_VOTES,
        SEMANTIC_COLORS,
        camera_intrinsic,
        import_gaussian_renderer,
        item_by_token,
        load_cfg,
        load_filtered_voxels,
        load_snapshot_metadata,
        make_transform,
        parse_class_thresholds,
        transform_from_info,
        transform_points,
    )
    from static_occ_surround_view import make_surround_image
except ImportError:
    from .occ005_constants import OCC_CAMERA_INDEX
    from .project_scene_occ_snapshot_to_rgb_gaussian import (
        CAM_NAMES,
        DEFAULT_CLASS_MIN_VALID_VOTES,
        SEMANTIC_COLORS,
        camera_intrinsic,
        import_gaussian_renderer,
        item_by_token,
        load_cfg,
        load_filtered_voxels,
        load_snapshot_metadata,
        make_transform,
        parse_class_thresholds,
        transform_from_info,
        transform_points,
    )
    from .static_occ_surround_view import make_surround_image


LOGGER = logging.getLogger(__name__)
CAM_DICT = dict(OCC_CAMERA_INDEX)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare single-frame semantic condition with multi-frame accumulated Gaussian semantic."
    )
    parser.add_argument("--snapshot_dir", type=str, default=None)
    parser.add_argument(
        "--snapshot_spec",
        nargs="+",
        default=None,
        help="One or more accumulated snapshots in label=path format, e.g. 0.05m=/path/to/snapshot.",
    )
    parser.add_argument("--info_file", type=str, required=True)
    parser.add_argument("--dataset_path", type=str, default="occ_render/data")
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--token", type=str, required=True)
    parser.add_argument("--cams", nargs="+", default=["CAM_FRONT"])
    parser.add_argument("--occ_render_folder", type=str, default="gt_occ_conditions")
    parser.add_argument("--eval_mode", type=str, default="train")
    parser.add_argument("--semantic_npz_name", type=str, default="semantic.npz")
    parser.add_argument("--semantic_key", type=str, default="arr_0")
    parser.add_argument("--class_min_valid_votes", type=str, default=DEFAULT_CLASS_MIN_VALID_VOTES)
    parser.add_argument("--default_min_valid_votes", type=int, default=0)
    parser.add_argument("--num_classes", type=int, default=20)
    parser.add_argument("--gaussian_opacity", type=float, default=0.95)
    parser.add_argument("--gaussian_scale", type=float, default=None)
    parser.add_argument("--alpha_threshold", type=float, default=0.10)
    parser.add_argument("--image_width", type=int, default=800)
    parser.add_argument("--image_height", type=int, default=450)
    parser.add_argument("--max_points", type=int, default=0)
    parser.add_argument("--surround_tile_width", type=int, default=800)
    parser.add_argument("--surround_label_height", type=int, default=28)
    parser.add_argument("--no_surround_labels", action="store_true")
    parser.add_argument("--rasterizer_path", type=str, default="occ_rasterizer")
    parser.add_argument("--driveable_class_id", type=int, default=11)
    parser.add_argument(
        "--driveable_color",
        type=str,
        default=None,
        help="Optional RGB override for driveable_surface, e.g. 255,255,255. Default keeps Semantic Condition colors.",
    )
    return parser.parse_args()


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def parse_rgb(value: str) -> Tuple[int, int, int]:
    parts = [part.strip() for part in value.split(",")]
    if len(parts) != 3:
        raise ValueError(f"RGB color must contain exactly three comma-separated values: {value}")
    rgb = tuple(int(part) for part in parts)
    if any(channel < 0 or channel > 255 for channel in rgb):
        raise ValueError(f"RGB values must be in [0, 255]: {value}")
    return rgb


def make_palette(args: argparse.Namespace) -> np.ndarray:
    palette = SEMANTIC_COLORS.copy()
    if args.driveable_color:
        palette[int(args.driveable_class_id)] = np.asarray(parse_rgb(args.driveable_color), dtype=np.uint8)
        LOGGER.info(
            "Driveable class %d color overridden to RGB=%s for visualization.",
            int(args.driveable_class_id),
            args.driveable_color,
        )
    return palette


def semantic_to_rgb(semantic: np.ndarray, palette: np.ndarray) -> np.ndarray:
    safe_semantic = np.clip(semantic.astype(np.int64), 0, palette.shape[0] - 1)
    return palette[safe_semantic].astype(np.uint8, copy=False)


def sanitize_label(label: str) -> str:
    clean = re.sub(r"[^0-9A-Za-z_.-]+", "_", label.strip())
    return clean.strip("._-") or "snapshot"


def parse_snapshot_specs(args: argparse.Namespace) -> List[Tuple[str, str]]:
    specs: List[Tuple[str, str]] = []
    if args.snapshot_spec:
        for spec in args.snapshot_spec:
            if "=" not in spec:
                raise ValueError(f"--snapshot_spec must use label=path format: {spec}")
            label, path = spec.split("=", 1)
            if not label.strip() or not path.strip():
                raise ValueError(f"--snapshot_spec has empty label or path: {spec}")
            specs.append((label.strip(), path.strip()))
    if args.snapshot_dir:
        specs.append(("Accumulated", args.snapshot_dir))
    if not specs:
        raise ValueError("Provide --snapshot_dir or at least one --snapshot_spec label=path.")
    return specs


def write_single_frame_semantic(
    args: argparse.Namespace,
    cams: Sequence[str],
    palette: np.ndarray,
) -> Dict[str, str]:
    semantic_path = os.path.join(
        args.dataset_path,
        args.occ_render_folder,
        args.eval_mode,
        args.token,
        args.semantic_npz_name,
    )
    with np.load(semantic_path) as data:
        semantic_mv = np.asarray(data[args.semantic_key])

    output_dir = os.path.join(args.save_dir, "single_frame_semantic_0p4m")
    os.makedirs(output_dir, exist_ok=True)
    outputs = {}
    for cam_name in cams:
        semantic = semantic_mv[CAM_DICT[cam_name]]
        color = semantic_to_rgb(semantic, palette)
        if color.shape[:2] != (args.image_height, args.image_width):
            color = cv2.resize(color, (args.image_width, args.image_height), interpolation=cv2.INTER_NEAREST)
        path = os.path.join(output_dir, f"single_frame_semantic_0p4m_{args.token}_{cam_name}.png")
        if not cv2.imwrite(path, cv2.cvtColor(color, cv2.COLOR_RGB2BGR)):
            raise RuntimeError(f"Failed to write single-frame semantic image: {path}")
        outputs[cam_name] = path

    surround = os.path.join(output_dir, "single_frame_semantic_0p4m_surround.png")
    make_surround_image(
        outputs,
        surround,
        args.surround_tile_width,
        not args.no_surround_labels,
        args.surround_label_height,
    )
    return {"surround": surround, **outputs}


@torch.inference_mode()
def render_accumulated_camera(
    args: argparse.Namespace,
    render,
    item: Dict,
    points_ego: np.ndarray,
    winner_class: np.ndarray,
    gaussian_scale: float,
    cam_name: str,
    output_dir: str,
    output_prefix: str,
    palette: np.ndarray,
) -> str:
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    cam_info = item["cams"][cam_name]
    cam_to_ego = make_transform(cam_info["sensor2ego_rotation"], cam_info["sensor2ego_translation"])
    intrinsic = camera_intrinsic(cam_info, args.image_width, args.image_height)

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
    semantic[alpha < args.alpha_threshold] = 0
    color = semantic_to_rgb(semantic, palette)

    path = os.path.join(output_dir, f"{output_prefix}_{args.token}_{cam_name}.png")
    if not cv2.imwrite(path, cv2.cvtColor(color, cv2.COLOR_RGB2BGR)):
        raise RuntimeError(f"Failed to write accumulated semantic image: {path}")
    LOGGER.info("%s accumulated rendered_pixels=%d output=%s", cam_name, int((alpha >= args.alpha_threshold).sum()), path)
    del package, xyz, rgb_feat, sem_feat, classes, rotations, scales, opacity
    torch.cuda.empty_cache()
    return path


def write_accumulated_semantic(
    args: argparse.Namespace,
    cams: Sequence[str],
    render,
    item: Dict,
    label: str,
    snapshot_dir: str,
    palette: np.ndarray,
) -> Dict[str, str]:
    metadata = load_snapshot_metadata(snapshot_dir)
    thresholds = parse_class_thresholds(args.class_min_valid_votes, args.num_classes, args.default_min_valid_votes)

    fine_res = float(metadata["fusion"]["fine_res"])
    gaussian_scale = float(args.gaussian_scale) if args.gaussian_scale is not None else fine_res * 0.5
    points_world, winner_class, winner_votes = load_filtered_voxels(
        snapshot_dir,
        metadata["world_grid"]["origin"],
        fine_res,
        thresholds,
        args.num_classes,
        args.max_points,
    )
    ego_to_global = transform_from_info(item, "ego2global_rotation", "ego2global_translation")
    points_ego = transform_points(points_world, np.linalg.inv(ego_to_global)).astype(np.float32)
    LOGGER.info(
        "Loaded %d accumulated voxels. fine_res=%.3f gaussian_scale=%.3f vote_range=[%d,%d]",
        points_ego.shape[0],
        fine_res,
        gaussian_scale,
        int(winner_votes.min()),
        int(winner_votes.max()),
    )

    safe_label = sanitize_label(label)
    res_label = f"{fine_res:g}m".replace(".", "p")
    output_prefix = f"accumulated_semantic_{safe_label}_{res_label}"
    output_dir = os.path.join(args.save_dir, f"{output_prefix}_gaussian")
    os.makedirs(output_dir, exist_ok=True)
    outputs = {
        cam_name: render_accumulated_camera(
            args,
            render,
            item,
            points_ego,
            winner_class,
            gaussian_scale,
            cam_name,
            output_dir,
            output_prefix,
            palette,
        )
        for cam_name in cams
    }

    surround = os.path.join(output_dir, f"{output_prefix}_gaussian_surround.png")
    make_surround_image(
        outputs,
        surround,
        args.surround_tile_width,
        not args.no_surround_labels,
        args.surround_label_height,
    )
    return {"surround": surround, "label": label, "fine_res": f"{fine_res:g}m", **outputs}


def add_title(image: np.ndarray, title: str, height: int = 36) -> np.ndarray:
    title_bar = np.zeros((height, image.shape[1], 3), dtype=np.uint8)
    cv2.putText(title_bar, title, (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (235, 235, 235), 1, cv2.LINE_AA)
    return np.concatenate([title_bar, image], axis=0)


def write_comparison(single_surround: str, accumulated_outputs: Sequence[Dict[str, str]], output_path: str) -> str:
    single = cv2.cvtColor(cv2.imread(single_surround, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    accumulated_images = [
        (
            output,
            cv2.cvtColor(cv2.imread(output["surround"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB),
        )
        for output in accumulated_outputs
    ]
    width = max([single.shape[1], *(image.shape[1] for _, image in accumulated_images)])
    if single.shape[1] != width:
        single = cv2.resize(single, (width, int(round(single.shape[0] * width / single.shape[1]))))

    rows = [add_title(single, "Single-frame Semantic Condition (0.4m voxel)")]
    for output, image in accumulated_images:
        if image.shape[1] != width:
            image = cv2.resize(image, (width, int(round(image.shape[0] * width / image.shape[1]))))
        title = f"Multi-frame Accumulated Semantic ({output['label']}, voxel={output['fine_res']}, Gaussian)"
        rows.append(add_title(image, title))
    comparison = np.concatenate(rows, axis=0)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    if not cv2.imwrite(output_path, cv2.cvtColor(comparison, cv2.COLOR_RGB2BGR)):
        raise RuntimeError(f"Failed to write comparison image: {output_path}")
    LOGGER.info("Wrote comparison image: %s", output_path)
    return output_path


def main() -> None:
    configure_logging()
    if not torch.cuda.is_available():
        raise RuntimeError("Gaussian accumulated semantic rendering requires CUDA.")
    args = parse_args()
    cams = CAM_NAMES if args.cams == ["all"] else args.cams
    palette = make_palette(args)
    render = import_gaussian_renderer(args.rasterizer_path)
    item = item_by_token(load_cfg(args.info_file), args.token)
    snapshot_specs = parse_snapshot_specs(args)
    single_outputs = write_single_frame_semantic(args, cams, palette)
    accumulated_outputs = [
        write_accumulated_semantic(args, cams, render, item, label, snapshot_dir, palette)
        for label, snapshot_dir in snapshot_specs
    ]
    comparison_name = (
        "semantic_compare_single0p4_vs_accum0p1_gaussian_surround.png"
        if args.snapshot_dir and not args.snapshot_spec
        else "semantic_compare_single0p4_vs_accumulated_gaussian_surround.png"
    )
    write_comparison(
        single_outputs["surround"],
        accumulated_outputs,
        os.path.join(args.save_dir, comparison_name),
    )


if __name__ == "__main__":
    main()
