#!/usr/bin/env python3
import argparse
import glob
import json
import logging
import os
import pickle
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import cv2
import numpy as np
import torch

try:
    from exo2world_geometry import scale_intrinsic
    from occ005_constants import SEMANTIC_COLORS, SURROUND_CAMERA_ORDER
    from static_occ_surround_view import make_surround_image
except ImportError:
    from .exo2world_geometry import scale_intrinsic
    from .occ005_constants import SEMANTIC_COLORS, SURROUND_CAMERA_ORDER
    from .static_occ_surround_view import make_surround_image


LOGGER = logging.getLogger(__name__)
CAM_NAMES = list(SURROUND_CAMERA_ORDER)
DEFAULT_CLASS_MIN_VALID_VOTES = (
    "0:1000000000,1:3,2:2,3:2,4:2,5:2,6:2,7:2,8:2,9:2,10:2,"
    "11:8,12:6,13:6,14:4,15:5,16:2,17:1000000000,18:3,19:3"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render a scene OCC snapshot as RGB overlays using 3D Gaussian rasterization."
    )
    parser.add_argument("--snapshot_dir", type=str, required=True)
    parser.add_argument("--info_file", type=str, required=True)
    parser.add_argument("--dataset_path", type=str, default="occ_render/data")
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--token", type=str, required=True)
    parser.add_argument("--cams", nargs="+", default=["CAM_FRONT"])
    parser.add_argument("--class_min_valid_votes", type=str, default=DEFAULT_CLASS_MIN_VALID_VOTES)
    parser.add_argument("--default_min_valid_votes", type=int, default=0)
    parser.add_argument("--num_classes", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=0.45)
    parser.add_argument("--gaussian_opacity", type=float, default=0.95)
    parser.add_argument("--gaussian_scale", type=float, default=None)
    parser.add_argument("--alpha_threshold", type=float, default=0.10)
    parser.add_argument("--image_width", type=int, default=1600)
    parser.add_argument("--image_height", type=int, default=900)
    parser.add_argument("--max_points", type=int, default=0)
    parser.add_argument("--make_surround", action="store_true")
    parser.add_argument("--surround_output", type=str, default=None)
    parser.add_argument("--surround_tile_width", type=int, default=800)
    parser.add_argument("--surround_label_height", type=int, default=28)
    parser.add_argument("--no_surround_labels", action="store_true")
    parser.add_argument("--rasterizer_path", type=str, default="occ_rasterizer")
    return parser.parse_args()


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def parse_class_thresholds(spec: str, num_classes: int, default: int) -> np.ndarray:
    thresholds = np.full((num_classes,), int(default), dtype=np.int32)
    if not spec:
        return thresholds
    for item in spec.split(","):
        if not item.strip():
            continue
        class_text, value_text = item.split(":", 1)
        class_id = int(class_text)
        if 0 <= class_id < num_classes:
            thresholds[class_id] = int(value_text)
    return thresholds


def load_json(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_cfg(info_file: str) -> Dict:
    with open(info_file, "rb") as f:
        return pickle.load(f)


def iter_info_items(cfg: Dict) -> Iterable[Dict]:
    infos = cfg.get("infos", [])
    if isinstance(infos, dict):
        for scene_items in infos.values():
            yield from scene_items
    else:
        yield from infos


def item_by_token(cfg: Dict, token: str) -> Dict:
    for item in iter_info_items(cfg):
        if item.get("token") == token:
            return item
    raise KeyError(f"Token not found in info file: {token}")


def quaternion_to_rotation_matrix(quaternion: Sequence[float]) -> np.ndarray:
    q = np.asarray(quaternion, dtype=np.float64)
    w, x, y, z = q / max(np.linalg.norm(q), 1e-8)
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


def transform_from_info(item: Dict, rotation_key: str, translation_key: str) -> np.ndarray:
    matrix_key = rotation_key.replace("_rotation", "")
    if matrix_key in item:
        matrix = np.asarray(item[matrix_key], dtype=np.float64)
        if matrix.shape == (4, 4):
            return matrix
    return make_transform(item[rotation_key], item[translation_key])


def convert_nuscenes_path(raw_path: str, dataset_path: str) -> str:
    candidates = [
        raw_path.replace("./data/nuscenes/samples/", dataset_path + "/samples/"),
        raw_path.replace("../data/nuscenes/samples/", dataset_path + "/samples/"),
        raw_path.replace("../data/nuscenes/samples/", dataset_path + "/imgs/"),
        raw_path.replace("./data/nuscenes/sweeps/", dataset_path + "/sweeps/"),
        raw_path.replace("../data/nuscenes/sweeps/", dataset_path + "/sweeps/"),
        raw_path.replace("./data/nuscenes/", dataset_path + "/"),
        raw_path.replace("../data/nuscenes/", dataset_path + "/"),
        raw_path,
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return candidates[0]


def load_snapshot_metadata(snapshot_dir: str) -> Dict:
    local = os.path.join(snapshot_dir, "metadata.json")
    if os.path.exists(local):
        metadata = load_json(local)
        if "world_grid" in metadata:
            return metadata
    root = os.path.abspath(os.path.join(snapshot_dir, "..", ".."))
    root_metadata = os.path.join(root, "metadata.json")
    if os.path.exists(root_metadata):
        return load_json(root_metadata)
    raise FileNotFoundError(f"Could not locate metadata for snapshot: {snapshot_dir}")


def iter_filtered_tiles(
    snapshot_dir: str,
    thresholds: np.ndarray,
    num_classes: int,
) -> Iterable[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    for path in sorted(glob.glob(os.path.join(snapshot_dir, "tiles", "*.npz"))):
        with np.load(path) as data:
            grid_xyz = data["grid_xyz"].astype(np.float32)
            class_votes = data["class_votes"].astype(np.int32)
        class_votes = class_votes[:num_classes]
        winner_class = np.argmax(class_votes, axis=0).astype(np.int64)
        winner_votes = np.max(class_votes, axis=0).astype(np.int32)
        keep = winner_votes >= thresholds[np.clip(winner_class, 0, len(thresholds) - 1)]
        if np.any(keep):
            yield grid_xyz[keep], winner_class[keep], winner_votes[keep]


def load_filtered_voxels(
    snapshot_dir: str,
    origin: Sequence[float],
    fine_res: float,
    thresholds: np.ndarray,
    num_classes: int,
    max_points: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    points: List[np.ndarray] = []
    classes: List[np.ndarray] = []
    votes: List[np.ndarray] = []
    total = 0
    origin_np = np.asarray(origin, dtype=np.float32)
    for grid_xyz, winner_class, winner_votes in iter_filtered_tiles(snapshot_dir, thresholds, num_classes):
        points_world = origin_np[None, :] + (grid_xyz + 0.5) * float(fine_res)
        points.append(points_world.astype(np.float32, copy=False))
        classes.append(winner_class.astype(np.int64, copy=False))
        votes.append(winner_votes.astype(np.int32, copy=False))
        total += points_world.shape[0]
        if max_points > 0 and total >= max_points:
            break
    if not points:
        raise RuntimeError("No voxels remained after class_min_valid_votes filtering.")
    points_world = np.concatenate(points, axis=0)
    winner_class = np.concatenate(classes, axis=0)
    winner_votes = np.concatenate(votes, axis=0)
    if max_points > 0 and points_world.shape[0] > max_points:
        points_world = points_world[:max_points]
        winner_class = winner_class[:max_points]
        winner_votes = winner_votes[:max_points]
    return points_world, winner_class, winner_votes


def transform_points(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    points_h = np.concatenate([points, np.ones((points.shape[0], 1), dtype=np.float32)], axis=1)
    return (transform.astype(np.float32) @ points_h.T).T[:, :3]


def camera_intrinsic(cam_info: Dict, width: int, height: int) -> np.ndarray:
    intrinsic = np.asarray(
        cam_info.get("camera_intrinsics", cam_info.get("cam_intrinsic")),
        dtype=np.float32,
    ).copy()
    return scale_intrinsic(
        intrinsic, target_width=width, target_height=height, dtype=np.float32,
        source_width=int(cam_info.get("image_width", 1920)),
        source_height=int(cam_info.get("image_height", 1080)),
    )


def make_overlay(rgb: np.ndarray, semantic: np.ndarray, alpha_mask: np.ndarray, alpha: float) -> np.ndarray:
    color = SEMANTIC_COLORS[np.clip(semantic, 0, SEMANTIC_COLORS.shape[0] - 1)]
    mask = alpha_mask & (semantic > 0)
    overlay = rgb.astype(np.float32).copy()
    overlay[mask] = overlay[mask] * (1.0 - alpha) + color[mask].astype(np.float32) * alpha
    return np.clip(overlay, 0, 255).astype(np.uint8)


def import_gaussian_renderer(rasterizer_path: str):
    repo_root = Path(__file__).resolve().parents[2]
    candidates = [Path(rasterizer_path), repo_root / rasterizer_path]
    for candidate in candidates:
        if candidate.exists():
            sys.path.insert(0, str(candidate.resolve()))
            break
    from gaussian_renderer import render

    return render


@torch.inference_mode()
def render_camera(
    args: argparse.Namespace,
    render,
    item: Dict,
    points_ego: np.ndarray,
    winner_class: np.ndarray,
    gaussian_scale: float,
    cam_name: str,
) -> str:
    rgb_path = convert_nuscenes_path(item["cams"][cam_name]["data_path"], args.dataset_path)
    image_bgr = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise FileNotFoundError(f"Failed to read RGB image: {rgb_path}")
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    if rgb.shape[:2] != (args.image_height, args.image_width):
        rgb = cv2.resize(rgb, (args.image_width, args.image_height), interpolation=cv2.INTER_AREA)

    device = torch.device("cuda")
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
    overlay = make_overlay(rgb, semantic, alpha >= args.alpha_threshold, args.alpha)

    os.makedirs(args.save_dir, exist_ok=True)
    output_path = os.path.join(args.save_dir, f"gaussian_scene_occ_{args.token}_{cam_name}.png")
    if not cv2.imwrite(output_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)):
        raise RuntimeError(f"Failed to write output: {output_path}")
    LOGGER.info("%s rendered_pixels=%d output=%s", cam_name, int((alpha >= args.alpha_threshold).sum()), output_path)
    return output_path


def main() -> None:
    configure_logging()
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Gaussian OCC rendering requires CUDA.")

    render = import_gaussian_renderer(args.rasterizer_path)
    metadata = load_snapshot_metadata(args.snapshot_dir)
    item = item_by_token(load_cfg(args.info_file), args.token)
    thresholds = parse_class_thresholds(
        args.class_min_valid_votes,
        num_classes=args.num_classes,
        default=args.default_min_valid_votes,
    )
    fine_res = float(metadata["fusion"]["fine_res"])
    gaussian_scale = float(args.gaussian_scale) if args.gaussian_scale is not None else fine_res * 0.5
    points_world, winner_class, winner_votes = load_filtered_voxels(
        args.snapshot_dir,
        metadata["world_grid"]["origin"],
        fine_res,
        thresholds,
        args.num_classes,
        args.max_points,
    )
    ego_to_global = transform_from_info(item, "ego2global_rotation", "ego2global_translation")
    points_ego = transform_points(points_world, np.linalg.inv(ego_to_global)).astype(np.float32)
    LOGGER.info(
        "Loaded %d voxels after class_min_valid_votes. fine_res=%.3f gaussian_scale=%.3f vote_range=[%d,%d]",
        points_ego.shape[0],
        fine_res,
        gaussian_scale,
        int(winner_votes.min()),
        int(winner_votes.max()),
    )

    cams = CAM_NAMES if args.cams == ["all"] else args.cams
    outputs: Dict[str, str] = {}
    for cam_name in cams:
        outputs[cam_name] = render_camera(args, render, item, points_ego, winner_class, gaussian_scale, cam_name)
    if args.make_surround:
        surround = args.surround_output or os.path.join(args.save_dir, f"gaussian_scene_occ_{args.token}_surround.png")
        make_surround_image(
            outputs,
            surround,
            args.surround_tile_width,
            not args.no_surround_labels,
            args.surround_label_height,
        )


if __name__ == "__main__":
    main()
