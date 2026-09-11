import argparse
import glob
import logging
import os
import pickle
import sys
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

PARENT_DIR = Path(__file__).resolve().parent.parent
if str(PARENT_DIR) not in sys.path:
    sys.path.append(str(PARENT_DIR))

try:
    from project_static_occ_to_rgb import (
        CAM_DICT,
        CAM_NAMES,
        make_transform,
        transform_from_info,
        transform_points,
    )
    from static_occ_palette import SEMANTIC_COLORS
    from static_occ_projection_utils import (
        apply_depth_gate,
        convert_nuscenes_path,
        make_overlay,
        project_world_points,
        update_projection_buffers,
    )
except ImportError:
    from .project_static_occ_to_rgb import (
        CAM_DICT,
        CAM_NAMES,
        make_transform,
        transform_from_info,
        transform_points,
    )
    from .static_occ_palette import SEMANTIC_COLORS
    from .static_occ_projection_utils import (
        apply_depth_gate,
        convert_nuscenes_path,
        make_overlay,
        project_world_points,
        update_projection_buffers,
    )


LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Project one raw OCC labels.npz volume to RGB for frame-convention debugging.")
    parser.add_argument("--info_file", type=str, required=True)
    parser.add_argument("--dataset_path", type=str, default="occ_render/data")
    parser.add_argument("--occ_base_path", type=str, required=True)
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--scene_index", type=int, default=0)
    parser.add_argument("--token_index", type=int, default=0)
    parser.add_argument("--frame_stride", type=int, default=6)
    parser.add_argument("--cams", nargs="+", default=["CAM_FRONT"])
    parser.add_argument("--occ_frame", choices=("ego", "lidar"), default="ego")
    parser.add_argument("--occ_key", type=str, default="semantics")
    parser.add_argument("--mask_key", type=str, default=None)
    parser.add_argument("--coarse_origin", nargs=3, type=float, default=(-40.0, -40.0, -1.0))
    parser.add_argument("--coarse_res", nargs=3, type=float, default=(0.4, 0.4, 0.4))
    parser.add_argument("--static_classes", type=str, default="")
    parser.add_argument("--ignore_classes", type=str, default="0,17,255")
    parser.add_argument("--alpha", type=float, default=0.45)
    parser.add_argument("--point_radius", type=int, default=1)
    parser.add_argument("--min_depth", type=float, default=1.0)
    parser.add_argument("--max_depth", type=float, default=80.0)
    parser.add_argument("--depth_gate", action="store_true")
    parser.add_argument("--depth_occ_render_folder", type=str, default="gt_occ_conditions")
    parser.add_argument("--eval_mode", type=str, default="train")
    parser.add_argument("--depth_margin", type=float, default=1.0)
    parser.add_argument("--depth_gate_mode", choices=("surface", "front"), default="surface")
    parser.add_argument("--depth_background", type=float, default=51.2)
    return parser.parse_args()


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def parse_int_list(value: str) -> Tuple[int, ...]:
    if value.strip() == "":
        return tuple()
    return tuple(int(item.strip()) for item in value.split(",") if item.strip())


def load_cfg(info_file: str) -> Dict:
    with open(info_file, "rb") as f:
        return pickle.load(f)


def select_item(cfg: Dict, scene_index: int, token_index: int, frame_stride: int) -> Dict:
    token = cfg["scene_tokens"][scene_index][::frame_stride][token_index]
    info_by_token = {item["token"]: item for item in cfg["infos"]}
    return info_by_token[token]


def resolve_occ_path(occ_base_path: str, token: str) -> str:
    candidates = [
        os.path.join(occ_base_path, token, "labels.npz"),
        *sorted(glob.glob(os.path.join(occ_base_path, "*", token, "labels.npz"))),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"Cannot locate labels.npz for token={token} under {occ_base_path}")


def load_camera_depth(
    dataset_path: str,
    occ_render_folder: str,
    eval_mode: str,
    token: str,
    cam_index: int,
    image_width: int,
    image_height: int,
) -> np.ndarray:
    path = os.path.join(dataset_path, occ_render_folder, eval_mode, token, "depth_data.npz")
    with np.load(path) as data:
        depth = np.asarray(data["arr_0"][cam_index], dtype=np.float32)
    if depth.shape != (image_height, image_width):
        depth = cv2.resize(depth, (image_width, image_height), interpolation=cv2.INTER_LINEAR)
    return depth


def raw_occ_points(
    occ_path: str,
    occ_key: str,
    mask_key: Optional[str],
    origin: Sequence[float],
    resolution: Sequence[float],
    static_classes: Tuple[int, ...],
    ignore_classes: Tuple[int, ...],
) -> Tuple[np.ndarray, np.ndarray]:
    with np.load(occ_path) as data:
        occ = np.asarray(data[occ_key])
        mask = np.asarray(data[mask_key]).astype(bool) if mask_key else np.ones_like(occ, dtype=bool)
    grid_xyz = np.argwhere(mask)
    semantics = occ[grid_xyz[:, 0], grid_xyz[:, 1], grid_xyz[:, 2]].astype(np.uint8)
    keep = np.ones(semantics.shape[0], dtype=bool)
    if static_classes:
        keep &= np.isin(semantics, np.asarray(static_classes, dtype=np.uint8))
    if ignore_classes:
        keep &= ~np.isin(semantics, np.asarray(ignore_classes, dtype=np.uint8))
    grid_xyz = grid_xyz[keep]
    semantics = semantics[keep]
    points = np.asarray(origin, dtype=np.float64)[None, :] + (grid_xyz.astype(np.float64) + 0.5) * np.asarray(
        resolution, dtype=np.float64
    )[None, :]
    return points, semantics


def occ_to_world(points_occ: np.ndarray, item: Dict, occ_frame: str) -> np.ndarray:
    ego_to_global = transform_from_info(item, "ego2global_rotation", "ego2global_translation")
    if occ_frame == "ego":
        occ_to_ego = np.eye(4, dtype=np.float64)
    else:
        occ_to_ego = transform_from_info(item, "lidar2ego_rotation", "lidar2ego_translation")
    return transform_points(points_occ, ego_to_global @ occ_to_ego)


def global_to_camera(item: Dict, cam_name: str) -> np.ndarray:
    ego_to_global = transform_from_info(item, "ego2global_rotation", "ego2global_translation")
    cam_info = item["cams"][cam_name]
    cam_to_ego = make_transform(cam_info["sensor2ego_rotation"], cam_info["sensor2ego_translation"])
    return np.linalg.inv(ego_to_global @ cam_to_ego)


def render_raw_overlay(
    points_world: np.ndarray,
    semantic: np.ndarray,
    item: Dict,
    cam_name: str,
    args: argparse.Namespace,
) -> str:
    rgb_path = convert_nuscenes_path(item["cams"][cam_name]["data_path"], args.dataset_path)
    image_bgr = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise FileNotFoundError(f"Failed to read RGB image: {rgb_path}")
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_height, image_width = rgb.shape[:2]
    intrinsic = np.asarray(item["cams"][cam_name]["camera_intrinsics"], dtype=np.float64).copy()
    intrinsic[0, :] *= image_width / 1600.0
    intrinsic[1, :] *= image_height / 900.0

    camera_depth = None
    if args.depth_gate:
        cam_index = CAM_DICT[cam_name]
        camera_depth = load_camera_depth(
            args.dataset_path,
            args.depth_occ_render_folder,
            args.eval_mode,
            item["token"],
            cam_index,
            image_width,
            image_height,
        )

    pixels, depth, valid = project_world_points(
        points_world=points_world,
        global_to_camera=global_to_camera(item, cam_name),
        intrinsic=intrinsic,
        image_width=image_width,
        image_height=image_height,
        min_depth=args.min_depth,
        max_depth=args.max_depth,
    )
    valid = apply_depth_gate(
        pixels,
        depth,
        valid,
        camera_depth,
        args.depth_margin,
        args.depth_gate_mode,
        args.depth_background,
    )

    color_buffer = np.zeros_like(rgb)
    depth_buffer = np.full((image_height, image_width), np.inf, dtype=np.float32)
    updated = 0
    if np.any(valid):
        updated = update_projection_buffers(color_buffer, depth_buffer, pixels[valid], depth[valid], semantic[valid])
    overlay = make_overlay(rgb, color_buffer, depth_buffer, args.alpha, args.point_radius)
    os.makedirs(args.save_dir, exist_ok=True)
    gate_tag = f"_depth_{args.depth_gate_mode}_m{args.depth_margin:g}" if args.depth_gate else ""
    output_path = os.path.join(args.save_dir, f"raw_occ_{args.occ_frame}_{cam_name}{gate_tag}.png")
    if not cv2.imwrite(output_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)):
        raise RuntimeError(f"Failed to write {output_path}")
    LOGGER.info(
        "%s frame=%s projected=%d updated=%d output=%s",
        cam_name,
        args.occ_frame,
        int(valid.sum()),
        updated,
        output_path,
    )
    return output_path


def main() -> None:
    configure_logging()
    args = parse_args()
    cfg = load_cfg(args.info_file)
    item = select_item(cfg, args.scene_index, args.token_index, args.frame_stride)
    occ_path = resolve_occ_path(args.occ_base_path, item["token"])
    points_occ, semantic = raw_occ_points(
        occ_path=occ_path,
        occ_key=args.occ_key,
        mask_key=args.mask_key,
        origin=args.coarse_origin,
        resolution=args.coarse_res,
        static_classes=parse_int_list(args.static_classes),
        ignore_classes=parse_int_list(args.ignore_classes),
    )
    points_world = occ_to_world(points_occ, item, args.occ_frame)
    cams = CAM_NAMES if args.cams == ["all"] else args.cams
    LOGGER.info("token=%s occ_path=%s raw_points=%d occ_frame=%s", item["token"], occ_path, points_world.shape[0], args.occ_frame)
    for cam_name in cams:
        render_raw_overlay(points_world, semantic, item, cam_name, args)


if __name__ == "__main__":
    main()
