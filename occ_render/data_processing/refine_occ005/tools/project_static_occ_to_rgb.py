import argparse
import glob
import json
import logging
import os
import pickle
import sys
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence, Tuple

import cv2
import numpy as np

PARENT_DIR = Path(__file__).resolve().parent.parent
if str(PARENT_DIR) not in sys.path:
    sys.path.append(str(PARENT_DIR))

try:
    from occ005_constants import OCC_CAMERA_INDEX, SURROUND_CAMERA_ORDER
    from static_occ_palette import append_legend, get_color_table, legend_entries
    from static_occ_projection_utils import (
        apply_depth_gate,
        convert_nuscenes_path,
        make_overlay,
        project_world_points,
        subdivide_voxel_centers,
        update_projection_buffers,
    )
    from static_occ_surround_view import make_surround_image
except ImportError:
    from .occ005_constants import OCC_CAMERA_INDEX, SURROUND_CAMERA_ORDER
    from .static_occ_palette import append_legend, get_color_table, legend_entries
    from .static_occ_projection_utils import (
        apply_depth_gate,
        convert_nuscenes_path,
        make_overlay,
        project_world_points,
        subdivide_voxel_centers,
        update_projection_buffers,
    )
    from .static_occ_surround_view import make_surround_image


LOGGER = logging.getLogger(__name__)
CAM_NAMES = list(SURROUND_CAMERA_ORDER)
CAM_DICT = dict(OCC_CAMERA_INDEX)


def quaternion_to_rotation_matrix(quaternion: Sequence[float]) -> np.ndarray:
    q = np.asarray(quaternion, dtype=np.float64)
    if q.shape[0] != 4:
        raise ValueError(f"Expected quaternion with 4 values, got shape {q.shape}")
    norm = np.linalg.norm(q)
    if norm < 1e-8:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = q / norm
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


def transform_points(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    points_h = np.concatenate([points.astype(np.float64), np.ones((points.shape[0], 1), dtype=np.float64)], axis=1)
    return (transform @ points_h.T).T[:, :3]


def transform_from_info(item: Dict, rotation_key: str, translation_key: str) -> np.ndarray:
    matrix_key = rotation_key.replace("_rotation", "")
    if matrix_key in item:
        matrix = np.asarray(item[matrix_key], dtype=np.float64)
        if matrix.shape == (4, 4):
            return matrix
    if rotation_key not in item or translation_key not in item:
        raise KeyError(f"Missing pose keys: {rotation_key}, {translation_key}")
    return make_transform(item[rotation_key], item[translation_key])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Project refined static OCC voxels onto RGB camera images.")
    parser.add_argument("--refined_occ_dir", type=str, required=True)
    parser.add_argument("--info_file", type=str, required=True)
    parser.add_argument("--dataset_path", type=str, default="occ_render/data")
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--scene_index", type=int, default=0)
    parser.add_argument("--token_index", type=int, default=0)
    parser.add_argument("--frame_stride", type=int, default=6)
    parser.add_argument("--cams", nargs="+", default=["CAM_FRONT"])
    parser.add_argument("--alpha", type=float, default=0.45)
    parser.add_argument("--point_radius", type=int, default=0)
    parser.add_argument("--min_depth", type=float, default=1.0)
    parser.add_argument("--max_depth", type=float, default=80.0)
    parser.add_argument("--chunk_size", type=int, default=500_000)
    parser.add_argument("--score_threshold", type=float, default=0.0)
    parser.add_argument("--min_valid_votes", type=int, default=0)
    parser.add_argument("--max_points", type=int, default=None)
    parser.add_argument("--visual_subdivision", type=int, default=1)
    parser.add_argument("--color_palette", choices=("dataset", "static_contrast"), default="static_contrast")
    parser.add_argument("--add_legend", action="store_true")
    parser.add_argument("--depth_gate", action="store_true")
    parser.add_argument("--depth_occ_render_folder", type=str, default="gt_occ_conditions")
    parser.add_argument("--eval_mode", type=str, default="train")
    parser.add_argument("--depth_npz_name", type=str, default="depth_data.npz")
    parser.add_argument("--depth_key", type=str, default="arr_0")
    parser.add_argument("--depth_margin", type=float, default=1.0)
    parser.add_argument("--depth_gate_mode", choices=("surface", "front"), default="surface")
    parser.add_argument("--depth_background", type=float, default=51.2)
    parser.add_argument("--make_surround", action="store_true")
    parser.add_argument("--surround_output", type=str, default=None)
    parser.add_argument("--surround_tile_width", type=int, default=800)
    parser.add_argument("--surround_label_height", type=int, default=28)
    parser.add_argument("--no_surround_labels", action="store_true")
    return parser.parse_args()


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def load_cfg(info_file: str) -> Dict:
    if not os.path.exists(info_file):
        raise FileNotFoundError(f"Info file does not exist: {info_file}")
    with open(info_file, "rb") as f:
        return pickle.load(f)


def select_item(cfg: Dict, scene_index: int, token_index: int, frame_stride: int) -> Dict:
    scene_tokens = cfg["scene_tokens"][scene_index][::frame_stride]
    if token_index < 0 or token_index >= len(scene_tokens):
        raise IndexError(f"token_index={token_index} out of range 0..{len(scene_tokens) - 1}")
    token = scene_tokens[token_index]
    info_by_token = {item["token"]: item for item in cfg["infos"]}
    if token not in info_by_token:
        raise KeyError(f"Token not found in infos: {token}")
    return info_by_token[token]


def load_metadata(refined_occ_dir: str) -> Dict:
    path = os.path.join(refined_occ_dir, "metadata.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing metadata.json: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_camera_depth_map(
    dataset_path: str,
    occ_render_folder: str,
    eval_mode: str,
    token: str,
    cam_name: str,
    key: str,
    npz_name: str,
    image_width: int,
    image_height: int,
) -> np.ndarray:
    depth_path = os.path.join(dataset_path, occ_render_folder, eval_mode, token, npz_name)
    if not os.path.exists(depth_path):
        raise FileNotFoundError(f"Depth map does not exist: {depth_path}")
    with np.load(depth_path) as data:
        if key not in data:
            raise KeyError(f"{depth_path} missing key '{key}'. Available: {list(data.keys())}")
        depth_all = np.asarray(data[key], dtype=np.float32)
    if depth_all.ndim != 3:
        raise ValueError(f"Expected depth array [num_cams,H,W], got {depth_all.shape} from {depth_path}")
    cam_idx = CAM_DICT[cam_name]
    if cam_idx >= depth_all.shape[0]:
        raise IndexError(f"Camera index {cam_idx} for {cam_name} out of depth array shape {depth_all.shape}")
    depth_map = depth_all[cam_idx]
    if depth_map.shape != (image_height, image_width):
        depth_map = cv2.resize(depth_map, (image_width, image_height), interpolation=cv2.INTER_LINEAR)
    return depth_map.astype(np.float32)


def iter_tile_chunks(
    tile_paths: Sequence[str],
    global_origin: Sequence[float],
    fine_res: float,
    chunk_size: int,
    score_threshold: float,
    min_valid_votes: int,
    max_points: Optional[int],
) -> Iterable[Tuple[np.ndarray, np.ndarray]]:
    origin = np.asarray(global_origin, dtype=np.float64)
    yielded = 0
    for path in tile_paths:
        with np.load(path) as data:
            grid_xyz = data["grid_xyz"].astype(np.float64)
            semantic = data["semantic"].astype(np.uint8)
            keep = np.ones((grid_xyz.shape[0],), dtype=bool)
            if "occ_score" in data and score_threshold > 0.0:
                keep &= data["occ_score"].astype(np.float32) >= score_threshold
            if "valid_votes" in data and min_valid_votes > 0:
                keep &= data["valid_votes"].astype(np.int32) >= min_valid_votes
            grid_xyz = grid_xyz[keep]
            semantic = semantic[keep]
        for start in range(0, grid_xyz.shape[0], chunk_size):
            end = min(start + chunk_size, grid_xyz.shape[0])
            if max_points is not None:
                remaining = max_points - yielded
                if remaining <= 0:
                    return
                end = min(end, start + remaining)
            points_world = origin[None, :] + (grid_xyz[start:end] + 0.5) * float(fine_res)
            yielded += int(points_world.shape[0])
            yield points_world, semantic[start:end]


def build_global_to_camera(item: Dict, cam_name: str) -> np.ndarray:
    ego_to_global = transform_from_info(item, "ego2global_rotation", "ego2global_translation")
    cam_info = item["cams"][cam_name]
    cam_to_ego = make_transform(cam_info["sensor2ego_rotation"], cam_info["sensor2ego_translation"])
    cam_to_global = ego_to_global @ cam_to_ego
    return np.linalg.inv(cam_to_global)


def render_camera_overlay(
    refined_occ_dir: str,
    metadata: Dict,
    item: Dict,
    cam_name: str,
    dataset_path: str,
    save_dir: str,
    alpha: float,
    point_radius: int,
    min_depth: float,
    max_depth: float,
    chunk_size: int,
    score_threshold: float,
    min_valid_votes: int,
    max_points: Optional[int],
    visual_subdivision: int,
    color_table: np.ndarray,
    add_legend: bool,
    legend_class_ids: Sequence[int],
    palette_name: str,
    depth_gate: bool,
    depth_occ_render_folder: str,
    eval_mode: str,
    depth_npz_name: str,
    depth_key: str,
    depth_margin: float,
    depth_gate_mode: str,
    depth_background: float,
) -> str:
    rgb_path = convert_nuscenes_path(item["cams"][cam_name]["data_path"], dataset_path)
    image_bgr = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise FileNotFoundError(f"Failed to read RGB image: {rgb_path}")
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_height, image_width = rgb.shape[:2]

    intrinsic = np.asarray(item["cams"][cam_name]["camera_intrinsics"], dtype=np.float64).copy()
    intrinsic[0, :] *= image_width / 1600.0
    intrinsic[1, :] *= image_height / 900.0
    global_to_camera = build_global_to_camera(item, cam_name)
    camera_depth = None
    if depth_gate:
        camera_depth = load_camera_depth_map(
            dataset_path=dataset_path,
            occ_render_folder=depth_occ_render_folder,
            eval_mode=eval_mode,
            token=item["token"],
            cam_name=cam_name,
            key=depth_key,
            npz_name=depth_npz_name,
            image_width=image_width,
            image_height=image_height,
        )

    color_buffer = np.zeros_like(rgb)
    depth_buffer = np.full((image_height, image_width), np.inf, dtype=np.float32)
    tile_paths = sorted(glob.glob(os.path.join(refined_occ_dir, "tiles", "*.npz")))
    if len(tile_paths) == 0:
        raise FileNotFoundError(f"No tile npz files found in {refined_occ_dir}/tiles")

    global_origin = metadata["world_grid"]["origin"]
    fine_res = float(metadata["fusion"]["fine_res"])
    visual_res = fine_res / max(int(visual_subdivision), 1)
    projected = 0
    updated = 0
    for points_world, semantic in iter_tile_chunks(
        tile_paths=tile_paths,
        global_origin=global_origin,
        fine_res=fine_res,
        chunk_size=chunk_size,
        score_threshold=score_threshold,
        min_valid_votes=min_valid_votes,
        max_points=max_points,
    ):
        if visual_subdivision > 1 and depth_gate:
            pixels, depth, valid = project_world_points(
                points_world=points_world,
                global_to_camera=global_to_camera,
                intrinsic=intrinsic,
                image_width=image_width,
                image_height=image_height,
                min_depth=min_depth,
                max_depth=max_depth,
            )
            valid = apply_depth_gate(
                pixels=pixels,
                depth=depth,
                valid=valid,
                camera_depth=camera_depth,
                margin=depth_margin + fine_res,
                mode=depth_gate_mode,
                background=depth_background,
            )
            if not np.any(valid):
                continue
            points_world = points_world[valid]
            semantic = semantic[valid]
        points_world, semantic = subdivide_voxel_centers(points_world, semantic, fine_res, visual_subdivision)
        pixels, depth, valid = project_world_points(
            points_world=points_world,
            global_to_camera=global_to_camera,
            intrinsic=intrinsic,
            image_width=image_width,
            image_height=image_height,
            min_depth=min_depth,
            max_depth=max_depth,
        )
        valid = apply_depth_gate(
            pixels=pixels,
            depth=depth,
            valid=valid,
            camera_depth=camera_depth,
            margin=depth_margin,
            mode=depth_gate_mode,
            background=depth_background,
        )
        if not np.any(valid):
            continue
        projected += int(valid.sum())
        updated += update_projection_buffers(
            color_buffer,
            depth_buffer,
            pixels[valid],
            depth[valid],
            semantic[valid],
            color_table=color_table,
        )

    overlay = make_overlay(rgb, color_buffer, depth_buffer, alpha, point_radius)
    if add_legend:
        overlay = append_legend(overlay, legend_entries(palette_name, legend_class_ids))
    os.makedirs(save_dir, exist_ok=True)
    fine_tag = f"{visual_res:g}m"
    gate_tag = f"_depth_{depth_gate_mode}_m{depth_margin:g}" if depth_gate else ""
    vote_tag = f"_minv{min_valid_votes}" if min_valid_votes > 0 else ""
    output_path = os.path.join(save_dir, f"projected_occ_{fine_tag}_{cam_name}{gate_tag}.png")
    if vote_tag:
        output_path = os.path.join(save_dir, f"projected_occ_{fine_tag}_{cam_name}{vote_tag}{gate_tag}.png")
    if not cv2.imwrite(output_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)):
        raise RuntimeError(f"Failed to write overlay: {output_path}")
    LOGGER.info(
        "%s fine_res=%s projected_points=%d updated_pixels=%d depth_gate=%s output=%s",
        cam_name,
        fine_tag,
        projected,
        updated,
        depth_gate,
        output_path,
    )
    return output_path


def main() -> None:
    configure_logging()
    args = parse_args()
    cfg = load_cfg(args.info_file)
    item = select_item(cfg, args.scene_index, args.token_index, args.frame_stride)
    metadata = load_metadata(args.refined_occ_dir)
    cams = CAM_NAMES if args.cams == ["all"] else args.cams
    color_table = get_color_table(args.color_palette)
    legend_class_ids = metadata.get("fusion", {}).get("static_classes", [1, 8, 11, 12, 13, 14, 15, 16])
    LOGGER.info("Selected token=%s scene_index=%d token_index=%d", item["token"], args.scene_index, args.token_index)
    output_paths: Dict[str, str] = {}
    for cam_name in cams:
        if cam_name not in item["cams"]:
            raise KeyError(f"Camera {cam_name} not found. Available: {list(item['cams'].keys())}")
        output_paths[cam_name] = render_camera_overlay(
            refined_occ_dir=args.refined_occ_dir,
            metadata=metadata,
            item=item,
            cam_name=cam_name,
            dataset_path=args.dataset_path,
            save_dir=args.save_dir,
            alpha=args.alpha,
            point_radius=args.point_radius,
            min_depth=args.min_depth,
            max_depth=args.max_depth,
            chunk_size=args.chunk_size,
            score_threshold=args.score_threshold,
            min_valid_votes=args.min_valid_votes,
            max_points=args.max_points,
            visual_subdivision=args.visual_subdivision,
            color_table=color_table,
            add_legend=False,
            legend_class_ids=legend_class_ids,
            palette_name=args.color_palette,
            depth_gate=args.depth_gate,
            depth_occ_render_folder=args.depth_occ_render_folder,
            eval_mode=args.eval_mode,
            depth_npz_name=args.depth_npz_name,
            depth_key=args.depth_key,
            depth_margin=args.depth_margin,
            depth_gate_mode=args.depth_gate_mode,
            depth_background=args.depth_background,
        )
    if args.make_surround:
        fine_res = float(metadata["fusion"]["fine_res"])
        visual_res = fine_res / max(int(args.visual_subdivision), 1)
        fine_tag = f"{visual_res:g}m"
        gate_tag = f"_depth_{args.depth_gate_mode}_m{args.depth_margin:g}" if args.depth_gate else ""
        vote_tag = f"_minv{args.min_valid_votes}" if args.min_valid_votes > 0 else ""
        surround_output = args.surround_output or os.path.join(args.save_dir, f"projected_occ_surround_{fine_tag}{vote_tag}{gate_tag}.png")
        output_path = make_surround_image(
            camera_paths=output_paths,
            output_path=surround_output,
            tile_width=args.surround_tile_width,
            labels=not args.no_surround_labels,
            label_height=args.surround_label_height,
        )
        if args.add_legend:
            image_bgr = cv2.imread(output_path, cv2.IMREAD_COLOR)
            if image_bgr is None:
                raise FileNotFoundError(f"Failed to read surround image for legend: {output_path}")
            image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            image = append_legend(image, legend_entries(args.color_palette, legend_class_ids), row_height=42)
            if not cv2.imwrite(output_path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
                raise RuntimeError(f"Failed to update surround legend: {output_path}")


if __name__ == "__main__":
    main()
