import argparse
import json
import logging
import math
import os
import pickle
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from pyquaternion import Quaternion

try:
    from occ_label_mapping import map_nuscenes_category_to_occ
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils.geometry_utils import BoxVisibility, transform_matrix
except ImportError as exc:
    try:
        from .occ_label_mapping import map_nuscenes_category_to_occ
        from nuscenes.nuscenes import NuScenes
        from nuscenes.utils.geometry_utils import BoxVisibility, transform_matrix
    except ImportError:
        raise ImportError("nuscenes-devkit is required. Install with `python -m pip install nuscenes-devkit`.") from exc


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class KeyframeBoxRecord:
    sample_token: str
    sample_data_token: str
    annotation_token: str
    track_id: str
    category_name: str
    nuscenes_category_name: str
    nuscenes_category_short_name: str
    semantic_id: int
    semantic_name: str
    semantic_group: str
    is_dynamic: bool
    is_static: bool
    center_lidar: Tuple[float, float, float]
    size_wlh: Tuple[float, float, float]
    yaw_lidar: float
    center_global: Tuple[float, float, float]
    yaw_global: float
    num_lidar_pts: int
    num_radar_pts: int


@dataclass(frozen=True)
class KeyframeRecord:
    scene_name: str
    sample_token: str
    timestamp: int
    lidar_sample_data_token: str
    lidar_to_ego: List[List[float]]
    ego_to_global: List[List[float]]
    lidar_to_global: List[List[float]]
    boxes: List[KeyframeBoxRecord]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export nuScenes keyframe boxes, track ids, and transforms via official API.")
    parser.add_argument("--dataroot", type=str, default="occ_render/data")
    parser.add_argument("--version", type=str, default="v1.0-trainval")
    parser.add_argument("--info_file", type=str, default=None)
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--scene_index", type=int, default=0)
    parser.add_argument("--max_keyframes", type=int, default=40)
    parser.add_argument(
        "--target_tokens",
        type=str,
        default=None,
        help=(
            "Comma-separated sample tokens to export. When set, these tokens are "
            "used as the source of truth instead of nusc.scene[scene_index]."
        ),
    )
    parser.add_argument("--compare_info_boxes", action="store_true")
    return parser.parse_args()


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")


def yaw_from_quaternion(quaternion: Quaternion) -> float:
    matrix = quaternion.rotation_matrix
    return float(math.atan2(matrix[1, 0], matrix[0, 0]))


def matrix_from_record(rotation: Sequence[float], translation: Sequence[float]) -> np.ndarray:
    return transform_matrix(np.asarray(translation, dtype=np.float64), Quaternion(rotation), inverse=False)


def keyframe_tokens_for_scene(nusc: NuScenes, scene_index: int, max_keyframes: int) -> Tuple[str, List[str]]:
    if scene_index < 0 or scene_index >= len(nusc.scene):
        raise IndexError(f"scene_index={scene_index} out of range 0..{len(nusc.scene) - 1}")
    scene = nusc.scene[scene_index]
    tokens: List[str] = []
    token = scene["first_sample_token"]
    while token:
        tokens.append(token)
        sample = nusc.get("sample", token)
        token = sample["next"]
        if max_keyframes > 0 and len(tokens) >= max_keyframes:
            break
    return scene["name"], tokens


def parse_target_tokens(value: Optional[str]) -> List[str]:
    if value is None:
        return []
    return [token.strip() for token in value.split(",") if token.strip()]


def keyframe_tokens_for_targets(nusc: NuScenes, target_tokens: Sequence[str]) -> Tuple[str, int, List[str]]:
    if not target_tokens:
        raise ValueError("--target_tokens was provided but no tokens were parsed.")

    scene_tokens = []
    scene_names = []
    for token in target_tokens:
        sample = nusc.get("sample", token)
        scene = nusc.get("scene", sample["scene_token"])
        scene_tokens.append(scene["token"])
        scene_names.append(scene["name"])

    unique_scene_tokens = sorted(set(scene_tokens))
    if len(unique_scene_tokens) != 1:
        unique_scene_names = sorted(set(scene_names))
        raise ValueError(f"target_tokens span multiple official nuScenes scenes: {unique_scene_names}")

    scene_token = unique_scene_tokens[0]
    official_scene_index = next(index for index, scene in enumerate(nusc.scene) if scene["token"] == scene_token)
    return scene_names[0], official_scene_index, list(target_tokens)


def export_keyframe(nusc: NuScenes, scene_name: str, sample_token: str) -> KeyframeRecord:
    sample = nusc.get("sample", sample_token)
    lidar_token = sample["data"]["LIDAR_TOP"]
    lidar_data = nusc.get("sample_data", lidar_token)
    calibrated = nusc.get("calibrated_sensor", lidar_data["calibrated_sensor_token"])
    ego_pose = nusc.get("ego_pose", lidar_data["ego_pose_token"])

    lidar_to_ego = matrix_from_record(calibrated["rotation"], calibrated["translation"])
    ego_to_global = matrix_from_record(ego_pose["rotation"], ego_pose["translation"])
    lidar_to_global = ego_to_global @ lidar_to_ego

    _, boxes_lidar, _ = nusc.get_sample_data(
        lidar_token,
        box_vis_level=BoxVisibility.NONE,
        selected_anntokens=sample["anns"],
    )

    box_records: List[KeyframeBoxRecord] = []
    for box in boxes_lidar:
        ann = nusc.get("sample_annotation", box.token)
        global_box = nusc.get_box(box.token)
        category_full_name = ann["category_name"]
        category_short_name = category_full_name.split(".")[-1]
        occ_category = map_nuscenes_category_to_occ(category_full_name)
        box_records.append(
            KeyframeBoxRecord(
                sample_token=sample_token,
                sample_data_token=lidar_token,
                annotation_token=box.token,
                track_id=ann["instance_token"],
                category_name=occ_category.semantic_name,
                nuscenes_category_name=category_full_name,
                nuscenes_category_short_name=category_short_name,
                semantic_id=occ_category.semantic_id,
                semantic_name=occ_category.semantic_name,
                semantic_group=occ_category.semantic_group,
                is_dynamic=occ_category.is_dynamic,
                is_static=occ_category.is_static,
                center_lidar=tuple(float(v) for v in box.center),
                size_wlh=tuple(float(v) for v in box.wlh),
                yaw_lidar=yaw_from_quaternion(box.orientation),
                center_global=tuple(float(v) for v in global_box.center),
                yaw_global=yaw_from_quaternion(global_box.orientation),
                num_lidar_pts=int(ann.get("num_lidar_pts", 0)),
                num_radar_pts=int(ann.get("num_radar_pts", 0)),
            )
        )

    return KeyframeRecord(
        scene_name=scene_name,
        sample_token=sample_token,
        timestamp=int(sample["timestamp"]),
        lidar_sample_data_token=lidar_token,
        lidar_to_ego=lidar_to_ego.tolist(),
        ego_to_global=ego_to_global.tolist(),
        lidar_to_global=lidar_to_global.tolist(),
        boxes=box_records,
    )


def load_info_by_token(info_file: Optional[str]) -> Dict[str, Dict]:
    if not info_file:
        return {}
    with open(info_file, "rb") as f:
        cfg = pickle.load(f)
    return {item["token"]: item for item in cfg.get("infos", [])}


def compare_with_info_boxes(records: Iterable[KeyframeRecord], info_by_token: Dict[str, Dict]) -> List[Dict]:
    comparisons: List[Dict] = []
    for record in records:
        item = info_by_token.get(record.sample_token)
        if item is None:
            comparisons.append({"sample_token": record.sample_token, "error": "missing_info_item"})
            continue
        info_boxes = np.asarray(item.get("gt_boxes", []), dtype=np.float64)
        if info_boxes.ndim == 1 and info_boxes.size > 0:
            info_boxes = info_boxes[None, :]
        api_centers = np.asarray([box.center_lidar for box in record.boxes], dtype=np.float64)
        if info_boxes.size == 0 or api_centers.size == 0:
            comparisons.append({"sample_token": record.sample_token, "error": "empty_boxes"})
            continue
        distances = np.linalg.norm(info_boxes[:, None, :3] - api_centers[None, :, :], axis=2)
        nearest = distances.argmin(axis=1)
        min_dist = distances[np.arange(distances.shape[0]), nearest]
        comparisons.append(
            {
                "sample_token": record.sample_token,
                "num_info_boxes": int(info_boxes.shape[0]),
                "num_api_boxes": int(api_centers.shape[0]),
                "center_lidar_match_mean": float(min_dist.mean()),
                "center_lidar_match_max": float(min_dist.max()),
                "matched_track_ids": [record.boxes[int(index)].track_id for index in nearest],
                "matched_annotation_tokens": [record.boxes[int(index)].annotation_token for index in nearest],
            }
        )
    return comparisons


def json_ready(value: object) -> object:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, list):
        return [json_ready(item) for item in value]
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if hasattr(value, "__dataclass_fields__"):
        return json_ready(value.__dict__)
    return value


def main() -> None:
    configure_logging()
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    LOGGER.info("Loading NuScenes %s from %s", args.version, args.dataroot)
    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
    target_tokens = parse_target_tokens(args.target_tokens)
    if target_tokens:
        scene_name, official_scene_index, tokens = keyframe_tokens_for_targets(nusc, target_tokens)
        LOGGER.info(
            "Using %d target tokens from %s (pipeline_scene_index=%d, official_scene_index=%d).",
            len(tokens),
            scene_name,
            args.scene_index,
            official_scene_index,
        )
    else:
        scene_name, tokens = keyframe_tokens_for_scene(nusc, args.scene_index, args.max_keyframes)
        official_scene_index = args.scene_index
        LOGGER.info("Scene %s keyframes=%d", scene_name, len(tokens))

    records = [export_keyframe(nusc, scene_name, token) for token in tokens]
    info_by_token = load_info_by_token(args.info_file)
    comparisons = compare_with_info_boxes(records, info_by_token) if args.compare_info_boxes else []

    output = {
        "dataroot": args.dataroot,
        "version": args.version,
        "scene_index": args.scene_index,
        "official_scene_index": official_scene_index,
        "scene_name": scene_name,
        "token_source": "target_tokens" if target_tokens else "official_scene_index",
        "target_tokens": tokens,
        "num_keyframes": len(records),
        "keyframes": records,
        "info_box_comparisons": comparisons,
    }
    output_path = os.path.join(args.save_dir, f"nuscenes_keyframe_tracks_scene{args.scene_index}.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(json_ready(output), f, indent=2, sort_keys=True)
    LOGGER.info("Wrote %s", output_path)


if __name__ == "__main__":
    main()
