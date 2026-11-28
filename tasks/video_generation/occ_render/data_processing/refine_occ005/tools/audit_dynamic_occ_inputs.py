import argparse
import json
import logging
import os
import pickle
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

PARENT_DIR = Path(__file__).resolve().parent.parent
if str(PARENT_DIR) not in sys.path:
    sys.path.append(str(PARENT_DIR))

try:
    from instance_ellipsoid_renderer import draw_box_wireframes
    from instance_gaussian_utils import RenderConfig
    from occ005_constants import SURROUND_CAMERA_ORDER
    from static_occ_projection_utils import convert_nuscenes_path
except ImportError:
    from .instance_ellipsoid_renderer import draw_box_wireframes
    from .instance_gaussian_utils import RenderConfig
    from .occ005_constants import SURROUND_CAMERA_ORDER
    from .static_occ_projection_utils import convert_nuscenes_path


LOGGER = logging.getLogger(__name__)

CAM_NAMES = list(SURROUND_CAMERA_ORDER)
TRACK_ID_FIELDS = ("track_id", "track_ids", "instance_tokens", "instance_token", "gt_instance_tokens", "instance_inds")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit dynamic OCC metadata, labels, and 3D box projection conventions.")
    parser.add_argument("--info_file", type=str, required=True)
    parser.add_argument("--dataset_path", type=str, default="occ_render/data")
    parser.add_argument("--occ_base_path", type=str, required=True)
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--eval_mode", type=str, default="train")
    parser.add_argument("--scene_index", type=int, default=0)
    parser.add_argument("--frame_stride", type=int, default=6)
    parser.add_argument("--max_audit_frames", type=int, default=40)
    parser.add_argument("--overlay_token_index", type=int, default=0)
    parser.add_argument("--occ_key", type=str, default="semantics")
    parser.add_argument("--occ_npz_name", type=str, default="labels.npz")
    parser.add_argument("--mask_keys", type=str, default="mask_lidar,mask_camera")
    parser.add_argument("--cams", nargs="+", default=["all"])
    parser.add_argument("--box_frame_candidates", type=str, default="lidar,ego")
    parser.add_argument("--box_size_order_candidates", type=str, default="wlh,lwh")
    parser.add_argument("--yaw_offset_candidates", type=str, default="90,0,-90")
    parser.add_argument("--front_axis_candidates", type=str, default="-1,1")
    parser.add_argument("--max_overlay_boxes", type=int, default=80)
    parser.add_argument("--line_thickness", type=int, default=2)
    return parser.parse_args()


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")


def parse_csv(value: str) -> Tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


def parse_float_csv(value: str) -> Tuple[float, ...]:
    return tuple(float(item) for item in parse_csv(value))


def parse_int_csv(value: str) -> Tuple[int, ...]:
    return tuple(int(item) for item in parse_csv(value))


def json_ready(value: object) -> object:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    return value


def load_cfg(info_file: str) -> Dict:
    with open(info_file, "rb") as f:
        return pickle.load(f)


def scene_tokens(cfg: Dict, scene_index: int, frame_stride: int, max_frames: int) -> List[str]:
    tokens = list(cfg["scene_tokens"][scene_index][::frame_stride])
    if max_frames > 0:
        tokens = tokens[:max_frames]
    return tokens


def resolve_occ_path(occ_base_path: str, eval_mode: str, token: str, npz_name: str) -> Optional[str]:
    candidates = [
        os.path.join(occ_base_path, token, npz_name),
        os.path.join(occ_base_path, eval_mode, token, npz_name),
        os.path.join(occ_base_path, token, "labels.npz"),
        os.path.join(occ_base_path, eval_mode, token, "labels.npz"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    for scene_name in sorted(os.listdir(occ_base_path)) if os.path.isdir(occ_base_path) else []:
        path = os.path.join(occ_base_path, scene_name, token, npz_name)
        if os.path.exists(path):
            return path
    return None


def normalize_names(names: object) -> List[str]:
    result = []
    for name in list(names):
        if isinstance(name, bytes):
            name = name.decode("utf-8")
        result.append(str(name).split(".")[-1])
    return result


def item_track_ids(item: Dict, num_boxes: int) -> Tuple[Optional[str], Optional[List[str]]]:
    for field in TRACK_ID_FIELDS:
        if field not in item:
            continue
        values = item[field]
        if isinstance(values, np.ndarray):
            values = values.tolist()
        if isinstance(values, (str, bytes)):
            values = [values]
        values = list(values)
        if len(values) == num_boxes:
            return field, [str(json_ready(value)) for value in values]
    return None, None


def audit_item(item: Dict, token: str) -> Dict:
    boxes = np.asarray(item.get("gt_boxes", []), dtype=np.float64)
    if boxes.ndim == 1 and boxes.size > 0:
        boxes = boxes[None, :]
    names = normalize_names(item.get("gt_names", []))
    valid_flag = np.asarray(item.get("valid_flag", np.ones((boxes.shape[0],), dtype=bool))).astype(bool)
    track_field, track_ids = item_track_ids(item, boxes.shape[0])
    return {
        "token": token,
        "timestamp": json_ready(item.get("timestamp")),
        "keys": sorted(str(key) for key in item.keys()),
        "gt_boxes_shape": list(boxes.shape),
        "gt_names_len": len(names),
        "valid_flag_shape": list(valid_flag.shape),
        "valid_count": int(valid_flag.sum()),
        "track_id_field": track_field,
        "track_id_len": None if track_ids is None else len(track_ids),
        "track_id_unique": None if track_ids is None else len(set(track_ids)),
        "name_counts": {name: int(names.count(name)) for name in sorted(set(names))},
        "has_ego2global": "ego2global_rotation" in item and "ego2global_translation" in item,
        "has_lidar2ego": "lidar2ego_rotation" in item and "lidar2ego_translation" in item,
    }


def audit_labels(path: str, occ_key: str, mask_keys: Iterable[str]) -> Dict:
    with np.load(path) as data:
        keys = list(data.keys())
        if occ_key not in data:
            raise KeyError(f"{path} missing {occ_key}; available keys={keys}")
        semantics = np.asarray(data[occ_key])
        unique, counts = np.unique(semantics, return_counts=True)
        label_counts = {str(int(label)): int(count) for label, count in zip(unique, counts)}
        mask_stats = {}
        for key in mask_keys:
            if key not in data:
                mask_stats[key] = {"exists": False}
                continue
            mask = np.asarray(data[key]).astype(bool)
            mask_stats[key] = {
                "exists": True,
                "shape": list(mask.shape),
                "true_ratio": float(mask.mean()),
                "true_count": int(mask.sum()),
            }
    return {
        "path": path,
        "keys": keys,
        "semantics_shape": list(semantics.shape),
        "semantics_dtype": str(semantics.dtype),
        "semantics_min": int(semantics.min()),
        "semantics_max": int(semantics.max()),
        "label_counts": label_counts,
        "mask_stats": mask_stats,
    }


def summarize_tracks(items: Sequence[Tuple[str, Dict]]) -> Dict:
    tracks: Dict[str, Dict] = {}
    missing = 0
    for token, item in items:
        boxes = np.asarray(item.get("gt_boxes", []), dtype=np.float64)
        if boxes.ndim == 1 and boxes.size > 0:
            boxes = boxes[None, :]
        names = normalize_names(item.get("gt_names", []))
        _, track_ids = item_track_ids(item, boxes.shape[0])
        if track_ids is None:
            missing += 1
            continue
        for box, name, track_id in zip(boxes, names, track_ids):
            stat = tracks.setdefault(track_id, {"frames": 0, "names": {}, "centers": [], "sizes": []})
            stat["frames"] += 1
            stat["names"][name] = stat["names"].get(name, 0) + 1
            stat["centers"].append(box[:3].astype(float))
            stat["sizes"].append(box[3:6].astype(float))
    summaries = []
    for track_id, stat in tracks.items():
        centers = np.asarray(stat["centers"], dtype=np.float64)
        sizes = np.asarray(stat["sizes"], dtype=np.float64)
        center_step = np.linalg.norm(np.diff(centers, axis=0), axis=1) if centers.shape[0] > 1 else np.zeros((0,))
        summaries.append(
            {
                "track_id": track_id,
                "frames": int(stat["frames"]),
                "names": stat["names"],
                "center_step_max": float(center_step.max()) if center_step.size else 0.0,
                "center_step_mean": float(center_step.mean()) if center_step.size else 0.0,
                "size_std": sizes.std(axis=0).round(4).tolist() if sizes.size else [],
            }
        )
    summaries.sort(key=lambda item: item["frames"], reverse=True)
    return {
        "missing_track_id_frames": missing,
        "num_tracks": len(summaries),
        "top_tracks": summaries[:20],
    }


def render_box_overlays(
    item: Dict,
    dataset_path: str,
    save_dir: str,
    cams: Sequence[str],
    args: argparse.Namespace,
) -> List[Dict]:
    outputs = []
    box_frames = parse_csv(args.box_frame_candidates)
    size_orders = parse_csv(args.box_size_order_candidates)
    yaw_offsets = parse_float_csv(args.yaw_offset_candidates)
    front_axes = parse_int_csv(args.front_axis_candidates)
    for box_frame in box_frames:
        for size_order in size_orders:
            for yaw_offset in yaw_offsets:
                for front_axis in front_axes:
                    candidate = f"frame-{box_frame}_size-{size_order}_yaw-{yaw_offset:g}_front-{front_axis}"
                    candidate_dir = os.path.join(save_dir, "box_projection_sanity", candidate)
                    os.makedirs(candidate_dir, exist_ok=True)
                    camera_outputs = {}
                    for cam_name in cams:
                        rgb_path = convert_nuscenes_path(item["cams"][cam_name]["data_path"], dataset_path)
                        image_bgr = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
                        if image_bgr is None:
                            raise FileNotFoundError(f"Failed to read RGB image: {rgb_path}")
                        image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
                        render_item = item
                        if args.max_overlay_boxes > 0:
                            render_item = dict(item)
                            render_item["gt_boxes"] = np.asarray(item.get("gt_boxes", []))[: args.max_overlay_boxes]
                            render_item["gt_names"] = list(item.get("gt_names", []))[: args.max_overlay_boxes]
                            if "valid_flag" in item:
                                render_item["valid_flag"] = np.asarray(item["valid_flag"])[: args.max_overlay_boxes]
                        render_cfg = RenderConfig(
                            image_height=image.shape[0],
                            image_width=image.shape[1],
                            grid_resolution=9,
                            point_radius=2,
                            min_depth=1.0,
                            max_depth=80.0,
                            alpha_scale=0.72,
                            semantic_weight=1.0,
                            box_frame=box_frame,
                            box_size_order=size_order,
                            render_mode="analytic",
                            yaw_offset_deg=yaw_offset,
                            draw_boxes=True,
                            draw_box_heading=True,
                            box_line_thickness=args.line_thickness,
                            front_axis_sign=front_axis,
                        )
                        overlay = draw_box_wireframes(image.copy(), render_item, cam_name, render_cfg)
                        output_path = os.path.join(candidate_dir, f"{item['token']}_{cam_name}.png")
                        if not cv2.imwrite(output_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)):
                            raise RuntimeError(f"Failed to write {output_path}")
                        camera_outputs[cam_name] = output_path
                    outputs.append({"candidate": candidate, "config": asdict(render_cfg), "outputs": camera_outputs})
    return outputs


def main() -> None:
    configure_logging()
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)
    cfg = load_cfg(args.info_file)
    info_by_token = {item["token"]: item for item in cfg["infos"]}
    tokens = scene_tokens(cfg, args.scene_index, args.frame_stride, args.max_audit_frames)
    items = [(token, info_by_token[token]) for token in tokens if token in info_by_token]
    if not items:
        raise ValueError(f"No valid info items for scene_index={args.scene_index}")

    mask_keys = parse_csv(args.mask_keys)
    item_audits = [audit_item(item, token) for token, item in items]
    label_audits = []
    for token, _ in items[: min(5, len(items))]:
        occ_path = resolve_occ_path(args.occ_base_path, args.eval_mode, token, args.occ_npz_name)
        if occ_path is None:
            label_audits.append({"token": token, "error": "missing_occ_path"})
            continue
        label_audits.append({"token": token, **audit_labels(occ_path, args.occ_key, mask_keys)})

    overlay_idx = min(max(args.overlay_token_index, 0), len(items) - 1)
    overlay_item = items[overlay_idx][1]
    cams = CAM_NAMES if args.cams == ["all"] else args.cams
    box_outputs = render_box_overlays(overlay_item, args.dataset_path, args.save_dir, cams, args)

    audit = {
        "info_file": args.info_file,
        "dataset_path": args.dataset_path,
        "occ_base_path": args.occ_base_path,
        "scene_index": args.scene_index,
        "frame_stride": args.frame_stride,
        "tokens": tokens,
        "top_level_keys": sorted(str(key) for key in cfg.keys()),
        "num_infos": len(cfg.get("infos", [])),
        "num_scene_tokens": len(cfg.get("scene_tokens", [])),
        "item_audits": item_audits,
        "track_summary": summarize_tracks(items),
        "label_audits": label_audits,
        "box_projection_outputs": box_outputs,
    }
    output_path = os.path.join(args.save_dir, f"metadata_audit_scene{args.scene_index}.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(json_ready(audit), f, indent=2, sort_keys=True)
    LOGGER.info("Wrote audit: %s", output_path)


if __name__ == "__main__":
    main()
