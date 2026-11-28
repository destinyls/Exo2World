import json
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:
    from occ_label_mapping import OCC_LABEL_NAMES, map_nuscenes_category_to_occ
except ImportError:
    from .occ_label_mapping import OCC_LABEL_NAMES, map_nuscenes_category_to_occ


REQUIRED_BOX_FIELDS = (
    "track_id",
    "center_global",
    "center_lidar",
    "size_wlh",
    "yaw_global",
    "sample_token",
)


@dataclass(frozen=True)
class KeyframeBox:
    sample_token: str
    sample_index: int
    timestamp: int
    track_id: str
    annotation_token: str
    semantic_id: int
    semantic_name: str
    semantic_group: str
    nuscenes_category_name: str
    center_global: Tuple[float, float, float]
    center_lidar: Tuple[float, float, float]
    size_wlh: Tuple[float, float, float]
    yaw_global: float
    ego_to_global: np.ndarray
    lidar_to_global: np.ndarray


@dataclass(frozen=True)
class KeyframeTrackData:
    scene_index: int
    scene_name: str
    keyframes: Tuple[Dict, ...]
    boxes: Tuple[KeyframeBox, ...]

    @property
    def dynamic_boxes(self) -> Tuple[KeyframeBox, ...]:
        return tuple(box for box in self.boxes if box.semantic_group == "dynamic")


def load_json(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str, payload: Dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(json_ready(payload), f, indent=2, sort_keys=True)


def json_ready(value: object) -> object:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, tuple):
        return [json_ready(item) for item in value]
    if isinstance(value, list):
        return [json_ready(item) for item in value]
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if hasattr(value, "__dataclass_fields__"):
        return json_ready(value.__dict__)
    return value


def as_matrix(value: Sequence[Sequence[float]], field: str) -> np.ndarray:
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape != (4, 4):
        raise ValueError(f"Expected {field} to be 4x4, got shape {matrix.shape}")
    return matrix


def as_float_tuple(value: Sequence[float], length: int, field: str) -> Tuple[float, ...]:
    array = np.asarray(value, dtype=np.float64)
    if array.shape[0] != length:
        raise ValueError(f"Expected {field} length {length}, got {array.shape}")
    return tuple(float(item) for item in array)


def normalize_box_dict(raw_box: Dict) -> Dict:
    missing = [field for field in REQUIRED_BOX_FIELDS if field not in raw_box]
    if missing:
        raise KeyError(f"Box missing required fields: {missing}")

    category_source = raw_box.get("nuscenes_category_name") or raw_box.get("category_name", "")
    if "semantic_id" in raw_box and "semantic_name" in raw_box:
        semantic_id = int(raw_box["semantic_id"])
        semantic_name = str(raw_box["semantic_name"])
        mapped = map_nuscenes_category_to_occ(semantic_name)
        semantic_group = str(raw_box.get("semantic_group") or mapped.semantic_group)
        is_dynamic = bool(raw_box.get("is_dynamic", semantic_group == "dynamic"))
        is_static = bool(raw_box.get("is_static", semantic_group == "static"))
    else:
        mapped = map_nuscenes_category_to_occ(str(category_source))
        semantic_id = mapped.semantic_id
        semantic_name = mapped.semantic_name
        semantic_group = mapped.semantic_group
        is_dynamic = mapped.is_dynamic
        is_static = mapped.is_static

    normalized = dict(raw_box)
    normalized["category_name"] = semantic_name
    normalized["semantic_id"] = semantic_id
    normalized["semantic_name"] = semantic_name
    normalized["semantic_group"] = semantic_group
    normalized["is_dynamic"] = is_dynamic
    normalized["is_static"] = is_static
    normalized.setdefault("nuscenes_category_name", str(category_source))
    normalized.setdefault("nuscenes_category_short_name", str(category_source).split(".")[-1])
    return normalized


def load_keyframe_track_data(path: str) -> KeyframeTrackData:
    payload = load_json(path)
    keyframes = tuple(payload.get("keyframes", []))
    boxes: List[KeyframeBox] = []
    for sample_index, keyframe in enumerate(keyframes):
        sample_token = str(keyframe["sample_token"])
        timestamp = int(keyframe.get("timestamp", 0))
        ego_to_global = as_matrix(keyframe["ego_to_global"], "ego_to_global")
        lidar_to_global = as_matrix(keyframe["lidar_to_global"], "lidar_to_global")
        for raw_box in keyframe.get("boxes", []):
            box = normalize_box_dict(raw_box)
            boxes.append(
                KeyframeBox(
                    sample_token=sample_token,
                    sample_index=sample_index,
                    timestamp=timestamp,
                    track_id=str(box["track_id"]),
                    annotation_token=str(box.get("annotation_token", "")),
                    semantic_id=int(box["semantic_id"]),
                    semantic_name=str(box["semantic_name"]),
                    semantic_group=str(box["semantic_group"]),
                    nuscenes_category_name=str(box.get("nuscenes_category_name", "")),
                    center_global=as_float_tuple(box["center_global"], 3, "center_global"),
                    center_lidar=as_float_tuple(box["center_lidar"], 3, "center_lidar"),
                    size_wlh=as_float_tuple(box["size_wlh"], 3, "size_wlh"),
                    yaw_global=float(box["yaw_global"]),
                    ego_to_global=ego_to_global,
                    lidar_to_global=lidar_to_global,
                )
            )
    return KeyframeTrackData(
        scene_index=int(payload.get("scene_index", 0)),
        scene_name=str(payload.get("scene_name", "")),
        keyframes=keyframes,
        boxes=tuple(boxes),
    )


def group_boxes_by_track(boxes: Iterable[KeyframeBox]) -> Dict[str, List[KeyframeBox]]:
    grouped: Dict[str, List[KeyframeBox]] = defaultdict(list)
    for box in boxes:
        grouped[box.track_id].append(box)
    for values in grouped.values():
        values.sort(key=lambda item: item.sample_index)
    return dict(grouped)


def summarize_track_data(data: KeyframeTrackData) -> Dict:
    semantic_counts = Counter()
    group_counts = Counter()
    track_lengths = Counter()
    grouped = group_boxes_by_track(data.dynamic_boxes)
    for box in data.boxes:
        label = f"{box.semantic_id}:{OCC_LABEL_NAMES.get(box.semantic_id, box.semantic_name)}"
        semantic_counts[label] += 1
        group_counts[box.semantic_group] += 1
    for values in grouped.values():
        track_lengths[len(values)] += 1
    return {
        "scene_index": data.scene_index,
        "scene_name": data.scene_name,
        "num_keyframes": len(data.keyframes),
        "num_boxes": len(data.boxes),
        "num_dynamic_boxes": len(data.dynamic_boxes),
        "num_dynamic_tracks": len(grouped),
        "semantic_counts": dict(sorted(semantic_counts.items())),
        "semantic_group_counts": dict(sorted(group_counts.items())),
        "dynamic_track_length_counts": {str(key): value for key, value in sorted(track_lengths.items())},
    }


def write_track_index(data: KeyframeTrackData, output_path: str, min_track_frames: int = 1) -> Dict:
    grouped = group_boxes_by_track(data.dynamic_boxes)
    tracks = []
    for track_id, boxes in sorted(grouped.items()):
        if len(boxes) < min_track_frames:
            continue
        centers = np.asarray([box.center_global for box in boxes], dtype=np.float64)
        step = np.linalg.norm(np.diff(centers, axis=0), axis=1) if centers.shape[0] > 1 else np.zeros((0,))
        tracks.append(
            {
                "track_id": track_id,
                "semantic_id": boxes[0].semantic_id,
                "semantic_name": boxes[0].semantic_name,
                "frames": len(boxes),
                "first_sample_token": boxes[0].sample_token,
                "last_sample_token": boxes[-1].sample_token,
                "center_step_mean": float(step.mean()) if step.size else 0.0,
                "center_step_max": float(step.max()) if step.size else 0.0,
            }
        )
    payload = summarize_track_data(data)
    payload["min_track_frames"] = int(min_track_frames)
    payload["tracks"] = tracks
    write_json(output_path, payload)
    return payload
