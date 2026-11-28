"""Adapt generated Virtual RGB with the existing GT Vehicle DiffusionDrive converter.

Camera/box/trajectory math is reused from prepare_infos_fourcam_phase5.py.
The source is read-only; derivative model indexes are written separately.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np


SCENE_STRIDE = 5
FRAME_DT_US = 100_000
PHASE_TIMESTAMP_SPAN_US = 20_000_000
FUTURE_AGENT_STEPS = 12
FUTURE_EGO_STEPS = 6
CAMERA_SLOTS = {
    "CAM_FRONT": "CAM_FRONT",
    "CAM_RIGHT": "CAM_RIGHT",
    "CAM_LEFT": "CAM_LEFT",
    "CAM_BACK": "CAM_BACK",
}
NAME_MAPPING = {
    "movable_object.barrier": "barrier",
    "vehicle.bicycle": "bicycle",
    "vehicle.bus.rigid": "bus",
    "vehicle.car": "car",
    "vehicle.construction": "construction_vehicle",
    "vehicle.motorcycle": "motorcycle",
    "human.pedestrian.adult": "pedestrian",
    "movable_object.trafficcone": "traffic_cone",
    "vehicle.trailer": "trailer",
    "vehicle.truck": "truck",
}
SOURCE_TABLES = (
    "scene",
    "split",
    "sample",
    "sample_data",
    "calibrated_sensor",
    "ego_pose",
    "sample_annotation",
    "instance",
    "category",
    "map",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_table(source: Path, name: str) -> Any:
    with (source / "v1.0-trainval" / f"{name}.json").open() as handle:
        return json.load(handle)


def rotation_matrix(quaternion: list[float]) -> np.ndarray:
    values = np.asarray(quaternion, dtype=np.float64)
    if values.shape != (4,) or not np.isfinite(values).all():
        raise ValueError(f"Invalid quaternion: {quaternion}")
    values /= np.linalg.norm(values)
    w, x, y, z = values
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def global_sensor_pose(
    sample_data: dict[str, Any],
    calibrations: dict[str, dict[str, Any]],
    poses: dict[str, dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray]:
    calibration = calibrations[sample_data["calibrated_sensor_token"]]
    pose = poses[sample_data["ego_pose_token"]]
    ego_rotation = rotation_matrix(pose["rotation"])
    sensor_rotation = rotation_matrix(calibration["rotation"])
    rotation = ego_rotation @ sensor_rotation
    translation = np.asarray(pose["translation"], dtype=np.float64)
    translation += ego_rotation @ np.asarray(calibration["translation"], dtype=np.float64)
    return rotation, translation


def source_file(source: Path, relative: str) -> str:
    root = source.resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Path escapes source dataset: {relative}")
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(path)
    return str(path)


def frame_lookup(
    samples: list[dict[str, Any]],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, tuple[str, int]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        grouped[sample["scene_token"]].append(sample)
    locations = {}
    for scene_token, frames in grouped.items():
        frames.sort(key=lambda item: item["timestamp"])
        if len(frames) != 81:
            raise ValueError(f"Scene {scene_token} has {len(frames)} frames")
        for index, frame in enumerate(frames):
            if frame["timestamp"] != frames[0]["timestamp"] + index * FRAME_DT_US:
                raise ValueError(f"Scene {scene_token} has an irregular timestamp")
            locations[frame["token"]] = (scene_token, index)
    return grouped, locations


def agent_velocity(
    annotation: dict[str, Any],
    annotations: dict[str, dict[str, Any]],
    locations: dict[str, tuple[str, int]],
    lidar_rotation: np.ndarray,
) -> np.ndarray:
    current_scene, current_index = locations[annotation["sample_token"]]
    prev_token = annotation.get("prev", "")
    next_token = annotation.get("next", "")
    prev = annotations.get(prev_token)
    next_ = annotations.get(next_token)
    endpoints = []
    for candidate in (prev, next_):
        if candidate is None:
            continue
        scene, index = locations[candidate["sample_token"]]
        if scene == current_scene and abs(index - current_index) == 1:
            endpoints.append((index, np.asarray(candidate["translation"], dtype=np.float64)))
    current = np.asarray(annotation["translation"], dtype=np.float64)
    if len(endpoints) == 2:
        endpoints.sort(key=lambda item: item[0])
        velocity_global = (endpoints[1][1] - endpoints[0][1]) / 0.2
    elif endpoints:
        index, center = endpoints[0]
        velocity_global = (center - current) / ((index - current_index) * 0.1)
    else:
        velocity_global = np.zeros(3, dtype=np.float64)
    return (lidar_rotation.T @ velocity_global)[:2].astype(np.float32)


def future_agent(
    annotation: dict[str, Any],
    scene_token: str,
    frame_index: int,
    tracks: dict[str, dict[int, dict[str, Any]]],
    current_rotation: np.ndarray,
    current_translation: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    steps = np.zeros((FUTURE_AGENT_STEPS, 2), dtype=np.float32)
    mask = np.zeros(FUTURE_AGENT_STEPS, dtype=np.float32)
    prior = (current_rotation.T @ (
        np.asarray(annotation["translation"], dtype=np.float64) - current_translation
    ))[:2]
    track = tracks.get((scene_token, annotation["instance_token"]))
    if track is None:
        track = tracks[annotation["instance_token"]]
    for step in range(FUTURE_AGENT_STEPS):
        future = track.get(frame_index + (step + 1) * SCENE_STRIDE)
        if future is None or future["_scene_token"] != scene_token:
            break
        center = (current_rotation.T @ (
            np.asarray(future["translation"], dtype=np.float64) - current_translation
        ))[:2]
        steps[step] = center - prior
        mask[step] = 1
        prior = center
    return steps, mask


def future_ego(
    frames: list[dict[str, Any]],
    frame_index: int,
    sample_data: dict[str, dict[str, Any]],
    calibrations: dict[str, dict[str, Any]],
    poses: dict[str, dict[str, Any]],
    current_rotation: np.ndarray,
    current_translation: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    steps = np.zeros((FUTURE_EGO_STEPS, 2), dtype=np.float32)
    mask = np.zeros(FUTURE_EGO_STEPS, dtype=np.float32)
    prior = np.zeros(2, dtype=np.float64)
    for step in range(FUTURE_EGO_STEPS):
        index = frame_index + (step + 1) * SCENE_STRIDE
        if index >= len(frames):
            break
        lidar = sample_data[frames[index]["data"]["LIDAR_TOP"]]
        _, future_translation = global_sensor_pose(lidar, calibrations, poses)
        center = (current_rotation.T @ (future_translation - current_translation))[:2]
        steps[step] = center - prior
        mask[step] = 1
        prior = center
    command = np.zeros(3, dtype=np.float32)
    command[0 if prior[0] >= 2 else 1 if prior[0] <= -2 else 2] = 1
    return steps, mask, command


def build_infos(source: Path, output: Path, expected_scenes: int | None = None) -> dict[str, Any]:
    source, output = source.resolve(), output.resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Derivative indexes must be outside the source dataset")
    if output.exists():
        raise FileExistsError(output)
    scenes = load_table(source, "scene")
    split = load_table(source, "split")
    samples = load_table(source, "sample")
    sample_data = {x["token"]: x for x in load_table(source, "sample_data")}
    calibrations = {x["token"]: x for x in load_table(source, "calibrated_sensor")}
    poses = {x["token"]: x for x in load_table(source, "ego_pose")}
    annotations = {x["token"]: x for x in load_table(source, "sample_annotation")}
    instances = load_table(source, "instance")
    categories = {x["token"]: x["name"] for x in load_table(source, "category")}
    maps = load_table(source, "map")
    if any(x.get("filename") for x in maps):
        raise ValueError("Map content exists; reassess the no-map training contract")
    scene_by_token = {scene["token"]: scene for scene in scenes}
    grouped, locations = frame_lookup(samples)
    if len(grouped) != len(scenes) or len(locations) != 81 * len(scenes):
        raise ValueError("Scene/sample coverage mismatch")
    if expected_scenes is not None and len(scenes) != expected_scenes:
        raise ValueError("Unexpected pilot scene count")
    split_by_name = {}
    for split_name in ("train", "val", "test"):
        for name in split[split_name]:
            if name in split_by_name:
                raise ValueError("Scene belongs to multiple splits")
            split_by_name[name] = split_name
    if set(split_by_name) != {row["name"] for row in scenes}:
        raise ValueError("Scene split coverage mismatch")
    scene_names = defaultdict(set)
    for scene in scenes:
        if scene.get("split_name", split_by_name[scene["name"]]) != split_by_name[scene["name"]]:
            raise ValueError("Conflicting scene.split_name")
        scene["split_name"] = split_by_name[scene["name"]]
        scene_names[scene["split_name"]].add(scene["name"])
    for name in ("train", "val", "test"):
        if set(split[name]) != scene_names[name]:
            raise ValueError(f"Scene split mismatch: {name}")

    instance_index = {x["token"]: i for i, x in enumerate(instances)}
    instance_name = {
        x["token"]: NAME_MAPPING[categories[x["category_token"]]] for x in instances
    }
    tracks: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    for annotation in annotations.values():
        scene_token, index = locations[annotation["sample_token"]]
        annotation["_scene_token"] = scene_token
        tracks[(scene_token, annotation["instance_token"])][index] = annotation

    records = {"train": [], "val": [], "test": []}
    counts = Counter()
    seen_tokens = set()
    for scene_ordinal, scene in enumerate(sorted(scenes, key=lambda item: item["name"])):
        scene_token = scene["token"]
        scene_split = scene["split_name"]
        frames = grouped[scene_token]
        # Each phase is its own chronological 2 Hz stream. Together the five
        # streams use every 10 Hz train frame exactly once as an anchor.
        phases = range(SCENE_STRIDE) if scene_split == "train" else (0,)
        phase_indices = (
            (phase, index)
            for phase in phases
            for index in range(phase, len(frames), SCENE_STRIDE)
        )
        for phase, index in phase_indices:
            sample = frames[index]
            if sample["token"] in seen_tokens:
                raise ValueError("Duplicate sample token")
            seen_tokens.add(sample["token"])
            lidar = sample_data[sample["data"]["LIDAR_TOP"]]
            lidar_calibration = calibrations[lidar["calibrated_sensor_token"]]
            lidar_pose = poses[lidar["ego_pose_token"]]
            lidar_rotation, lidar_translation = global_sensor_pose(
                lidar, calibrations, poses
            )
            lidar_path = source_file(source, lidar["filename"])
            if Path(lidar_path).stat().st_size % 20:
                raise ValueError(f"LiDAR file is not 5-float points: {lidar_path}")
            info: dict[str, Any] = {
                "token": sample["token"],
                "scene_token": f"{scene_token}:phase{phase}",
                "source_scene_token": scene_token,
                "phase_offset": phase,
                "timestamp": (
                    (scene_ordinal * SCENE_STRIDE + phase) * PHASE_TIMESTAMP_SPAN_US
                    + (index - phase) * FRAME_DT_US
                ),
                "source_timestamp": sample["timestamp"],
                "lidar_path": lidar_path,
                "lidar2ego_translation": lidar_calibration["translation"],
                "lidar2ego_rotation": lidar_calibration["rotation"],
                "ego2global_translation": lidar_pose["translation"],
                "ego2global_rotation": lidar_pose["rotation"],
                "map_location": "gt_vehicle_no_vector_map",
                "map_annos": {0: [], 1: [], 2: []},
                "cams": {},
                "sweeps": [],
                "ego_status": np.zeros(10, dtype=np.float32),
            }
            if index >= phase + SCENE_STRIDE:
                previous = frames[index - SCENE_STRIDE]
                previous_lidar = sample_data[previous["data"]["LIDAR_TOP"]]
                info["sweeps"] = [{"data_path": source_file(source, previous_lidar["filename"])}]
            for slot, physical_camera in CAMERA_SLOTS.items():
                camera = sample_data[sample["data"][physical_camera]]
                camera_calibration = calibrations[camera["calibrated_sensor_token"]]
                camera_rotation, camera_translation = global_sensor_pose(
                    camera, calibrations, poses
                )
                info["cams"][slot] = {
                    "data_path": source_file(source, camera["filename"]),
                    "sensor2lidar_rotation": lidar_rotation.T @ camera_rotation,
                    "sensor2lidar_translation": lidar_rotation.T @ (
                        camera_translation - lidar_translation
                    ),
                    "cam_intrinsic": np.asarray(
                        camera_calibration["camera_intrinsic"], dtype=np.float64
                    ),
                    "physical_camera": physical_camera,
                }

            frame_annotations = [annotations[token] for token in sample["anns"]]
            n_boxes = len(frame_annotations)
            boxes = np.zeros((n_boxes, 7), dtype=np.float32)
            velocity = np.zeros((n_boxes, 2), dtype=np.float32)
            agent_future = np.zeros((n_boxes, FUTURE_AGENT_STEPS, 2), dtype=np.float32)
            agent_masks = np.zeros((n_boxes, FUTURE_AGENT_STEPS), dtype=np.float32)
            names = []
            indices = []
            for box_index, annotation in enumerate(frame_annotations):
                center_global = np.asarray(annotation["translation"], dtype=np.float64)
                center_lidar = lidar_rotation.T @ (center_global - lidar_translation)
                size_wlh = np.asarray(annotation["size"], dtype=np.float64)
                box_rotation = lidar_rotation.T @ rotation_matrix(annotation["rotation"])
                yaw = math.atan2(box_rotation[1, 0], box_rotation[0, 0])
                boxes[box_index] = [*center_lidar, size_wlh[1], size_wlh[0],
                                    size_wlh[2], yaw]
                velocity[box_index] = agent_velocity(
                    annotation, annotations, locations, lidar_rotation
                )
                future, future_mask = future_agent(
                    annotation, scene_token, index, tracks,
                    lidar_rotation, lidar_translation
                )
                agent_future[box_index] = future
                agent_masks[box_index] = future_mask
                names.append(instance_name[annotation["instance_token"]])
                indices.append(instance_index[annotation["instance_token"]])
            ego_future, ego_mask, ego_command = future_ego(
                frames, index, sample_data, calibrations, poses,
                lidar_rotation, lidar_translation
            )
            info.update(
                gt_boxes=boxes,
                gt_names=np.asarray(names),
                gt_velocity=velocity,
                num_lidar_pts=np.asarray([row["num_lidar_pts"] for row in frame_annotations], dtype=np.int64),
                num_radar_pts=np.asarray([row["num_radar_pts"] for row in frame_annotations], dtype=np.int64),
                valid_flag=np.ones(n_boxes, dtype=bool),
                instance_inds=np.asarray(indices, dtype=np.int64),
                gt_agent_fut_trajs=agent_future,
                gt_agent_fut_masks=agent_masks,
                gt_ego_fut_trajs=ego_future,
                gt_ego_fut_masks=ego_mask,
                gt_ego_fut_cmd=ego_command,
            )
            if n_boxes and (not np.isfinite(boxes).all() or (boxes[:, 3:6] <= 0).any()):
                raise ValueError(f"Invalid 3D boxes in {sample['token']}")
            for field in ("gt_velocity", "gt_agent_fut_trajs", "gt_ego_fut_trajs"):
                if not np.isfinite(info[field]).all():
                    raise ValueError(f"Nonfinite {field} in {sample['token']}")
            records[scene_split].append(info)
            counts[f"{scene_split}_boxes"] += n_boxes
            counts[f"{scene_split}_full_ego_future"] += bool(ego_mask.all())

    expected = {name: len(split[name]) * (81 if name == "train" else 17)
                for name in ("train", "val", "test")}
    if len(seen_tokens) != sum(expected.values()):
        raise ValueError("Some source frames were not used exactly once")
    if counts["train_full_ego_future"] != len(split["train"]) * 51:
        raise ValueError("Unexpected number of complete train planning futures")
    metadata = {
        "version": "v1.0-trainval",
        "source_dataset": source.name,
        "source_frame_hz": 10,
        "training_frame_hz": 2,
        "train_anchor_phases": [0, 1, 2, 3, 4],
        "val_anchor_phases": [0],
        "test_anchor_phases": [0],
        "phase_streams_per_train_scene": 5,
        "temporal_contract": "0.5 s within each phase; distinct scene tokens and empty first sweep",
        "camera_slots": CAMERA_SLOTS,
        "map_supervision": "absent",
        "can_bus": "absent; ego_status is zero fallback",
        "annotation_validity": "all source 3D boxes, original point counts preserved; use_valid_flag=True",
        "evaluation_scope": "generated Virtual RGB offline, not official nuScenes benchmark",
        "conversion_lineage": "GT Vehicle prepare_infos_fourcam_phase5.py; same camera/box/future math",
    }
    output.mkdir(parents=True, exist_ok=True)
    published = {}
    for name in ("train", "val", "test"):
        infos = sorted(records[name], key=lambda item: item["timestamp"])
        if len(infos) != expected[name]:
            raise ValueError(f"Unexpected {name} count: {len(infos)}")
        if any(a["timestamp"] >= b["timestamp"] for a, b in zip(infos, infos[1:])):
            raise ValueError(f"Nonmonotonic {name} training timestamps")
        path = output / f"gt_vehicle_infos_{name}.pkl"
        if path.exists():
            raise FileExistsError(path)
        pending = output / (path.name + ".pending")
        if pending.exists():
            raise FileExistsError(pending)
        with pending.open("xb") as handle:
            pickle.dump({"infos": infos, "metadata": metadata}, handle, protocol=4)
        pending.rename(path)
        published[name] = {"path": str(path), "count": len(infos),
                           "bytes": path.stat().st_size, "sha256": sha256(path)}

    source_hashes = {}
    for name in SOURCE_TABLES:
        path = source / "v1.0-trainval" / f"{name}.json"
        source_hashes[name] = sha256(path)
    receipt = {
        "status": "complete",
            "protocol": "virtual_rgb_2hz_5phase_train_4physical_4model_views",
        "source": str(source),
        "source_json_sha256": source_hashes,
        "derived_infos": published,
        "counts": dict(counts),
        "metadata": metadata,
    }
    receipt_path = output / "conversion_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-scenes", type=int)
    args = parser.parse_args()
    receipt = build_infos(args.source, args.output, args.expected_scenes)
    print(json.dumps({"status": receipt["status"],
                      "counts": {key: value["count"] for key, value in
                                 receipt["derived_infos"].items()}}))


if __name__ == "__main__":
    main()
