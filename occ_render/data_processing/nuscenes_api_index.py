#!/usr/bin/env python3
"""Build Exo2World cfg records directly from the official nuScenes API."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

DEFAULT_CAMERAS = ("CAM_FRONT", "CAM_RIGHT", "CAM_BACK", "CAM_LEFT")
TRAIN_EVAL_MODES = {"train", "trainval", "train_val"}


def parse_camera_names(value: str | Sequence[str] | None) -> tuple[str, ...]:
    if value is None:
        return DEFAULT_CAMERAS
    if isinstance(value, str):
        names = tuple(item.strip() for item in value.split(",") if item.strip())
    else:
        names = tuple(str(item).strip() for item in value if str(item).strip())
    if not names:
        raise ValueError("camera_names cannot be empty.")
    if len(set(names)) != len(names):
        raise ValueError(f"camera_names contains duplicates: {names}")
    return names


def resolve_camera_names(
    metadata: Sequence[dict[str, Any]],
    sample_idx: int,
    camera_names: str | Sequence[str] | None = None,
    num_camera_views: int | None = None,
) -> tuple[str, ...]:
    """Resolve one camera order and reject metadata/CLI/model mismatches."""

    configured_names = parse_camera_names(camera_names) if camera_names is not None else None
    metadata_names = None
    if 0 <= sample_idx < len(metadata):
        row = metadata[sample_idx]
        raw_names = row.get("camera_names") or row.get("cam_names")
        if raw_names is not None:
            metadata_names = parse_camera_names(raw_names)

    if (
        configured_names is not None
        and metadata_names is not None
        and configured_names != metadata_names
    ):
        raise ValueError(
            "Configured camera_names do not match metadata: "
            f"configured={configured_names}, metadata={metadata_names}"
        )

    resolved = configured_names or metadata_names or DEFAULT_CAMERAS
    if num_camera_views is not None and len(resolved) != int(num_camera_views):
        raise ValueError(
            "num_camera_views does not match camera_names: "
            f"num_camera_views={num_camera_views}, camera_names={resolved}"
        )
    return resolved


def build_rgb_path_list(
    cfg: dict[str, Any],
    dataset_path: str | Path,
    scene_start: int = 0,
    num_scenes: int | None = None,
    camera_names: str | Sequence[str] | None = None,
) -> list[dict[str, list[str]]]:
    """Resolve synchronized camera paths from an official API index."""

    dataset_path = Path(dataset_path)
    metadata_cameras = cfg.get("metadata", {}).get("camera_names")
    cameras = parse_camera_names(camera_names or metadata_cameras)
    scene_tokens = cfg["scene_tokens"][scene_start:]
    if num_scenes is not None:
        scene_tokens = scene_tokens[:num_scenes]
    info_by_token = {str(info["token"]): info for info in cfg["infos"]}

    paths: list[dict[str, list[str]]] = []
    for scene_index, tokens in enumerate(scene_tokens, start=scene_start):
        scene_paths = {camera: [] for camera in cameras}
        for token in tokens:
            info = info_by_token.get(str(token))
            if info is None:
                raise KeyError(f"Missing frame metadata for token={token} in scene_index={scene_index}")
            for camera in cameras:
                camera_info = info.get("cams", {}).get(camera)
                if camera_info is None:
                    raise KeyError(f"Missing camera={camera} for token={token} in scene_index={scene_index}")
                raw_path = Path(str(camera_info["data_path"]))
                resolved = raw_path if raw_path.is_absolute() else dataset_path / raw_path
                if not resolved.is_file():
                    raise FileNotFoundError(f"Camera frame does not exist: {resolved}")
                scene_paths[camera].append(str(resolved))
        paths.append(scene_paths)
    return paths


def _split_scene_names(dataset_path: Path, eval_mode: str | None) -> set[str] | None:
    if eval_mode is None:
        return None
    split_path = dataset_path / "v1.0-trainval" / "split.json"
    if not split_path.exists():
        return None
    with split_path.open("r", encoding="utf-8") as handle:
        split = json.load(handle)
    if not isinstance(split, dict):
        raise ValueError(f"Expected dict split metadata in {split_path}")

    mode = str(eval_mode).lower()
    if mode in TRAIN_EVAL_MODES:
        keys = ("train", "val")
    elif mode in split:
        keys = (mode,)
    else:
        raise KeyError(f"Unknown eval_mode={eval_mode!r}; available split keys={sorted(split)}")

    names: set[str] = set()
    for key in keys:
        values = split.get(key, [])
        if not isinstance(values, list):
            raise ValueError(f"Expected split[{key!r}] to be a list in {split_path}")
        names.update(str(value) for value in values)
    return names


def _sample_chain(nusc: Any, scene: dict[str, Any]) -> list[dict[str, Any]]:
    token = scene.get("first_sample_token")
    samples: list[dict[str, Any]] = []
    visited: set[str] = set()
    while token:
        token = str(token)
        if token in visited:
            raise RuntimeError(f"Loop detected in sample chain for scene={scene.get('name', scene.get('token'))}")
        visited.add(token)
        sample = nusc.get("sample", token)
        samples.append(sample)
        token = sample.get("next") or ""
    return samples


def _camera_info(nusc: Any, sample: dict[str, Any], cam_name: str) -> dict[str, Any]:
    sample_data_token = sample["data"][cam_name]
    sample_data = nusc.get("sample_data", sample_data_token)
    calibrated = nusc.get("calibrated_sensor", sample_data["calibrated_sensor_token"])
    ego_pose = nusc.get("ego_pose", sample_data["ego_pose_token"])
    return {
        "data_path": nusc.get_sample_data_path(sample_data_token),
        "sample_data_token": sample_data_token,
        "timestamp": sample_data.get("timestamp", sample.get("timestamp")),
        "sensor2ego_translation": calibrated["translation"],
        "sensor2ego_rotation": calibrated["rotation"],
        "ego2global_translation": ego_pose["translation"],
        "ego2global_rotation": ego_pose["rotation"],
        "camera_intrinsics": calibrated.get("camera_intrinsic", calibrated.get("camera_intrinsics")),
    }


def _reference_pose(
    nusc: Any,
    sample: dict[str, Any],
    ego_pose_channel: str,
) -> tuple[list[float], list[float], list[float], list[float]]:
    channel = ego_pose_channel if ego_pose_channel in sample.get("data", {}) else next(iter(sample["data"]))
    sample_data = nusc.get("sample_data", sample["data"][channel])
    calibrated = nusc.get("calibrated_sensor", sample_data["calibrated_sensor_token"])
    ego_pose = nusc.get("ego_pose", sample_data["ego_pose_token"])
    if channel == ego_pose_channel:
        lidar_translation = calibrated["translation"]
        lidar_rotation = calibrated["rotation"]
    else:
        lidar_translation = [0.0, 0.0, 0.0]
        lidar_rotation = [1.0, 0.0, 0.0, 0.0]
    return (
        list(ego_pose["translation"]),
        list(ego_pose["rotation"]),
        list(lidar_translation),
        list(lidar_rotation),
    )


def _build_item(
    nusc: Any,
    scene: dict[str, Any],
    sample: dict[str, Any],
    camera_names: tuple[str, ...],
    ego_pose_channel: str,
    allow_missing_cameras: bool,
) -> dict[str, Any] | None:
    missing = [name for name in camera_names if name not in sample.get("data", {})]
    if missing and not allow_missing_cameras:
        raise KeyError(f"Sample {sample.get('token')} is missing cameras: {missing}")
    cams = {
        name: _camera_info(nusc, sample, name)
        for name in camera_names
        if name in sample.get("data", {})
    }
    if not cams:
        return None

    ego_translation, ego_rotation, lidar_translation, lidar_rotation = _reference_pose(
        nusc,
        sample,
        ego_pose_channel,
    )
    return {
        "token": sample["token"],
        "timestamp": sample.get("timestamp"),
        "scene_token": scene["token"],
        "scene_name": scene.get("name", ""),
        "description": scene.get("description", ""),
        "cams": cams,
        "ego2global_translation": ego_translation,
        "ego2global_rotation": ego_rotation,
        "lidar2ego_translation": lidar_translation,
        "lidar2ego_rotation": lidar_rotation,
    }


def build_nuscenes_api_cfg(
    dataset_path: str | Path,
    version: str,
    camera_names: str | Sequence[str] | None = None,
    ego_pose_channel: str = "LIDAR_TOP",
    allow_missing_cameras: bool = False,
    eval_mode: str | None = None,
) -> dict[str, Any]:
    """Return a pkl-compatible cfg using official nuScenes runtime records."""

    try:
        from nuscenes.nuscenes import NuScenes
    except ImportError as exc:
        raise ImportError("nuscenes-devkit is required for --index_source=nuscenes.") from exc

    dataset_path = Path(dataset_path).resolve()
    nusc = NuScenes(version=version, dataroot=str(dataset_path), verbose=False)
    cameras = parse_camera_names(camera_names)
    allowed_scene_names = _split_scene_names(dataset_path, eval_mode)
    infos: list[dict[str, Any]] = []
    scene_tokens: list[list[str]] = []

    for scene in sorted(nusc.scene, key=lambda item: str(item.get("name", item.get("token", "")))):
        scene_name = str(scene.get("name", scene.get("token", "")))
        if allowed_scene_names is not None and scene_name not in allowed_scene_names:
            continue
        tokens_for_scene: list[str] = []
        for sample in _sample_chain(nusc, scene):
            item = _build_item(
                nusc=nusc,
                scene=scene,
                sample=sample,
                camera_names=cameras,
                ego_pose_channel=ego_pose_channel,
                allow_missing_cameras=allow_missing_cameras,
            )
            if item is None:
                continue
            infos.append(item)
            tokens_for_scene.append(str(item["token"]))
        if tokens_for_scene:
            scene_tokens.append(tokens_for_scene)

    return {
        "infos": infos,
        "scene_tokens": scene_tokens,
        "metadata": {
            "version": version,
            "camera_names": list(cameras),
            "num_scenes": len(scene_tokens),
            "num_samples": len(infos),
            "source": "nuscenes_api_index.py",
            "index_source": "nuscenes",
            "ego_pose_channel": ego_pose_channel,
            "eval_mode": eval_mode,
            "split_scene_count": len(allowed_scene_names) if allowed_scene_names is not None else None,
        },
    }
