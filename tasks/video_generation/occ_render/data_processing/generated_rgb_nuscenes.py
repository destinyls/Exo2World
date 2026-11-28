#!/usr/bin/env python3
"""Export generated four-camera videos as a no-clobber nuScenes dataset."""

from __future__ import annotations

import copy
import fcntl
import hashlib
import json
import os
import shutil
import zipfile
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from PIL import Image

try:
    from .virtual_rgb_payload import build_infos, copy_occ_payload, copy_verified, source_file, validate_payload
except ImportError:
    from virtual_rgb_payload import build_infos, copy_occ_payload, copy_verified, source_file, validate_payload

try:
    from occ_render.data_processing.refine_occ005.exo2world_geometry import (
        TARGET_IMAGE_HEIGHT,
        TARGET_IMAGE_WIDTH,
        image_preprocess_metadata,
        scale_intrinsic,
    )
except ModuleNotFoundError:
    from refine_occ005.exo2world_geometry import (  # type: ignore[no-redef]
        TARGET_IMAGE_HEIGHT,
        TARGET_IMAGE_WIDTH,
        image_preprocess_metadata,
        scale_intrinsic,
    )

CAMERA_NAMES = ("CAM_FRONT", "CAM_RIGHT", "CAM_BACK", "CAM_LEFT")
REQUIRED_TABLES = (
    "scene",
    "sample",
    "sample_data",
    "ego_pose",
    "calibrated_sensor",
    "sensor",
)
OPTIONAL_TABLES = (
    "sample_annotation",
    "instance",
    "category",
    "attribute",
    "visibility",
    "log",
    "map",
)


class VideoReader(Protocol):
    def __call__(self, path: Path) -> tuple[list[np.ndarray], float]: ...


@dataclass(frozen=True)
class ExportConfig:
    source_root: Path
    manifest_path: Path
    output_root: Path
    version: str = "v1.0-trainval"
    metadata_archive: Path | None = None
    non_camera_archive: Path | None = None
    camera_names: tuple[str, ...] = CAMERA_NAMES
    expected_frames: int = 81
    expected_fps: float = 10.0
    fps_tolerance: float = 0.25
    target_width: int = TARGET_IMAGE_WIDTH
    target_height: int = TARGET_IMAGE_HEIGHT
    jpeg_quality: int = 95
    copy_non_camera_data: bool = True
    devkit_check: bool = True
    copy_occ_data: bool = False
    rebuild_infos: bool = False
    resume: bool = False


@dataclass(frozen=True)
class GenerationEntry:
    scene_token: str
    scene_name: str
    videos: dict[str, Path]
    raw: dict[str, Any]
    frames: dict[str, list[Path]] | None = None


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    temporary.replace(path)


def _safe_relative_path(value: str) -> Path:
    path = Path(value)
    if not value or "\\" in value or not path.parts or path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Expected a safe relative dataset path, got {value!r}")
    return path


def _record_index(records: Sequence[Mapping[str, Any]], table_name: str) -> dict[str, Mapping[str, Any]]:
    index: dict[str, Mapping[str, Any]] = {}
    for record in records:
        token = str(record.get("token", ""))
        if not token:
            raise ValueError(f"{table_name}.json contains a record without token")
        if token in index:
            raise ValueError(f"{table_name}.json contains duplicate token={token}")
        index[token] = record
    return index


class MetadataSource:
    def __init__(self, root: Path, version: str, archive: Path | None = None) -> None:
        self.root = root.resolve()
        self.version = version
        self.archive = archive.resolve() if archive is not None else None
        self._members: dict[str, str] | None = None

    def _archive_members(self) -> dict[str, str]:
        if self.archive is None:
            return {}
        if self._members is None:
            with zipfile.ZipFile(self.archive) as handle:
                members: dict[str, str] = {}
                for name in handle.namelist():
                    normalized = name.lstrip("./")
                    if normalized in members:
                        raise ValueError(f"Duplicate archive member after normalization: {normalized}")
                    members[normalized] = name
                self._members = members
        return self._members

    def _find_member(self, relative: Path) -> str:
        key = relative.as_posix()
        candidates = [name for normalized, name in self._archive_members().items() if normalized == key]
        if not candidates:
            candidates = [
                name for normalized, name in self._archive_members().items() if normalized.endswith(f"/{key}")
            ]
        if len(candidates) != 1:
            raise FileNotFoundError(
                f"Expected one archive member ending in {key!r}, found {len(candidates)} in {self.archive}"
            )
        return candidates[0]

    def read_json(self, name: str, required: bool = True) -> Any | None:
        relative = Path(self.version) / f"{name}.json"
        direct = self.root / relative
        if direct.is_file():
            return _read_json(direct)
        if self.archive is not None:
            try:
                member = self._find_member(relative)
            except FileNotFoundError:
                if not required:
                    return None
                raise
            with zipfile.ZipFile(self.archive) as handle:
                return json.loads(handle.read(member).decode("utf-8"))
        if required:
            raise FileNotFoundError(f"Missing metadata table: {direct}")
        return None


def load_tables(source: MetadataSource) -> dict[str, Any]:
    tables: dict[str, Any] = {}
    for name in REQUIRED_TABLES:
        payload = source.read_json(name, required=True)
        if not isinstance(payload, list):
            raise ValueError(f"{name}.json must contain a list")
        tables[name] = payload
    for name in OPTIONAL_TABLES:
        payload = source.read_json(name, required=False)
        if payload is None:
            tables[name] = []
        elif not isinstance(payload, list):
            raise ValueError(f"{name}.json must contain a list")
        else:
            tables[name] = payload
    split = source.read_json("split", required=False)
    if split is not None:
        if not isinstance(split, dict):
            raise ValueError("split.json must contain an object")
        tables["split"] = split
    auxiliary = source.read_json("annotations", required=False)
    if auxiliary is not None:
        if not isinstance(auxiliary, dict) or "scene_infos" not in auxiliary:
            raise ValueError("Unknown auxiliary annotations.json schema")
        tables["annotations"] = auxiliary
    return tables


def load_generation_manifest(
    path: Path,
    scenes: Sequence[Mapping[str, Any]],
    camera_names: Sequence[str] = CAMERA_NAMES,
) -> list[GenerationEntry]:
    scene_by_token = _record_index(scenes, "scene")
    scene_by_name = {str(scene.get("name", "")): scene for scene in scenes if scene.get("name")}
    entries: list[GenerationEntry] = []
    seen_scenes: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            raw = json.loads(line)
            if not isinstance(raw, dict):
                raise ValueError(f"Manifest line {line_number} must contain an object")
            requested_token = str(raw.get("scene_token", ""))
            requested_name = str(raw.get("scene_name", ""))
            scene = scene_by_token.get(requested_token) if requested_token else scene_by_name.get(requested_name)
            if scene is None:
                raise KeyError(
                    f"Manifest line {line_number} does not resolve to a scene: "
                    f"scene_token={requested_token!r}, scene_name={requested_name!r}"
                )
            scene_token = str(scene["token"])
            scene_name = str(scene.get("name", ""))
            if requested_token and requested_name and requested_name != scene_name:
                raise ValueError(f"Manifest line {line_number} scene token/name disagree")
            if scene_token in seen_scenes:
                raise ValueError(f"Manifest contains duplicate scene_token={scene_token}")
            native = raw.get("rgb_storage") == "native_frames"
            videos = raw.get("videos", {}) if native else raw.get("videos")
            if not isinstance(videos, dict):
                raise ValueError(f"Manifest line {line_number} must contain a videos object")
            if not native and set(videos) != set(camera_names):
                raise ValueError(
                    f"Manifest line {line_number} cameras={sorted(videos)}, expected={sorted(camera_names)}"
                )
            resolved_videos: dict[str, Path] = {}
            for camera in videos:
                if camera not in camera_names:
                    raise ValueError("Unexpected preview camera")
                video_path = Path(str(videos[camera]))
                if not video_path.is_absolute():
                    video_path = path.parent / video_path
                video_path = video_path.resolve()
                if not video_path.is_file():
                    raise FileNotFoundError(f"Missing generated video for {scene_name}/{camera}: {video_path}")
                resolved_videos[camera] = video_path
            resolved_frames = None
            if native:
                if not isinstance(raw.get("frame_tokens"), list) or set(raw.get("sample_data_tokens", {})) != set(
                    camera_names
                ):
                    raise ValueError("Native frames require explicit sample and camera sample_data tokens")
                if set(raw.get("frames", {})) != set(camera_names) or set(raw.get("frames_sha256", {})) != set(
                    camera_names
                ):
                    raise ValueError("Native frames require all four camera lists and checksums")
                resolved_frames = {}
                for camera in camera_names:
                    values = raw["frames"][camera]
                    if not isinstance(values, list) or not values or len(values) != len(raw["frames_sha256"][camera]):
                        raise ValueError("Native frame/checksum lengths disagree")
                    if len(values) != len(raw["frame_tokens"]) or len(values) != len(raw["sample_data_tokens"][camera]):
                        raise ValueError("Native frame/token lengths disagree")
                    paths = [Path(value) if Path(value).is_absolute() else path.parent / value for value in values]
                    if any(not value.is_file() or value.suffix.lower() != ".jpg" for value in paths):
                        raise FileNotFoundError("Missing native JPEG frame")
                    if len({value.resolve() for value in paths}) != len(paths):
                        raise ValueError("Duplicate native frame path")
                    resolved_frames[camera] = [value.resolve() for value in paths]
            entries.append(
                GenerationEntry(
                    scene_token=scene_token,
                    scene_name=scene_name,
                    videos=resolved_videos,
                    raw=copy.deepcopy(raw),
                    frames=resolved_frames,
                )
            )
            seen_scenes.add(scene_token)
    if not entries:
        raise ValueError(f"Generation manifest is empty: {path}")
    return entries


def _sample_chain(scene: Mapping[str, Any], sample_by_token: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    token = str(scene.get("first_sample_token", ""))
    expected_last = str(scene.get("last_sample_token", ""))
    samples: list[dict[str, Any]] = []
    visited: set[str] = set()
    while token:
        if token in visited:
            raise ValueError(f"Cycle in sample chain for scene={scene.get('name', scene.get('token'))}")
        visited.add(token)
        sample = sample_by_token.get(token)
        if sample is None:
            raise KeyError(f"Missing sample token={token}")
        if sample["scene_token"] != scene["token"] or (sample.get("prev") or "") != (
            str(samples[-1]["token"]) if samples else ""
        ):
            raise ValueError("Sample scene membership or previous link disagrees")
        samples.append(copy.deepcopy(dict(sample)))
        token = str(sample.get("next", ""))
    if samples and expected_last and str(samples[-1]["token"]) != expected_last:
        raise ValueError(f"Scene {scene.get('name')} sample chain does not end at last_sample_token")
    if int(scene.get("nbr_samples", len(samples))) != len(samples):
        raise ValueError(f"Scene {scene.get('name')} nbr_samples disagrees with sample chain")
    return samples


def _filter_subset_tables(
    tables: Mapping[str, Any],
    entries: Sequence[GenerationEntry],
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    scene_by_token = _record_index(tables["scene"], "scene")
    sample_by_token = _record_index(tables["sample"], "sample")
    selected_scenes = [copy.deepcopy(dict(scene_by_token[entry.scene_token])) for entry in entries]
    chains = {entry.scene_token: _sample_chain(scene_by_token[entry.scene_token], sample_by_token) for entry in entries}
    selected_samples = [sample for entry in entries for sample in chains[entry.scene_token]]
    sample_tokens = {str(sample["token"]) for sample in selected_samples}

    selected_sample_data = [
        copy.deepcopy(record) for record in tables["sample_data"] if str(record.get("sample_token")) in sample_tokens
    ]
    selected_annotations = [
        copy.deepcopy(record)
        for record in tables.get("sample_annotation", [])
        if str(record.get("sample_token")) in sample_tokens
    ]

    calibrated_tokens = {str(record["calibrated_sensor_token"]) for record in selected_sample_data}
    pose_tokens = {str(record["ego_pose_token"]) for record in selected_sample_data}
    selected_calibrated = [
        copy.deepcopy(record) for record in tables["calibrated_sensor"] if str(record.get("token")) in calibrated_tokens
    ]
    sensor_tokens = {str(record["sensor_token"]) for record in selected_calibrated}
    instance_tokens = {str(record["instance_token"]) for record in selected_annotations}
    attribute_tokens = {str(token) for record in selected_annotations for token in record.get("attribute_tokens", [])}
    visibility_tokens = {
        str(record["visibility_token"])
        for record in selected_annotations
        if record.get("visibility_token") not in (None, "")
    }
    selected_instances = [
        copy.deepcopy(record) for record in tables.get("instance", []) if str(record.get("token")) in instance_tokens
    ]
    category_tokens = {str(record["category_token"]) for record in selected_instances}
    log_tokens = {str(scene["log_token"]) for scene in selected_scenes if scene.get("log_token")}

    selected_maps = []
    for record in tables.get("map", []):
        kept_logs = [str(token) for token in record.get("log_tokens", []) if str(token) in log_tokens]
        if kept_logs:
            updated = copy.deepcopy(record)
            updated["log_tokens"] = kept_logs
            selected_maps.append(updated)

    subset: dict[str, Any] = {
        "scene": selected_scenes,
        "sample": selected_samples,
        "sample_data": selected_sample_data,
        "ego_pose": [copy.deepcopy(record) for record in tables["ego_pose"] if str(record.get("token")) in pose_tokens],
        "calibrated_sensor": selected_calibrated,
        "sensor": [copy.deepcopy(record) for record in tables["sensor"] if str(record.get("token")) in sensor_tokens],
        "sample_annotation": selected_annotations,
        "instance": selected_instances,
        "category": [
            copy.deepcopy(record)
            for record in tables.get("category", [])
            if str(record.get("token")) in category_tokens
        ],
        "attribute": [
            copy.deepcopy(record)
            for record in tables.get("attribute", [])
            if str(record.get("token")) in attribute_tokens
        ],
        "visibility": [
            copy.deepcopy(record)
            for record in tables.get("visibility", [])
            if str(record.get("token")) in visibility_tokens
        ],
        "log": [copy.deepcopy(record) for record in tables.get("log", []) if str(record.get("token")) in log_tokens],
        "map": selected_maps,
    }

    split = tables.get("split")
    if isinstance(split, dict):
        selected_names = {str(scene.get("name", "")) for scene in selected_scenes}
        subset["split"] = {
            str(name): [str(scene_name) for scene_name in values if str(scene_name) in selected_names]
            for name, values in split.items()
            if isinstance(values, list)
        }
    if "annotations" in tables:
        names = {str(scene["name"]) for scene in selected_scenes}
        original = tables["annotations"]
        subset["annotations"] = {
            **{
                f"{split}_split": [name for name in original.get(f"{split}_split", []) if name in names]
                for split in ("train", "val", "test")
            },
            "scene_infos": {
                name: copy.deepcopy(value) for name, value in original["scene_infos"].items() if name in names
            },
        }

    _relink_instances(subset)
    return subset, chains


def _relink_instances(tables: dict[str, Any]) -> None:
    sample_timestamp = {str(record["token"]): int(record.get("timestamp", 0)) for record in tables["sample"]}
    annotations_by_instance: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for annotation in tables.get("sample_annotation", []):
        annotations_by_instance[str(annotation["instance_token"])].append(annotation)
    instance_by_token = {str(record["token"]): record for record in tables.get("instance", [])}
    for instance_token, instance_annotations in annotations_by_instance.items():
        instance_annotations.sort(key=lambda item: (sample_timestamp[str(item["sample_token"])], str(item["token"])))
        for index, annotation in enumerate(instance_annotations):
            annotation["prev"] = "" if index == 0 else str(instance_annotations[index - 1]["token"])
            annotation["next"] = (
                "" if index + 1 == len(instance_annotations) else str(instance_annotations[index + 1]["token"])
            )
        instance = instance_by_token.get(instance_token)
        if instance is None:
            raise KeyError(f"Missing instance record for token={instance_token}")
        instance["first_annotation_token"] = str(instance_annotations[0]["token"])
        instance["last_annotation_token"] = str(instance_annotations[-1]["token"])
        instance["nbr_annotations"] = len(instance_annotations)


def _camera_contract(
    tables: Mapping[str, Any],
) -> tuple[dict[str, str], dict[str, str]]:
    calibrated_by_token = _record_index(tables["calibrated_sensor"], "calibrated_sensor")
    sensor_by_token = _record_index(tables["sensor"], "sensor")
    channel_by_calibrated: dict[str, str] = {}
    modality_by_calibrated: dict[str, str] = {}
    for token, calibrated in calibrated_by_token.items():
        sensor = sensor_by_token[str(calibrated["sensor_token"])]
        channel_by_calibrated[token] = str(sensor["channel"])
        modality_by_calibrated[token] = str(sensor["modality"])
    return channel_by_calibrated, modality_by_calibrated


def read_video_opencv(path: Path) -> tuple[list[np.ndarray], float]:
    try:
        import cv2
    except ImportError as exc:
        raise ImportError("opencv-python is required to decode generated videos") from exc
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frames: list[np.ndarray] = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    capture.release()
    return frames, fps


def _write_jpeg(path: Path, frame_rgb: np.ndarray, quality: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(frame_rgb).save(path, format="JPEG", quality=quality, subsampling=0)


def _write_generated_images(
    staging_root: Path,
    tables: dict[str, Any],
    chains: Mapping[str, Sequence[Mapping[str, Any]]],
    entries: Sequence[GenerationEntry],
    config: ExportConfig,
    video_reader: VideoReader,
    image_writer: Callable[[Path, np.ndarray, int], None],
) -> dict[str, Any]:
    channel_by_calibrated, modality_by_calibrated = _camera_contract(tables)
    sample_data_by_sample: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for record in tables["sample_data"]:
        calibrated_token = str(record["calibrated_sensor_token"])
        if modality_by_calibrated[calibrated_token] == "camera":
            channel = channel_by_calibrated[calibrated_token]
            sample_data_by_sample[str(record["sample_token"])][channel] = record

    video_receipts: list[dict[str, Any]] = []
    generated_count = 0
    checksum_path = staging_root / "generated_images.sha256"
    with checksum_path.open("w", encoding="utf-8") as checksum_handle:
        for entry in entries:
            samples = chains[entry.scene_token]
            if len(samples) != config.expected_frames:
                raise ValueError(
                    f"Scene {entry.scene_name} has {len(samples)} samples, expected {config.expected_frames}"
                )
            for camera in config.camera_names:
                native = entry.frames is not None
                if native:
                    if entry.raw.get("frame_tokens") != [sample["token"] for sample in samples]:
                        raise ValueError("Native RGB frame tokens disagree with the source sample chain")
                    paths = entry.frames[camera]
                    frames, fps = paths, float(entry.raw["fps"])
                else:
                    frames, fps = video_reader(entry.videos[camera])
                if len(frames) != len(samples):
                    raise ValueError(
                        f"{entry.scene_name}/{camera} decoded {len(frames)} frames, expected {len(samples)}"
                    )
                if not np.isfinite(fps) or abs(fps - config.expected_fps) > config.fps_tolerance:
                    raise ValueError(
                        f"{entry.scene_name}/{camera} fps={fps:g}, expected {config.expected_fps:g} "
                        f"within tolerance {config.fps_tolerance:g}"
                    )
                camera_receipt = staging_root / "rgb_receipts" / entry.scene_token / f"{camera}.json"
                image_records = []
                for frame_index, (sample, frame) in enumerate(zip(samples, frames, strict=True)):
                    if native:
                        if _sha256(frame) != entry.raw["frames_sha256"][camera][frame_index]:
                            raise ValueError("Native RGB input checksum mismatch")
                        with Image.open(frame) as image:
                            image.load()
                            if image.format != "JPEG" or image.mode != "RGB":
                                raise ValueError("Native frames must be RGB JPEGs")
                            shape = (image.height, image.width)
                    else:
                        shape = frame.shape[:2]
                    if shape != (config.target_height, config.target_width):
                        raise ValueError(
                            f"{entry.scene_name}/{camera} frame {frame_index} shape={shape}, "
                            f"expected={(config.target_height, config.target_width)}"
                        )
                    sample_data = sample_data_by_sample[str(sample["token"])].get(camera)
                    if sample_data is None:
                        raise KeyError(f"Sample {sample['token']} has no camera sample_data for {camera}")
                    relative = Path("samples") / camera / f"{sample_data['token']}.jpg"
                    output_path = staging_root / relative
                    if native:
                        if entry.raw.get("sample_data_tokens", {}).get(camera, [])[frame_index] != sample_data["token"]:
                            raise ValueError("Native frame sample_data token mapping disagrees")
                        output_path.parent.mkdir(parents=True, exist_ok=True)
                        expected = entry.raw["frames_sha256"][camera][frame_index]
                        if not output_path.is_file() or _sha256(output_path) != expected:
                            shutil.copyfile(frame, output_path)
                    else:
                        image_writer(output_path, frame, config.jpeg_quality)
                    output_digest = _sha256(output_path)
                    checksum_handle.write(f"{output_digest}  {relative.as_posix()}\n")
                    image_records.append({"path": relative.as_posix(), "sha256": output_digest})
                    generated_count += 1
                    sample_data["filename"] = relative.as_posix()
                    sample_data["fileformat"] = "jpg"
                    sample_data["width"] = config.target_width
                    sample_data["height"] = config.target_height
                _write_json(camera_receipt, {"camera": camera, "images": image_records})
                video_receipts.append(
                    {
                        "scene_token": entry.scene_token,
                        "scene_name": entry.scene_name,
                        "camera": camera,
                        "rgb_storage": "native_frames" if native else "video",
                        **(
                            {"video": str(entry.videos[camera]), "video_sha256": _sha256(entry.videos[camera])}
                            if not native
                            else {}
                        ),
                        "decoded_frames": len(frames),
                        "fps": fps,
                    }
                )
    return {
        "videos": video_receipts,
        "generated_image_checksum_manifest": checksum_path.name,
        "generated_image_checksum_count": generated_count,
    }


def _scale_camera_intrinsics(tables: dict[str, Any], config: ExportConfig) -> None:
    channel_by_calibrated, modality_by_calibrated = _camera_contract(tables)
    used_camera_calibrated = {
        str(record["calibrated_sensor_token"])
        for record in tables["sample_data"]
        if modality_by_calibrated[str(record["calibrated_sensor_token"])] == "camera"
    }
    for calibrated in tables["calibrated_sensor"]:
        token = str(calibrated["token"])
        if token not in used_camera_calibrated:
            continue
        channel = channel_by_calibrated[token]
        if channel not in config.camera_names:
            raise ValueError(f"Unexpected camera channel in selected metadata: {channel}")
        intrinsic = calibrated.get("camera_intrinsic")
        if not isinstance(intrinsic, list) or len(intrinsic) != 3:
            raise ValueError(f"Camera calibration {token} has invalid camera_intrinsic")
        calibrated["camera_intrinsic"] = scale_intrinsic(
            intrinsic,
            target_width=config.target_width,
            target_height=config.target_height,
        ).tolist()


def _copy_file_from_source_or_archive(
    relative: Path,
    source_root: Path,
    archive: zipfile.ZipFile | None,
    archive_members: Mapping[str, str],
    destination_root: Path,
) -> None:
    relative = _safe_relative_path(relative.as_posix())
    source = source_root / relative
    destination = destination_root / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.is_file():
        shutil.copy2(source, destination)
        return
    if archive is None:
        raise FileNotFoundError(f"Missing referenced non-camera file: {source}")
    normalized = relative.as_posix()
    candidate_keys = [normalized]
    if len(relative.parts) > 1:
        candidate_keys.append(Path(*relative.parts[1:]).as_posix())
    exact_matches = {archive_members[key] for key in candidate_keys if key in archive_members}
    if len(exact_matches) > 1:
        raise FileNotFoundError(
            f"Ambiguous archive members for {normalized}: {sorted(exact_matches)} in {archive.filename}"
        )
    member = next(iter(exact_matches), None)
    if member is None:
        matches = {
            name
            for key, name in archive_members.items()
            if any(key.endswith(f"/{candidate}") for candidate in candidate_keys)
        }
        if len(matches) != 1:
            raise FileNotFoundError(
                f"Expected one archive member for {normalized}, found {len(matches)} in {archive.filename}"
            )
        member = next(iter(matches))
    with archive.open(member) as source_handle, destination.open("wb") as destination_handle:
        shutil.copyfileobj(source_handle, destination_handle, length=1024 * 1024)


def _copy_non_camera_data(staging_root: Path, tables: Mapping[str, Any], config: ExportConfig) -> int:
    _channel_by_calibrated, modality_by_calibrated = _camera_contract(tables)
    copied = 0
    archive = zipfile.ZipFile(config.non_camera_archive) if config.non_camera_archive else None
    try:
        archive_members = {name.lstrip("./"): name for name in archive.namelist()} if archive is not None else {}
        for record in tables["sample_data"]:
            calibrated_token = str(record["calibrated_sensor_token"])
            if modality_by_calibrated[calibrated_token] == "camera":
                continue
            relative = _safe_relative_path(str(record["filename"]))
            if archive is None:
                copy_verified(source_file(config.source_root, relative.as_posix()), staging_root / relative)
                copied += 1
                continue
            _copy_file_from_source_or_archive(
                relative=relative,
                source_root=config.source_root,
                archive=archive,
                archive_members=archive_members,
                destination_root=staging_root,
            )
            copied += 1
    finally:
        if archive is not None:
            archive.close()
    return copied


def _write_tables(root: Path, version: str, tables: Mapping[str, Any]) -> None:
    version_root = root / version
    for name in (*REQUIRED_TABLES, *OPTIONAL_TABLES):
        _write_json(version_root / f"{name}.json", tables.get(name, []))
    if "split" in tables:
        _write_json(version_root / "split.json", tables["split"])
    if "annotations" in tables:
        _write_json(version_root / "annotations.json", tables["annotations"])


def _check_links(records: Sequence[Mapping[str, Any]], table_name: str) -> None:
    tokens = set(_record_index(records, table_name))
    for record in records:
        for key in ("prev", "next"):
            linked = str(record.get(key, ""))
            if linked and linked not in tokens:
                raise ValueError(f"{table_name} token={record['token']} has missing {key}={linked}")


def validate_generated_rgb_dataset(
    dataset_root: Path,
    version: str = "v1.0-trainval",
    camera_names: Sequence[str] = CAMERA_NAMES,
    expected_frames: int = 81,
    target_width: int = TARGET_IMAGE_WIDTH,
    target_height: int = TARGET_IMAGE_HEIGHT,
    require_non_camera_data: bool = True,
    devkit_check: bool = True,
) -> dict[str, Any]:
    source = MetadataSource(dataset_root, version)
    tables = load_tables(source)
    for name in (*REQUIRED_TABLES, *OPTIONAL_TABLES):
        _record_index(tables.get(name, []), name)
    _check_links(tables["sample"], "sample")
    _check_links(tables["sample_data"], "sample_data")
    _check_links(tables.get("sample_annotation", []), "sample_annotation")

    sample_by_token = _record_index(tables["sample"], "sample")
    pose_tokens = set(_record_index(tables["ego_pose"], "ego_pose"))
    scene_tokens = set(_record_index(tables["scene"], "scene"))
    if any(row["scene_token"] not in scene_tokens for row in tables["sample"]):
        raise ValueError("Sample references an unknown scene")
    checksum_path = dataset_root / "generated_images.sha256"
    if not checksum_path.is_file():
        raise FileNotFoundError(f"Missing generated image checksum manifest: {checksum_path}")
    expected_image_hashes: dict[str, str] = {}
    with checksum_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            digest, separator, raw_path = line.rstrip("\n").partition("  ")
            if not separator or len(digest) != 64:
                raise ValueError(f"Invalid checksum manifest line {line_number}: {line.rstrip()!r}")
            relative = _safe_relative_path(raw_path).as_posix()
            if relative in expected_image_hashes:
                raise ValueError(f"Duplicate checksum path: {relative}")
            expected_image_hashes[relative] = digest
    channel_by_calibrated, modality_by_calibrated = _camera_contract(tables)
    calibrated_by_token = _record_index(tables["calibrated_sensor"], "calibrated_sensor")
    for token, modality in modality_by_calibrated.items():
        if modality != "camera":
            continue
        intrinsic = np.asarray(calibrated_by_token[token].get("camera_intrinsic"), dtype=np.float64)
        if intrinsic.shape != (3, 3) or not np.isfinite(intrinsic).all():
            raise ValueError(f"Camera calibration {token} has an invalid 3x3 camera_intrinsic")
    sample_data_by_sample: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    image_count = 0
    non_camera_count = 0
    for record in tables["sample_data"]:
        if record["sample_token"] not in sample_by_token or record["ego_pose_token"] not in pose_tokens:
            raise ValueError("sample_data references an unknown sample/pose")
        if record["timestamp"] != sample_by_token[record["sample_token"]]["timestamp"]:
            raise ValueError("sample_data timestamps disagree with samples")
        relative = _safe_relative_path(str(record["filename"]))
        path = dataset_root / relative
        calibrated_token = str(record["calibrated_sensor_token"])
        modality = modality_by_calibrated[calibrated_token]
        channel = channel_by_calibrated[calibrated_token]
        sample_bucket = sample_data_by_sample[str(record["sample_token"])]
        if channel in sample_bucket:
            raise ValueError(f"Duplicate sample_data channel={channel} for sample={record['sample_token']}")
        sample_bucket[channel] = record
        if modality == "camera":
            if channel not in camera_names:
                raise ValueError(f"Unexpected camera channel in exported metadata: {channel}")
            if "_virtual_blank" in relative.parts:
                raise ValueError(f"Camera sample_data still references a blank image: {relative}")
            if not path.is_file():
                raise FileNotFoundError(f"Missing generated image: {path}")
            expected_digest = expected_image_hashes.get(relative.as_posix())
            if expected_digest is None:
                raise ValueError(f"Generated image is absent from checksum manifest: {relative}")
            actual_digest = _sha256(path)
            if actual_digest != expected_digest:
                raise ValueError(f"Generated image checksum mismatch: {relative}")
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                if image.size != (target_width, target_height):
                    raise ValueError(f"Unexpected image size for {path}: {image.size}")
            if (int(record.get("width", 0)), int(record.get("height", 0))) != (
                target_width,
                target_height,
            ):
                raise ValueError(f"sample_data dimensions disagree for token={record['token']}")
            image_count += 1
        else:
            if require_non_camera_data and not path.is_file():
                raise FileNotFoundError(f"Missing non-camera sample_data file: {path}")
            non_camera_count += 1

    scene_receipts = []
    covered = set()
    for scene in tables["scene"]:
        samples = _sample_chain(scene, sample_by_token)
        if len(samples) != expected_frames:
            raise ValueError(f"Scene {scene.get('name')} has {len(samples)} frames, expected {expected_frames}")
        if any(b["timestamp"] - a["timestamp"] != 100000 for a, b in zip(samples, samples[1:])):
            raise ValueError("Expected exact 10 Hz scene timestamps")
        covered.update(row["token"] for row in samples)
        for sample in samples:
            available = sample_data_by_sample[str(sample["token"])]
            missing = [camera for camera in camera_names if camera not in available]
            if missing:
                raise ValueError(f"Sample {sample['token']} is missing generated cameras: {missing}")
        scene_receipts.append(
            {"scene_token": scene["token"], "scene_name": scene.get("name", ""), "frames": len(samples)}
        )
    if covered != set(sample_by_token):
        raise ValueError("Scene chains do not cover all samples")

    split = tables.get("split")
    if isinstance(split, dict):
        selected_names = {str(scene.get("name", "")) for scene in tables["scene"]}
        memberships = defaultdict(int)
        for values in split.values():
            if isinstance(values, list):
                for name in values:
                    memberships[str(name)] += 1
        listed_names = {str(name) for values in split.values() if isinstance(values, list) for name in values}
        if listed_names != selected_names:
            raise ValueError(
                f"split.json scene set disagrees with scene.json: missing={selected_names - listed_names}, "
                f"extra={listed_names - selected_names}"
            )
        duplicate_memberships = sorted(name for name, count in memberships.items() if count != 1)
        if duplicate_memberships:
            raise ValueError(f"split.json scenes must appear exactly once: {duplicate_memberships}")

    if len(expected_image_hashes) != image_count:
        raise ValueError(
            f"Checksum manifest contains {len(expected_image_hashes)} images, but metadata contains {image_count}"
        )

    devkit_status: str | bool = "skipped"
    if devkit_check:
        try:
            from nuscenes.nuscenes import NuScenes
        except ImportError as exc:
            raise ImportError("nuscenes-devkit is required unless --skip-devkit-check is used") from exc
        nusc = NuScenes(version=version, dataroot=str(dataset_root), verbose=False)
        if len(nusc.scene) != len(tables["scene"]):
            raise ValueError("nuScenes devkit scene count disagrees with exported metadata")
        devkit_status = True

    payload_receipt = {}
    if (dataset_root / "occ_payload_receipt.json").is_file():
        payload_receipt = validate_payload(dataset_root, tables, tuple(camera_names), target_width, target_height)
    files_manifest = dataset_root / "files.sha256"
    if files_manifest.is_file():
        for line in files_manifest.read_text().splitlines():
            expected, separator, relative = line.partition("  ")
            if not separator or len(expected) != 64 or _sha256(source_file(dataset_root, relative)) != expected:
                raise ValueError("Published dataset checksum mismatch")
    return {
        "status": "complete",
        "validated_at": _utc_now(),
        "dataset_root": str(dataset_root.resolve()),
        "version": version,
        "camera_names": list(camera_names),
        "scene_count": len(tables["scene"]),
        "sample_count": len(tables["sample"]),
        "generated_image_count": image_count,
        "verified_generated_image_checksums": len(expected_image_hashes),
        "non_camera_sample_data_count": non_camera_count,
        "expected_generated_image_count": len(tables["scene"]) * expected_frames * len(camera_names),
        "devkit_check": devkit_status,
        "scenes": scene_receipts,
        **payload_receipt,
    }


def _normalized_manifest_entry(entry: GenerationEntry) -> dict[str, Any]:
    normalized = copy.deepcopy(entry.raw)
    normalized["scene_token"] = entry.scene_token
    normalized["scene_name"] = entry.scene_name
    normalized["videos"] = {camera: str(path) for camera, path in entry.videos.items()}
    if entry.frames is not None:
        normalized["frames"] = {camera: [str(path) for path in paths] for camera, paths in entry.frames.items()}
    return normalized


def _export_generated_rgb_dataset(
    config: ExportConfig,
    video_reader: VideoReader = read_video_opencv,
    image_writer: Callable[[Path, np.ndarray, int], None] = _write_jpeg,
) -> dict[str, Any]:
    config = ExportConfig(
        **{
            **asdict(config),
            "source_root": config.source_root.resolve(),
            "manifest_path": config.manifest_path.resolve(),
            "output_root": config.output_root.resolve(),
            "metadata_archive": config.metadata_archive.resolve() if config.metadata_archive else None,
            "non_camera_archive": config.non_camera_archive.resolve() if config.non_camera_archive else None,
        }
    )
    if config.output_root.exists():
        raise FileExistsError(f"Refusing to overwrite existing output dataset: {config.output_root}")
    if not 1 <= config.jpeg_quality <= 100:
        raise ValueError("jpeg_quality must be in [1, 100]")
    if config.output_root == config.source_root or config.source_root in config.output_root.parents:
        raise ValueError("Output must be outside the read-only source")
    if config.copy_occ_data != config.rebuild_infos or (config.copy_occ_data and not config.copy_non_camera_data):
        raise ValueError("Full Virtual export requires OCC, rebuilt infos and LiDAR together")

    source = MetadataSource(config.source_root, config.version, config.metadata_archive)
    tables = load_tables(source)
    entries = load_generation_manifest(config.manifest_path, tables["scene"], config.camera_names)
    subset, chains = _filter_subset_tables(tables, entries)
    for entry in entries:
        if len(chains[entry.scene_token]) != config.expected_frames:
            raise ValueError(
                f"Scene {entry.scene_name} has {len(chains[entry.scene_token])} samples, "
                f"expected {config.expected_frames}"
            )

    config.output_root.parent.mkdir(parents=True, exist_ok=True)
    fingerprint = {
        "config": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in asdict(config).items()
            if key != "resume"
        },
        "manifest_sha256": _sha256(config.manifest_path),
        "metadata_sha256": hashlib.sha256(json.dumps(tables, sort_keys=True).encode()).hexdigest(),
    }
    fingerprint = json.loads(json.dumps(fingerprint))
    staging_root = config.output_root.parent / f".{config.output_root.name}.staging-resumable"
    if staging_root.exists():
        if not config.resume or _read_json(staging_root / "export_inputs.json") != fingerprint:
            raise ValueError("Existing staging requires --resume with identical inputs")
    else:
        staging_root.mkdir()
        _write_json(staging_root / "export_inputs.json", fingerprint)
    try:
        _write_json(
            staging_root / "source_camera_calibrations.json",
            {row["token"]: row for row in subset["calibrated_sensor"] if row.get("camera_intrinsic")},
        )
        _scale_camera_intrinsics(subset, config)
        video_receipt = _write_generated_images(
            staging_root,
            subset,
            chains,
            entries,
            config,
            video_reader,
            image_writer,
        )
        copied_non_camera = 0
        if config.copy_non_camera_data:
            copied_non_camera = _copy_non_camera_data(staging_root, subset, config)
        _write_tables(staging_root, config.version, subset)
        payload_receipt = {}
        if config.copy_occ_data:
            payload_receipt = copy_occ_payload(config.source_root, staging_root, subset)
            payload_receipt["infos_counts"] = build_infos(
                staging_root,
                subset,
                config.camera_names,
                config.target_width,
                config.target_height,
                config.expected_fps,
            )
        for entry in entries:
            if "condition_files" in entry.raw:
                for row in entry.raw["condition_files"]:
                    relative = _safe_relative_path(row["path"])
                    copy_verified(
                        source_file(Path(entry.raw["condition_dir"]), relative.as_posix()),
                        staging_root / "conditions" / entry.scene_name / relative,
                        row["sha256"],
                    )

        normalized_manifest = [_normalized_manifest_entry(entry) for entry in entries]
        manifest_out = staging_root / "generation_manifest.jsonl"
        with manifest_out.open("w", encoding="utf-8") as handle:
            for record in normalized_manifest:
                handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        provenance = {
            "format": "exo2world-generated-rgb-nuscenes-v1",
            "created_at": _utc_now(),
            "source_dataset": str(config.source_root),
            "source_version": config.version,
            "source_manifest": str(config.manifest_path),
            "source_manifest_sha256": _sha256(config.manifest_path),
            "camera_names": list(config.camera_names),
            "expected_frames": config.expected_frames,
            "expected_fps": config.expected_fps,
            "image_preprocess": image_preprocess_metadata(config.target_width, config.target_height),
            "jpeg_quality": config.jpeg_quality,
            "copy_non_camera_data": config.copy_non_camera_data,
            "copy_occ_data": config.copy_occ_data,
            "copied_non_camera_files": copied_non_camera,
            "label_conditioned_rgb": True,
            "evaluation_warning": (
                "Generated RGB is conditioned on occupancy and 3D box labels; do not use it as an independent "
                "real-data benchmark."
            ),
            **video_receipt,
            **payload_receipt,
        }
        _write_json(staging_root / "provenance.json", provenance)

        receipt = validate_generated_rgb_dataset(
            staging_root,
            version=config.version,
            camera_names=config.camera_names,
            expected_frames=config.expected_frames,
            target_width=config.target_width,
            target_height=config.target_height,
            require_non_camera_data=config.copy_non_camera_data,
            devkit_check=config.devkit_check,
        )
        receipt["dataset_root"] = str(config.output_root)
        if (
            hashlib.sha256(json.dumps(load_tables(source), sort_keys=True).encode()).hexdigest()
            != fingerprint["metadata_sha256"]
        ):
            raise ValueError("Source metadata changed during export")
        if (staging_root / "FAILED.json").exists():
            (staging_root / "FAILED.json").unlink()
        _write_json(
            staging_root / "dataset_manifest.json",
            {
                "format": "virtual-nuscenes-generated-rgb-v1",
                "status": "complete",
                "scene_count": receipt["scene_count"],
                "sample_count": receipt["sample_count"],
                "width": config.target_width,
                "height": config.target_height,
                "fps": config.expected_fps,
                "camera_names": list(config.camera_names),
                "gt_rgb_available": False,
                "primary_occ": "gts",
                "primary_voxel_size_m": 0.1,
                "auxiliary_occ": "gts_0.2",
                "label_conditioned_rgb": True,
            },
        )
        _write_json(staging_root / "validation_receipt.json", receipt)
        known_hashes = {}
        if config.copy_occ_data:
            known_hashes.update(
                {row["path"]: row["sha256"] for row in _read_json(staging_root / "occ_payload_receipt.json")["files"]}
            )
        for line in (staging_root / "generated_images.sha256").read_text().splitlines():
            expected, _, relative = line.partition("  ")
            known_hashes[relative] = expected
        with (staging_root / "files.sha256").open("w") as handle:
            for path in sorted(staging_root.rglob("*")):
                if not path.is_file() or path.name in ("files.sha256", "validation_receipt.json"):
                    continue
                relative = path.relative_to(staging_root).as_posix()
                handle.write(f"{known_hashes.get(relative) or _sha256(path)}  {relative}\n")
        os.replace(staging_root, config.output_root)
        return receipt
    except Exception:
        failure = {
            "status": "failed",
            "failed_at": _utc_now(),
            "intended_output": str(config.output_root),
            "staging_root": str(staging_root),
        }
        _write_json(staging_root / "FAILED.json", failure)
        raise


@contextmanager
def export_lock(output_root: Path):
    output_root.parent.mkdir(parents=True, exist_ok=True)
    with (output_root.parent / f".{output_root.name}.lock").open("a+") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("An exporter already owns this output") from exc
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def export_generated_rgb_dataset(
    config: ExportConfig,
    video_reader: VideoReader = read_video_opencv,
    image_writer: Callable[[Path, np.ndarray, int], None] = _write_jpeg,
) -> dict[str, Any]:
    with export_lock(config.output_root.resolve()):
        return _export_generated_rgb_dataset(config, video_reader, image_writer)
