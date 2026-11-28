"""Publish real GT RGB at the same cover/crop geometry as Virtual RGB."""
from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .generated_rgb_nuscenes import (
    CAMERA_NAMES, GenerationEntry, MetadataSource, OPTIONAL_TABLES, REQUIRED_TABLES,
    _camera_contract, _check_links, _filter_subset_tables, _record_index, _sample_chain,
    _write_tables, export_lock, load_tables,
)
from .native_rgb_frames import sha256, write_json
from .refine_occ005.exo2world_geometry import (
    image_preprocess_metadata, preprocess_frame, scale_intrinsic,
)
from .virtual_rgb_payload import (
    PrimitiveUnpickler, build_infos, copy_occ_payload, copy_verified, source_file, validate_payload,
)

WIDTH, HEIGHT = 1280, 704
VERSION = "v1.0-trainval"
GT_METADATA = {"camera_mode": "gt_rgb_resized", "rgb_source": "gt",
               "gt_rgb_available": True, "camera_photometric_valid": True}


@dataclass(frozen=True)
class GtExportConfig:
    source_root: Path
    output_root: Path
    scene_names: tuple[str, ...] = ()
    expected_frames: int = 81
    jpeg_quality: int = 95
    workers: int = 8
    resume: bool = False
    devkit_check: bool = True


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def check_roots(source: Path, output: Path) -> tuple[Path, Path]:
    source, output = source.resolve(strict=True), output.resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("GT output must be independent and outside the source dataset")
    return source, output


def metadata_hashes(source: Path) -> dict[str, str]:
    return {path.name: sha256(path) for path in sorted((source / VERSION).glob("*.json"))}


def reject_stale_pixel_fields(value: Any) -> None:
    # These derived fields cannot be safely retained without knowing their schema.
    unsupported = {"bboxes2d", "centers2d", "lidar2img", "cam2img", "img_shape", "ori_shape", "pad_shape"}
    if isinstance(value, dict):
        if unsupported.intersection(value):
            raise ValueError(f"Unsupported source pixel fields: {sorted(unsupported.intersection(value))}")
        for item in value.values():
            reject_stale_pixel_fields(item)
    elif isinstance(value, list):
        for item in value:
            reject_stale_pixel_fields(item)


def prepare_tables(tables: dict, config: GtExportConfig) -> tuple[dict, dict, dict]:
    names = {row["name"] for row in tables["scene"]}
    if len(names) != len(tables["scene"]) or len(config.scene_names) != len(set(config.scene_names)):
        raise ValueError("Duplicate scene names")
    if set(config.scene_names) - names:
        raise ValueError(f"Unknown GT scenes: {set(config.scene_names) - names}")
    if config.scene_names:
        entries = [GenerationEntry(row["token"], row["name"], {}, {}) for row in tables["scene"]
                   if row["name"] in config.scene_names]
        subset, chains = _filter_subset_tables(tables, entries)
    else:
        subset = copy.deepcopy(tables)
        samples = _record_index(subset["sample"], "sample")
        chains = {row["token"]: _sample_chain(row, samples) for row in subset["scene"]}
    for name in (*REQUIRED_TABLES, *OPTIONAL_TABLES):
        _record_index(subset[name], name)
    for scene in subset["scene"]:
        if not scene["token"] or any(c in scene["token"] for c in "/\\") or scene["token"] in (".", ".."):
            raise ValueError("Unsafe scene token")
    for chain in chains.values():
        if len(chain) != config.expected_frames:
            raise ValueError("GT scene has an unexpected number of frames")
        if any(b["timestamp"] - a["timestamp"] != 100000 for a, b in zip(chain, chain[1:])):
            raise ValueError("GT scene must have exact 10 Hz timestamps")
    if {s["token"] for chain in chains.values() for s in chain} != {s["token"] for s in subset["sample"]}:
        raise ValueError("Scene chains do not cover all samples")
    split = subset.get("split", {})
    memberships = [name for key in ("train", "val", "test") for name in split.get(key, [])]
    if len(memberships) != len(set(memberships)) or set(memberships) != {s["name"] for s in subset["scene"]}:
        raise ValueError("Train/val/test split coverage is invalid")
    reject_stale_pixel_fields(subset.get("annotations", {}))
    channels, modalities = _camera_contract(subset)
    samples = {row["token"]: row for row in subset["sample"]}
    seen: dict[str, set[str]] = {}
    anchors = {}
    original_images = {}
    for row in subset["sample_data"]:
        channel = channels[row["calibrated_sensor_token"]]
        bucket = seen.setdefault(row["sample_token"], set())
        if channel in bucket or not row.get("is_key_frame") or row["timestamp"] != samples[row["sample_token"]]["timestamp"]:
            raise ValueError("Expected synchronized, keyframe-only sample_data")
        bucket.add(channel)
        if modalities[row["calibrated_sensor_token"]] == "camera":
            if channel not in CAMERA_NAMES or (row["width"], row["height"]) != (1920, 1080):
                raise ValueError("Expected native 1920x1080 four-camera GT; refusing a second transform")
            original_images[row["token"]] = row["filename"]
            relative = f"samples/{channel}/{row['token']}.jpg"
            if Path(relative).name != f"{row['token']}.jpg" or "/" in row["token"] or "\\" in row["token"]:
                raise ValueError("Unsafe sample_data token")
            row.update(filename=relative, width=WIDTH, height=HEIGHT, fileformat="jpeg")
    if set(seen) != set(samples) or any(value != {*CAMERA_NAMES, "LIDAR_TOP"} for value in seen.values()):
        raise ValueError("Each GT sample must have exactly four cameras and LIDAR_TOP")
    for row in subset["calibrated_sensor"]:
        if modalities[row["token"]] != "camera":
            continue
        k = np.asarray(row["camera_intrinsic"], dtype=np.float64)
        if k.shape != (3, 3) or not np.isfinite(k).all() or not np.allclose(k[2], [0, 0, 1]):
            raise ValueError("Invalid camera intrinsic")
        anchors[row["token"]] = copy.deepcopy(row)
        row["camera_intrinsic"] = scale_intrinsic(k).tolist()
    return subset, original_images, anchors


def convert_image(source: Path, stage: Path, row: dict, original: str, quality: int,
                  previous: dict | None = None) -> dict:
    path = source_file(source, original)
    before = path.stat()
    source_hash = sha256(path)
    target = stage / row["filename"]
    if previous and previous.get("source_sha256") == source_hash and previous.get("path") == row["filename"]:
        if target.is_file() and not target.is_symlink() and target.stat().st_nlink == 1 and sha256(target) == previous["sha256"]:
            return previous
    frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if frame is None or frame.shape != (1080, 1920, 3):
        raise ValueError(f"Native GT image dimensions disagree: {path}")
    transformed = preprocess_frame(frame)
    ok, encoded = cv2.imencode(".jpg", transformed, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError(f"JPEG encode failed: {path}")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink() or (target.exists() and target.stat().st_nlink != 1):
        raise ValueError("GT image target must not be linked")
    pending = target.with_suffix(".jpg.partial")
    pending.write_bytes(encoded.tobytes())
    after = path.stat()
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
        raise ValueError(f"Source RGB changed during conversion: {path}")
    pending.replace(target)
    return {"sample_data_token": row["token"], "source_path": original,
            "source_sha256": source_hash, "path": row["filename"],
            "sha256": sha256(target), "bytes": target.stat().st_size}


def validate_gt_rgb_dataset(root: Path, *, expected_frames: int = 81,
                            devkit_check: bool = True) -> dict:
    tables = load_tables(MetadataSource(root, VERSION))
    channels, modalities = _camera_contract(tables)
    samples = _record_index(tables["sample"], "sample")
    poses = _record_index(tables["ego_pose"], "ego_pose")
    for name in ("sample", "sample_data", "sample_annotation"):
        _check_links(tables[name], name)
    images = {}
    for line in (root / "gt_images.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["path"] in images:
            raise ValueError("Duplicate GT image receipt")
        images[row["path"]] = row
    camera_paths, by_sample = set(), {}
    for row in tables["sample_data"]:
        channel = channels[row["calibrated_sensor_token"]]
        bucket = by_sample.setdefault(row["sample_token"], set())
        if (channel in bucket or row["ego_pose_token"] not in poses or not row["is_key_frame"]
                or row["timestamp"] != samples[row["sample_token"]]["timestamp"]):
            raise ValueError("Invalid GT sample_data references or synchronization")
        bucket.add(channel)
        path = source_file(root, row["filename"])
        if path.stat().st_nlink != 1:
            raise ValueError("GT export must not use hard links")
        if modalities[row["calibrated_sensor_token"]] != "camera":
            continue
        receipt = images[row["filename"]]
        if receipt["sample_data_token"] != row["token"] or sha256(path) != receipt["sha256"]:
            raise ValueError("GT image checksum/token mismatch")
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is None or frame.shape != (HEIGHT, WIDTH, 3) or (row["width"], row["height"]) != (WIDTH, HEIGHT):
            raise ValueError("GT image/metadata dimensions disagree")
        camera_paths.add(row["filename"])
    if set(images) != camera_paths or set(by_sample) != set(samples) or any(
            value != {*CAMERA_NAMES, "LIDAR_TOP"} for value in by_sample.values()):
        raise ValueError("Incomplete GT camera coverage")
    covered = set()
    for scene in tables["scene"]:
        chain = _sample_chain(scene, samples)
        if len(chain) != expected_frames or any(b["timestamp"] - a["timestamp"] != 100000 for a, b in zip(chain, chain[1:])):
            raise ValueError("GT sample chain is not complete 10 Hz")
        covered.update(row["token"] for row in chain)
    if covered != set(samples):
        raise ValueError("GT scene coverage mismatch")
    payload = validate_payload(root, tables, CAMERA_NAMES, WIDTH, HEIGHT)
    for split in ("train", "val", "test"):
        with (root / f"nuscenes_style_infos_{split}.pkl").open("rb") as stream:
            meta = PrimitiveUnpickler(stream).load()["metadata"]
        if any(meta.get(key) != value for key, value in GT_METADATA.items()):
            raise ValueError("Real GT RGB was mislabeled as generated RGB")
    for row in json.loads((root / "non_camera_receipt.json").read_text())["files"]:
        if sha256(source_file(root, row["path"])) != row["sha256"]:
            raise ValueError("Non-camera payload checksum mismatch")
    devkit: str | bool = "skipped"
    max_projection_error = 0.0
    if devkit_check:
        from nuscenes.nuscenes import NuScenes
        nusc = NuScenes(version=VERSION, dataroot=str(root), verbose=False)
        if len(nusc.scene) != len(tables["scene"]):
            raise ValueError("nuScenes-devkit scene count mismatch")
        anchors = json.loads((root / "source_camera_calibrations.json").read_text())
        # A bounded devkit projection check independently verifies K' p = A K p.
        affine = np.array([[2 / 3, 0, 0], [0, 2 / 3, -8], [0, 0, 1]])
        for scene in nusc.scene:
            sample = nusc.get("sample", scene["first_sample_token"])
            for camera in CAMERA_NAMES:
                token = sample["data"][camera]
                _, boxes, intrinsic = nusc.get_sample_data(token)
                sd = nusc.get("sample_data", token)
                old = np.asarray(anchors[sd["calibrated_sensor_token"]]["camera_intrinsic"])
                for box in boxes:
                    corners = box.corners()
                    before, after = affine @ old @ corners, np.asarray(intrinsic) @ corners
                    visible = corners[2] > 0.1
                    if visible.any():
                        error = np.max(np.abs(before[:2, visible] / before[2, visible] - after[:2, visible] / after[2, visible]))
                        max_projection_error = max(max_projection_error, float(error))
        if max_projection_error > 1e-6:
            raise ValueError("GT projection geometry differs from cover/crop")
        devkit = True
    return {"status": "complete", "validated_at": now(), "scene_count": len(tables["scene"]),
            "sample_count": len(samples), "gt_image_count": len(images), "width": WIDTH, "height": HEIGHT,
            "fps": 10, "devkit_check": devkit, "max_projection_error_px": max_projection_error if devkit else None,
            **payload}


def export_gt_rgb_dataset(config: GtExportConfig) -> dict:
    source, output = check_roots(config.source_root, config.output_root)
    if not 1 <= config.jpeg_quality <= 100 or config.workers < 1 or config.expected_frames < 1:
        raise ValueError("Invalid quality, workers or frame count")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite published GT: {output}")
    hashes = metadata_hashes(source)
    tables, originals, anchors = prepare_tables(load_tables(MetadataSource(source, VERSION)), config)
    identity = {"source": str(source), "source_json_sha256": hashes,
                "scene_tokens": [s["token"] for s in tables["scene"]],
                "image_preprocess": image_preprocess_metadata(), "jpeg_quality": config.jpeg_quality,
                "expected_frames": config.expected_frames, "schema": "gt_rgb_cover_crop_v1"}
    stage = output.parent / f".{output.name}.staging"
    if stage.is_symlink():
        raise ValueError("Staging directory must not be linked")
    with export_lock(output):
        if output.exists():
            raise FileExistsError(output)
        if stage.exists():
            if not config.resume or json.loads((stage / "export_identity.json").read_text()) != identity:
                raise ValueError("Existing staging requires --resume and identical export inputs")
        else:
            stage.mkdir()
            write_json(stage / "export_identity.json", identity)
        try:
            data = {row["token"]: row for row in tables["sample_data"]}
            sample_scene = {row["token"]: row["scene_token"] for row in tables["sample"]}
            by_scene: dict[str, list[dict]] = {}
            for token in originals:
                row = data[token]
                by_scene.setdefault(sample_scene[row["sample_token"]], []).append(row)
            image_records = []
            with ThreadPoolExecutor(max_workers=config.workers) as executor:
                for index, scene in enumerate(tables["scene"]):
                    receipt_path = stage / "image_receipts" / f"{scene['token']}.json"
                    previous = json.loads(receipt_path.read_text()) if receipt_path.is_file() else []
                    previous_by_token = {row["sample_data_token"]: row for row in previous}
                    def convert(row: dict) -> dict:
                        return convert_image(source, stage, row, originals[row["token"]], config.jpeg_quality,
                                             previous_by_token.get(row["token"]))
                    records = list(executor.map(convert, by_scene[scene["token"]]))
                    write_json(receipt_path, records)
                    image_records.extend(records)
                    progress = {"phase": "rgb_conversion", "complete_scenes": index + 1,
                                "total_scenes": len(tables["scene"]), "updated_at": now()}
                    write_json(stage / "progress.json", progress)
                    print(json.dumps(progress), flush=True)
            with (stage / "gt_images.jsonl").open("w") as stream:
                for row in image_records:
                    stream.write(json.dumps(row) + "\n")
            write_json(stage / "progress.json", {"phase": "copy_lidar_and_occ", "updated_at": now()})
            _, modalities = _camera_contract(tables)
            non_camera = []
            for row in tables["sample_data"]:
                if modalities[row["calibrated_sensor_token"]] != "camera":
                    relative = row["filename"]
                    non_camera.append({"path": relative, **copy_verified(source_file(source, relative), stage / relative)})
            for row in tables["map"]:
                if row.get("filename"):
                    relative = row["filename"]
                    non_camera.append({"path": relative, **copy_verified(source_file(source, relative), stage / relative)})
            write_json(stage / "non_camera_receipt.json", {"files": non_camera})
            occ = copy_occ_payload(source, stage, tables)
            write_json(stage / "source_camera_calibrations.json", anchors)
            _write_tables(stage, VERSION, tables)
            counts = build_infos(stage, tables, CAMERA_NAMES, metadata_overrides=GT_METADATA,
                                 metadata_filename="gt_nuscenes_meta.json")
            write_json(stage / "progress.json", {"phase": "validation", "updated_at": now()})
            validation = validate_gt_rgb_dataset(stage, expected_frames=config.expected_frames,
                                                 devkit_check=config.devkit_check)
            if metadata_hashes(source) != hashes:
                raise ValueError("Source JSON changed during GT export")
            manifest = {**identity, **GT_METADATA, **occ, "status": "complete", "output": str(output),
                        "created_at": now(), "infos_counts": counts,
                        "camera_names": list(CAMERA_NAMES), "validation": validation,
                        "code_sha256": sha256(Path(__file__)), "condition_images_included": False,
                        "training_note": "Use native 1280x704 intrinsics; do not repeat source cover/crop. Rebuild model-specific infos."}
            write_json(stage / "validation_receipt.json", validation)
            write_json(stage / "dataset_manifest.json", manifest)
            write_json(stage / "progress.json", {"phase": "complete", "updated_at": now()})
            if (stage / "FAILED.json").exists():
                (stage / "FAILED.json").unlink()
            if output.exists():
                raise FileExistsError(output)
            stage.rename(output)
            return manifest
        except Exception as exc:
            write_json(stage / "FAILED.json", {"error": f"{type(exc).__name__}: {exc}", "at": now()})
            raise
