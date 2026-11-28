"""Independent OCC payload and primitive-only indexes for generated Virtual RGB."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np

try:
    from .native_rgb_frames import sha256, write_json
    from .refine_occ005.exo2world_geometry import scale_intrinsic
except ImportError:
    from native_rgb_frames import sha256, write_json
    from refine_occ005.exo2world_geometry import scale_intrinsic


def source_file(root: Path, relative: str) -> Path:
    if not relative or Path(relative).is_absolute() or ".." in Path(relative).parts or "\\" in relative:
        raise ValueError("Unsafe payload path")
    path = root / relative
    path.resolve().relative_to(root.resolve())
    if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing, empty or linked payload: {path}")
    return path


def copy_verified(source: Path, target: Path, expected: str | None = None) -> dict:
    if target.is_symlink() or (target.exists() and target.stat().st_nlink != 1):
        raise ValueError("Payload target must not be linked")
    expected = expected or sha256(source)
    if not target.is_file() or sha256(target) != expected:
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + ".partial")
        digest = hashlib.sha256()
        with source.open("rb") as reader, temporary.open("wb") as writer:
            for chunk in iter(lambda: reader.read(1024 * 1024), b""):
                writer.write(chunk)
                digest.update(chunk)
        if digest.hexdigest() != expected or sha256(temporary) != expected:
            raise ValueError(f"Payload checksum mismatch: {source}")
        temporary.replace(target)
    if target.is_symlink() or target.stat().st_nlink != 1:
        raise ValueError("Payload must be an independent physical copy")
    return {"bytes": target.stat().st_size, "sha256": expected}


def copy_occ_payload(source_root: Path, output: Path, tables: dict) -> dict:
    expected = {}
    source_manifest = source_root / "files.sha256"
    if source_manifest.is_file():
        for line in source_manifest.read_text().splitlines():
            value, sep, relative = line.partition("  ")
            if sep and len(value) == 64:
                expected[relative] = value
    scenes = {row["token"]: row["name"] for row in tables["scene"]}
    records = []
    for directory in ("gts", "gts_0.2"):
        relative = f"{directory}/occ_meta.json"
        item = copy_verified(source_file(source_root, relative), output / relative, expected.get(relative))
        records.append(dict(item, path=relative))
        for sample in tables["sample"]:
            relative = f"{directory}/{scenes[sample['scene_token']]}/{sample['token']}/labels.npz"
            item = copy_verified(source_file(source_root, relative), output / relative, expected.get(relative))
            records.append(dict(item, path=relative))
    write_json(output / "occ_payload_receipt.json", {"files": records, "primary": "gts", "voxel_size_m": 0.1})
    return {"occ_payload_files": len(records), "occ_payload_bytes": sum(row["bytes"] for row in records)}


def build_infos(output: Path, tables: dict, cameras: tuple[str, ...], width: int = 1280,
                height: int = 704, fps: float = 10.0, *, metadata_overrides: dict | None = None,
                metadata_filename: str = "virtual_nuscenes_meta.json") -> dict:
    sensors = {row["token"]: row for row in tables["sensor"]}
    calibrations = {row["token"]: row for row in tables["calibrated_sensor"]}
    poses = {row["token"]: row for row in tables["ego_pose"]}
    samples = {row["token"]: row for row in tables["sample"]}
    scene_names = {row["token"]: row["name"] for row in tables["scene"]}
    splits = tables["split"]
    split_by_name = {name: split for split, names in splits.items() for name in names}
    by_sample = {}
    for row in tables["sample_data"]:
        channel = sensors[calibrations[row["calibrated_sensor_token"]]["sensor_token"]]["channel"]
        by_sample.setdefault(row["sample_token"], {})[channel] = row
    infos = {split: [] for split in ("train", "val", "test")}
    for scene in tables["scene"]:
        token, frame_index = scene["first_sample_token"], 0
        while token:
            sample = samples[token]
            rows = by_sample[token]
            camera_info = {}
            for camera in cameras:
                row = rows[camera]
                calibration = calibrations[row["calibrated_sensor_token"]]
                camera_info[camera] = {
                    "sample_data_token": row["token"], "img_path": row["filename"],
                    "intrinsic": calibration["camera_intrinsic"],
                    "extrinsic": {"translation": calibration["translation"], "rotation": calibration["rotation"]},
                    "height": row["height"], "width": row["width"],
                }
            name = scene_names[scene["token"]]
            lidar = rows["LIDAR_TOP"]
            info = {"timestamp": sample["timestamp"], "frame_token": token, "sample_token": token,
                    "scene_name": name, "split": split_by_name[name], "frame_index": frame_index,
                    "data": {channel: value["token"] for channel, value in rows.items()},
                    "lidar_path": lidar["filename"], "lidar_sample_data_token": lidar["token"],
                    "camera_sensor": camera_info, "cams": copy.deepcopy(camera_info),
                    "gt_path": f"gts/{name}/{token}/labels.npz", "occ_meta_path": "gts/occ_meta.json",
                    "occ_paths": {res: f"{directory}/{name}/{token}/labels.npz" for res, directory in
                                  (("0.1", "gts"), ("0.2", "gts_0.2"))},
                    "occ_meta_paths": {"0.1": "gts/occ_meta.json", "0.2": "gts_0.2/occ_meta.json"},
                    "ego_pose": copy.deepcopy(poses[lidar["ego_pose_token"]]),
                    "prev": sample["prev"], "next": sample["next"]}
            if "annotations" in tables:
                original = tables["annotations"]["scene_infos"][name].get(token, {})
                merged = copy.deepcopy(original)
                merged.update(info)
                info = merged
            infos[info["split"]].append(info)
            frame_index += 1
            token = sample["next"]
    counts = {}
    metadata = {"version": "v1.0-trainval", "export_fps": fps, "camera_mode": "generated_rgb",
                "camera_photometric_valid": True, "gt_rgb_available": False,
                "rgb_source": "generated", "width": width, "height": height,
                "occ_meta_path": "gts/occ_meta.json",
                "occ_meta_paths": {"0.1": "gts/occ_meta.json", "0.2": "gts_0.2/occ_meta.json"},
                "index_source": "final API JSON, not legacy Pickle execution",
                "legacy_platform_point_count_fields": "preserved from auxiliary JSON when available; never fabricated"}
    if metadata_overrides:
        metadata.update(metadata_overrides)
    for split, rows in infos.items():
        path = output / f"nuscenes_style_infos_{split}.pkl"
        temporary = path.with_suffix(".pkl.tmp")
        with temporary.open("wb") as stream:
            pickle.dump({"metadata": metadata, "infos": rows}, stream, protocol=4)
        temporary.replace(path)
        counts[split] = len(rows)
    annotations = tables.get("annotations")
    if annotations is not None:
        for rows in infos.values():
            for info in rows:
                original = annotations["scene_infos"][info["scene_name"]].get(info["sample_token"], {})
                updated = copy.deepcopy(original)
                updated.update(info)
                annotations["scene_infos"][info["scene_name"]][info["sample_token"]] = updated
        write_json(output / "v1.0-trainval/annotations.json", annotations)
    write_json(output / metadata_filename, metadata)
    return counts


class PrimitiveUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        raise pickle.UnpicklingError("Index contains executable globals; only primitive records are supported")


def validate_payload(output: Path, tables: dict, cameras: tuple[str, ...], width: int, height: int) -> dict:
    receipt = json.loads((output / "occ_payload_receipt.json").read_text())
    scene_names = {row["token"]: row["name"] for row in tables["scene"]}
    expected_paths = {f"{directory}/occ_meta.json" for directory in ("gts", "gts_0.2")}
    expected_paths.update(f"{directory}/{scene_names[row['scene_token']]}/{row['token']}/labels.npz"
                          for directory in ("gts", "gts_0.2") for row in tables["sample"])
    if len(receipt["files"]) != len(expected_paths) or {row["path"] for row in receipt["files"]} != expected_paths:
        raise ValueError("Incomplete OCC payload checksum coverage")
    for row in receipt["files"]:
        path = source_file(output, row["path"])
        if path.stat().st_nlink != 1 or sha256(path) != row["sha256"]:
            raise ValueError("Independent OCC checksum mismatch")
    anchors = json.loads((output / "source_camera_calibrations.json").read_text())
    sensors = {row["token"]: row for row in tables["sensor"]}
    calibrations = {row["token"]: row for row in tables["calibrated_sensor"]}
    for token, calibration in calibrations.items():
        if sensors[calibration["sensor_token"]]["modality"] != "camera":
            continue
        original = anchors[token]
        np.testing.assert_allclose(calibration["camera_intrinsic"], scale_intrinsic(original["camera_intrinsic"], width, height), rtol=0, atol=1e-6)
        if calibration["translation"] != original["translation"] or calibration["rotation"] != original["rotation"]:
            raise ValueError("Camera extrinsics changed")
    data = {row["token"]: row for row in tables["sample_data"]}
    scenes = {row["token"]: row["name"] for row in tables["scene"]}
    samples = {row["token"]: row for row in tables["sample"]}
    all_tokens, counts = set(), {}
    for split in ("train", "val", "test"):
        with (output / f"nuscenes_style_infos_{split}.pkl").open("rb") as stream:
            payload = PrimitiveUnpickler(stream).load()
        rows = payload["infos"]
        expected = {token for token, row in samples.items() if scenes[row["scene_token"]] in tables["split"][split]}
        if len(rows) != len(expected) or {row["sample_token"] for row in rows} != expected:
            raise ValueError("PKL split/sample coverage mismatch")
        for row in rows:
            token = row["sample_token"]
            if token in all_tokens or row["timestamp"] != samples[token]["timestamp"]:
                raise ValueError("Duplicate/incorrect PKL sample")
            all_tokens.add(token)
            if "annotations" in tables:
                auxiliary = tables["annotations"]["scene_infos"][row["scene_name"]][token]
                for key in ("camera_sensor", "cams", "timestamp", "data", "lidar_path", "gt_path", "ego_pose"):
                    if auxiliary[key] != row[key]:
                        raise ValueError(f"Auxiliary annotations disagree with PKL: {key}")
            for camera in cameras:
                info = row["cams"][camera]
                if info != row["camera_sensor"][camera]:
                    raise ValueError("PKL camera_sensor/cams disagree")
                camera_data = data[info["sample_data_token"]]
                if (camera_data["sample_token"] != token or info["img_path"] != camera_data["filename"]
                        or (info["width"], info["height"]) != (width, height)):
                    raise ValueError("PKL camera path, token or dimensions disagree")
                np.testing.assert_allclose(info["intrinsic"], calibrations[camera_data["calibrated_sensor_token"]]["camera_intrinsic"])
                calibration = calibrations[camera_data["calibrated_sensor_token"]]
                if info["extrinsic"] != {"translation": calibration["translation"], "rotation": calibration["rotation"]}:
                    raise ValueError("PKL camera extrinsics disagree")
            for relative in [row["lidar_path"], *row["occ_paths"].values()]:
                source_file(output, relative)
        counts[split] = len(rows)
    if all_tokens != set(samples):
        raise ValueError("PKL does not cover final API")
    return {"occ_checksum_count": len(receipt["files"]), "infos_counts": counts, "calibration_check": "passed"}
