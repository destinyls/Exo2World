#!/usr/bin/env python3
"""Create a separate, pose-locked dataset for an explicitly stationary scene.

This is nearest-neighbor regridding of existing ego-frame labels, not regeneration
from pre-voxelization geometry. World annotations and dynamic motion are retained.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import affine_transform
from scipy.spatial.transform import Rotation

from prepare_virtual_conditions import VirtualSource, digest, parse_args as condition_args, select_scenes


def rotation_matrix(pose: dict) -> np.ndarray:
    q = np.asarray(pose["rotation"], dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-10:
        raise ValueError("Expected finite nonzero wxyz quaternion")
    return Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()


def reference_index(poses: list[dict], max_radius_m: float, max_angle_deg: float,
                    *, enforce_bounds: bool = True) -> tuple[int, dict]:
    if not (0 < max_radius_m < float("inf") and 0 < max_angle_deg < float("inf")):
        raise ValueError("Pose bounds must be positive and finite")
    translations = np.asarray([p["translation"] for p in poses], dtype=float)
    if translations.shape != (len(poses), 3) or not np.isfinite(translations).all():
        raise ValueError("Invalid translations")
    rotations = np.stack([rotation_matrix(p) for p in poses])
    q = np.asarray([p["rotation"] for p in poses], dtype=float)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    _, vectors = np.linalg.eigh(q.T @ q)
    center_q = vectors[:, -1]
    angles = np.degrees(2 * np.arccos(np.clip(np.abs(q @ center_q), 0, 1)))
    distances = np.linalg.norm(translations - np.median(translations, axis=0), axis=1)
    index = int(np.argmin(distances / max_radius_m + angles / max_angle_deg))
    radius = np.linalg.norm(translations - translations[index], axis=1)
    relative = rotations[index].T @ rotations
    angular_radius = np.degrees(Rotation.from_matrix(relative).magnitude())
    if enforce_bounds and (radius.max() > max_radius_m or angular_radius.max() > max_angle_deg):
        raise ValueError("Scene exceeds stationary pose bounds; do not lock real motion")
    return index, {"max_translation_from_anchor_m": float(radius.max()),
                   "max_rotation_from_anchor_deg": float(angular_radius.max()),
                   "translation_range_xyz_m": np.ptp(translations, axis=0).tolist()}


def inverse_index_transform(source_pose: dict, target_pose: dict, origin: np.ndarray,
                            resolution: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map destination voxel centers to source indices, including half-voxel offsets."""
    source_r, target_r = rotation_matrix(source_pose), rotation_matrix(target_pose)
    rotation = source_r.T @ target_r
    translation = source_r.T @ (np.asarray(target_pose["translation"]) - source_pose["translation"])
    matrix = rotation * resolution[None, :] / resolution[:, None]
    offset = (rotation @ (origin + .5 * resolution) + translation - origin) / resolution - .5
    return matrix, offset


def regrid(labels: np.ndarray, source_pose: dict, target_pose: dict,
           origin: np.ndarray, resolution: np.ndarray, free_label: int = 17) -> np.ndarray:
    if labels.ndim != 3 or labels.dtype != np.uint8:
        raise ValueError("Expected three-dimensional uint8 semantics")
    matrix, offset = inverse_index_transform(source_pose, target_pose, origin, resolution)
    if np.allclose(matrix, np.eye(3), atol=1e-12) and np.allclose(offset, 0, atol=1e-12):
        return labels.copy()
    return affine_transform(labels, matrix, offset, output_shape=labels.shape,
                            order=0, mode="constant", cval=free_label, prefilter=False)


def build(source_root: Path, output: Path, scene_name: str, *, max_radius_m: float = .25,
          max_angle_deg: float = 5, version: str = "v1.0-trainval") -> dict:
    if max_radius_m <= 0 or max_angle_deg <= 0:
        raise ValueError("Stationary bounds must be positive")
    if output.exists():
        raise FileExistsError(output)
    source_root, output = source_root.resolve(), output.resolve()
    if output == source_root or source_root in output.parents:
        raise ValueError("Output must be separate from the source dataset")
    args = condition_args(["--dataset-path", str(source_root), "--output-dir", str(output),
                           "--scene-names", scene_name, "--version", version])
    with VirtualSource(source_root, version) as source:
        selected = select_scenes(source, args)[0]
        samples = {r["token"]: r for r in source.read("sample")}
        data = {r["token"]: r for r in source.read("sample_data")}
        original_poses = source.read("ego_pose")
        by_pose = {r["token"]: r for r in original_poses}
        poses = [by_pose[data[samples[t]["data"]["LIDAR_TOP"]]["ego_pose_token"]]
                 for t in selected["sample_tokens"]]
        pose_tokens = {p["token"] for p in poses}
        if any(row["ego_pose_token"] in pose_tokens and row["sample_token"] not in selected["sample_tokens"]
               for row in data.values()):
            raise ValueError("Selected scene shares poses with other scenes")
        anchor_index, bounds = reference_index(poses, max_radius_m, max_angle_deg)
        anchor = poses[anchor_index]
        output.mkdir(parents=True)
        dataset = output / "dataset"
        source_records = source.materialize(dataset, [selected])
        (output / "original_ego_pose.json").write_text(json.dumps(poses, indent=2) + "\n")
        modified = []
        for pose in original_poses:
            row = dict(pose)
            if row["token"] in pose_tokens:
                row.update(translation=anchor["translation"], rotation=anchor["rotation"])
            modified.append(row)
        (dataset / version / "ego_pose.json").write_text(json.dumps(modified, indent=2) + "\n")
        origin, resolution = np.array([-64., -64., -6.]), np.array([.1, .1, .1])
        outputs = []
        for index, (token, pose) in enumerate(zip(selected["sample_tokens"], poses)):
            path = dataset / "gts" / scene_name / token / "labels.npz"
            with np.load(path, allow_pickle=False) as archive:
                if set(archive.files) != {"semantics"}:
                    raise ValueError("Unsupported NPZ fields; masks need a separate visibility treatment")
                labels = archive["semantics"]
            if labels.shape != (1280, 1280, 128):
                raise ValueError("Expected native 0.1m xyz grid (1280,1280,128)")
            corrected = regrid(labels, pose, anchor, origin, resolution)
            del labels
            temporary = path.with_name("labels.pending.npz")
            np.savez_compressed(temporary, semantics=corrected)
            del corrected
            temporary.replace(path)
            matrix, offset = inverse_index_transform(pose, anchor, origin, resolution)
            outputs.append({"frame_index": index, "sample_token": token, "sha256": digest(path),
                            "inverse_index_matrix": matrix.tolist(), "inverse_index_offset": offset.tolist()})
            print(json.dumps({"stage": "regrid", "frame": index + 1, "total": len(poses)}), flush=True)
        manifest = {"schema_version": 1, "status": "complete", "created_utc": datetime.now(timezone.utc).isoformat(),
                    "source_dataset": str(source_root), "scene_name": scene_name, "scene_token": selected["scene_token"],
                    "sample_tokens": selected["sample_tokens"], "stationary_selection": "explicit user-approved whole scene",
                    "method": "pose lock + inverse nearest-neighbor ego-grid regridding; no temporal fusion",
                    "anchor_frame_index": anchor_index, "anchor_pose": anchor, "source_bounds": bounds,
                    "grid_origin": origin.tolist(), "grid_resolution": resolution.tolist(), "grid_axes": "xyz",
                    "source_camera_resolution": [1920, 1080], "source_pose_backup": "original_ego_pose.json",
                    "world_annotations": "unchanged; dynamic objects are not frozen", "source_files": source_records,
                    "output_labels": outputs, "output_pose_sha256": digest(dataset / version / "ego_pose.json"),
                    "limitations": ["Existing voxel quantization cannot be undone", "No automatic stop detection or boundary blending"]}
        (output / "stabilization_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--stationary-scene", required=True)
    parser.add_argument("--max-radius-m", type=float, default=.25)
    parser.add_argument("--max-angle-deg", type=float, default=5)
    args = parser.parse_args()
    build(args.dataset_path, args.output_dir, args.stationary_scene,
          max_radius_m=args.max_radius_m, max_angle_deg=args.max_angle_deg)


if __name__ == "__main__":
    main()
