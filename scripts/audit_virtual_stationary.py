#!/usr/bin/env python3
"""Read-only, all-split pose screening for stationary Virtual sequences."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import stat
import zipfile

import numpy as np

from prepare_virtual_conditions import VirtualSource, digest, indexed, safe_relative
from select_virtual_ego_motion import trajectory_metrics
from stabilize_virtual_stationary import reference_index, rotation_matrix
from scipy.spatial.transform import Rotation

RADIUS_M, ANGLE_DEG = .25, 5.
CAMERAS = ("CAM_FRONT", "CAM_RIGHT", "CAM_BACK", "CAM_LEFT")
CATEGORIES = ("constant_pose", "correction_candidate", "outside_bounds", "invalid")


def classify(radius: float, angle: float, radius_limit: float = RADIUS_M,
             angle_limit: float = ANGLE_DEG, *, exact_pose_constant: bool | None = None) -> str:
    if not np.isfinite([radius, angle]).all() or radius < 0 or angle < 0:
        raise ValueError("Invalid pose excursions")
    if radius > radius_limit or angle > angle_limit:
        return "outside_bounds"
    if exact_pose_constant is True or (exact_pose_constant is None and radius == 0 and angle == 0):
        return "constant_pose"
    return "correction_candidate"


def pose_is_exactly_constant(frames: list[dict]) -> bool:
    positions = np.asarray([frame["translation"] for frame in frames], dtype=float)
    quaternions = np.asarray([frame["rotation"] for frame in frames], dtype=float)
    quaternions /= np.linalg.norm(quaternions, axis=1, keepdims=True)
    # q and -q represent the same orientation; do not mistake roundoff in R.T @ R for motion.
    same_rotation = (quaternions == quaternions[0]).all(axis=1) | (quaternions == -quaternions[0]).all(axis=1)
    return bool((positions == positions[0]).all() and same_rotation.all())


def scene_frames(scene: dict, samples: dict, data: dict, poses: dict) -> list[dict]:
    frames, seen = [], set()
    token, previous = scene["first_sample_token"], ""
    while token:
        if token in seen:
            raise ValueError("Repeated sample token")
        seen.add(token)
        sample = samples[token]
        if sample["scene_token"] != scene["token"] or (sample.get("prev") or "") != previous:
            raise ValueError("Invalid sample scene or prev/next chain")
        lidar = data[sample["data"]["LIDAR_TOP"]]
        pose = poses[lidar["ego_pose_token"]]
        if (lidar["sample_token"] != token or lidar["timestamp"] != sample["timestamp"]
                or pose["timestamp"] != sample["timestamp"]):
            raise ValueError("Unsynchronized LIDAR/pose timestamps")
        for camera in CAMERAS:
            row = data[sample["data"][camera]]
            if (row["sample_token"] != token or row["ego_pose_token"] != pose["token"]
                    or row["timestamp"] != sample["timestamp"]):
                raise ValueError("Unsynchronized camera pose/timestamp")
        frames.append(dict(pose, sample_token=token, ego_pose_token=pose["token"]))
        previous, token = token, sample.get("next") or ""
    if len(frames) != 81 or scene["nbr_samples"] != 81 or previous != scene["last_sample_token"]:
        raise ValueError("Incomplete 81-frame scene")
    if any(b["timestamp"] - a["timestamp"] != 100000 for a, b in zip(frames, frames[1:])):
        raise ValueError("Source timestamps are not exactly 10 Hz")
    return frames


def pose_metrics(frames: list[dict]) -> dict:
    index, bounds = reference_index(frames, RADIUS_M, ANGLE_DEG, enforce_bounds=False)
    motion = trajectory_metrics(frames)
    end_angle = np.degrees(Rotation.from_matrix(rotation_matrix(frames[0]).T @ rotation_matrix(frames[-1])).magnitude())
    position = np.asarray([frame["translation"] for frame in frames])
    return {**bounds, "exact_pose_constant": pose_is_exactly_constant(frames),
            "anchor_frame_index": index, "frames": len(frames),
            "duration_s": motion["duration_s"], "path_length_m": motion["path_length_m"],
            "net_translation_m": float(np.linalg.norm(position[-1] - position[0])),
            "net_rotation_deg": float(end_angle), "mean_speed_mps": motion["mean_speed_mps"],
            "first_sample_token": frames[0]["sample_token"], "last_sample_token": frames[-1]["sample_token"]}


def counts(rows: list[dict]) -> dict:
    result = dict.fromkeys(CATEGORIES, 0)
    result.update(Counter(row["classification"] for row in rows))
    result["stationary_candidates"] = sum(result[key] for key in CATEGORIES[:2])
    result["total"] = len(rows)
    return result


def audit(dataset: Path, output: Path) -> dict:
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    source_root = dataset.resolve()
    if output.resolve() == source_root or source_root in output.resolve().parents:
        raise ValueError("Report must be outside the source dataset")
    with VirtualSource(dataset) as source:
        scenes = indexed(source.read("scene"), "scene")
        split = source.read("split")
        memberships = {}
        for name in ("train", "val", "test"):
            for scene_name in split[name]:
                if scene_name in memberships:
                    raise ValueError("Overlapping split membership")
                memberships[scene_name] = name
        scene_names = [scene["name"] for scene in scenes.values()]
        if len(set(scene_names)) != len(scene_names) or set(scene_names) != set(memberships):
            raise ValueError("Scene/split coverage mismatch")
        samples = indexed(source.read("sample"), "sample")
        data = indexed(source.read("sample_data"), "sample_data")
        poses = indexed(source.read("ego_pose"), "ego_pose")
        # Check the OCC archive index without decompressing or rewriting labels.
        occ_names = None
        if not (source.root / "gts").is_dir():
            archive = source.stack.enter_context(zipfile.ZipFile(source.root / "gts.zip"))
            members = archive.infolist()
            if len({item.filename for item in members}) != len(members):
                raise ValueError("Duplicate OCC archive entries")
            occ_names = {item.filename for item in members
                         if item.file_size > 0 and not item.is_dir()
                         and not stat.S_ISLNK(item.external_attr >> 16)}
        rows = []
        for scene in sorted(scenes.values(), key=lambda value: value["name"]):
            row = {"scene_name": scene["name"], "scene_token": scene["token"],
                   "split": memberships[scene["name"]]}
            try:
                if safe_relative(scene["name"]).parts != (scene["name"],):
                    raise ValueError("Unsafe scene name")
                if scene.get("split_name", row["split"]) != row["split"]:
                    raise ValueError("Conflicting scene split")
                frames = scene_frames(scene, samples, data, poses)
                for frame in frames:
                    relative = f"gts/{scene['name']}/{safe_relative(frame['sample_token']).as_posix()}/labels.npz"
                    if occ_names is None:
                        entry = source.occ_entry(relative)
                        if isinstance(entry, Path) and entry.stat().st_size == 0:
                            raise ValueError("Empty OCC file: " + relative)
                    elif relative not in occ_names:
                        raise ValueError("Missing/empty/symlink OCC index entry: " + relative)
                metrics = pose_metrics(frames)
                row.update(metrics)
                row["classification"] = classify(metrics["max_translation_from_anchor_m"], metrics["max_rotation_from_anchor_deg"],
                                                 exact_pose_constant=metrics["exact_pose_constant"])
                row["motion_review_required"] = row["classification"] == "correction_candidate" and metrics["net_translation_m"] > .1
            except (KeyError, ValueError, FileNotFoundError) as exc:
                row.update(classification="invalid", error=str(exc))
            rows.append(row)
        report = {"schema_version": 2, "created_utc": datetime.now(timezone.utc).isoformat(),
                  "source_dataset": str(source.root), "metadata_sha256": dict(source.read_sha256),
                  "source_scene_count": len(scenes), "source_sample_count": len(samples),
                  "classification_evidence": "ego_pose only; no authoritative stationary labels; not a condition/render quality verdict",
                  "source_modified": False, "occ_check": "nonempty archive index/files only; not NPZ content or CRC validation",
                  "policy": {"stationary_candidate_max_radius_m": RADIUS_M, "stationary_candidate_max_angle_deg": ANGLE_DEG,
                             "constant_pose_test": "all translations and normalized rotations identical; q and -q equivalent; no tolerance",
                             "acceptance_pose_variation": "zero; candidate envelope is not an acceptance tolerance",
                             "motion_review_net_translation_m_exclusive": .1,
                             "candidate_test": "whole 81-frame excursion around the existing robust reference; radius AND angle",
                             "correction_test": "any pose variation within candidate envelope; proposals only, not automatic correction"},
                  "counts": counts(rows), "split_counts": {name: counts([row for row in rows if row["split"] == name])
                                                            for name in ("train", "val", "test")},
                  "motion_review_candidate_count": sum(row.get("motion_review_required", False) for row in rows),
                  "rows": rows, "environment": {"python": platform.python_version(), "numpy": np.__version__, "compute": "CPU"},
                  "code_sha256": {name: digest(Path(__file__).with_name(name)) for name in
                                  ("audit_virtual_stationary.py", "stabilize_virtual_stationary.py", "select_virtual_ego_motion.py", "prepare_virtual_conditions.py")}}
    valid = [row for row in rows if row["classification"] != "invalid"]
    report["sensitivity_same_reference"] = {}
    for name, radius, angle in (("strict", .1, 2.), ("baseline", .25, 5.), ("loose", .5, 10.)):
        varied = [dict(row, classification=classify(row["max_translation_from_anchor_m"], row["max_rotation_from_anchor_deg"],
                                                  radius, angle, exact_pose_constant=row["exact_pose_constant"])) for row in valid]
        report["sensitivity_same_reference"][name] = {"radius_m": radius, "angle_deg": angle, **counts(varied)}
    output.mkdir(parents=True)
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    fields = ("scene_name", "split", "classification", "exact_pose_constant", "motion_review_required", "max_translation_from_anchor_m",
              "max_rotation_from_anchor_deg", "net_translation_m", "net_rotation_deg", "path_length_m", "anchor_frame_index", "error")
    with (output / "sequences.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.dataset_path, args.output_dir)
    print(json.dumps({key: report[key] for key in ("counts", "split_counts", "motion_review_candidate_count", "sensitivity_same_reference")}, indent=2))


if __name__ == "__main__":
    main()
