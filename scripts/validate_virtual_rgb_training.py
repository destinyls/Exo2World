#!/usr/bin/env python3
"""Read-only dataset audit; write evidence and projections outside the dataset."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import platform
import sys

import numpy as np
from PIL import Image
from pyquaternion import Quaternion

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "occ_render/data_processing"))
sys.path.insert(0, str(ROOT / "scripts"))
from generated_rgb_nuscenes import MetadataSource, load_tables, validate_generated_rgb_dataset
from virtual_rgb_payload import PrimitiveUnpickler, source_file
from filter_virtual_dataset import validate_tables

CAMERAS = ("CAM_FRONT", "CAM_RIGHT", "CAM_LEFT", "CAM_BACK")


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def rigid_transform(record: dict) -> np.ndarray:
    q = np.asarray(record["rotation"], dtype=np.float64)
    t = np.asarray(record["translation"], dtype=np.float64)
    if q.shape != (4,) or t.shape != (3,) or not np.isfinite(q).all() or not np.isfinite(t).all():
        raise ValueError(f"Invalid SE(3): {record.get('token')}")
    if not np.isclose(np.linalg.norm(q), 1, rtol=0, atol=1e-5):
        raise ValueError(f"Non-unit quaternion: {record.get('token')}")
    transform = np.eye(4)
    transform[:3, :3] = Quaternion(q).rotation_matrix
    transform[:3, 3] = t
    return transform


def project_points(points: np.ndarray, sensor_to_camera: np.ndarray, intrinsic: np.ndarray,
                   width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    camera = (sensor_to_camera @ np.vstack([points[:3], np.ones(points.shape[1])]))[:3]
    front = camera[2] > 1
    pixels = np.full((2, points.shape[1]), np.nan)
    projected = intrinsic @ camera[:, front]
    pixels[:, front] = projected[:2] / projected[2:3]
    visible = front & (pixels[0] >= 0) & (pixels[0] < width) & (pixels[1] >= 0) & (pixels[1] < height)
    return pixels, visible


def phase_chains(samples: list[dict], stride: int = 5) -> list[list[dict]]:
    if any(b["timestamp"] - a["timestamp"] != 100000 for a, b in zip(samples, samples[1:])):
        raise ValueError("Source must be exact 10 Hz")
    chains = [samples[phase::stride] for phase in range(stride)]
    for chain in chains:
        if any(b["timestamp"] - a["timestamp"] != stride * 100000 for a, b in zip(chain, chain[1:])):
            raise ValueError("Invalid interleaved temporal chain")
    return chains


def temporal_contract(tables: dict, output: Path) -> dict:
    samples = {row["token"]: row for row in tables["sample"]}
    split_by_name = {name: split for split, names in tables["split"].items() for name in names}
    rows, chain_counts = [], Counter()
    for scene in tables["scene"]:
        chain, token = [], scene["first_sample_token"]
        while token:
            chain.append(samples[token])
            token = chain[-1]["next"]
        for phase, members in enumerate(phase_chains(chain)):
            chain_counts[split_by_name[scene["name"]]] += 1
            for index, member in enumerate(members):
                future = members[index + 1:index + 7]
                rows.append({
                    "sample_token": member["token"], "scene_token": scene["token"],
                    "split": split_by_name[scene["name"]], "phase": phase,
                    "timestamp_us": member["timestamp"],
                    "prev": members[index - 1]["token"] if index else "",
                    "next": future[0]["token"] if future else "",
                    "future_sample_tokens": [row["token"] for row in future],
                    "future_offsets_seconds": [0.5 * (i + 1) for i in range(len(future))],
                    "future_valid_mask": [1] * len(future) + [0] * (6 - len(future)),
                })
    if len(rows) != len(samples) or {row["sample_token"] for row in rows} != set(samples):
        raise ValueError("Phase conversion lost or duplicated anchors")
    write_json(output / "diffusiondrive_phase_index.json", {
        "purpose": "Temporal audit index, NOT model training infos",
        "camera_order": CAMERAS, "rows": rows,
    })
    return {"source_hz": 10, "model_hz": 2, "phase_chains_by_split": dict(chain_counts),
            "anchors": len(rows), "full_3s_future_anchors": sum(all(row["future_valid_mask"]) for row in rows),
            "padding": "missing future is masked, not inferred across scenes"}


def geometry_and_files(root: Path, tables: dict, nusc) -> dict:
    for name in ("ego_pose", "calibrated_sensor"):
        for row in tables[name]:
            rigid_transform(row)
    annotations = {row["token"]: row for row in tables["sample_annotation"]}
    for row in annotations.values():
        rigid_transform(row)
        size = np.asarray(row["size"])
        if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
            raise ValueError(f"Invalid box size: {row['token']}")
        if row.get("next"):
            other = annotations[row["next"]]
            if other["instance_token"] != row["instance_token"]:
                raise ValueError("Annotation chain switches instance")
            a, b = nusc.get("sample", row["sample_token"]), nusc.get("sample", other["sample_token"])
            if a["scene_token"] != b["scene_token"] or b["timestamp"] <= a["timestamp"]:
                raise ValueError("Annotation chain crosses scenes or reverses time")
    image_count, cloud_count, box_count = 0, 0, 0
    point_counts = []
    for sample in nusc.sample:
        paths = []
        for channel in (*CAMERAS, "LIDAR_TOP"):
            sd = nusc.get("sample_data", sample["data"][channel])
            pose = nusc.get("ego_pose", sd["ego_pose_token"])
            calibration = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
            sensor = nusc.get("sensor", calibration["sensor_token"])
            if sensor["channel"] != channel or sd["timestamp"] != sample["timestamp"] or pose["timestamp"] != sample["timestamp"]:
                raise ValueError("Sensor identity or synchronized timestamp mismatch")
            if not sd["is_key_frame"]:
                raise ValueError("Expected keyframe-only pilot")
            for field in ("prev", "next"):
                if sd[field]:
                    linked = nusc.get("sample_data", sd[field])
                    linked_sample = nusc.get("sample", linked["sample_token"])
                    linked_calib = nusc.get("calibrated_sensor", linked["calibrated_sensor_token"])
                    if linked_sample["scene_token"] != sample["scene_token"] or linked_calib["sensor_token"] != calibration["sensor_token"]:
                        raise ValueError("sample_data chain switches scene or sensor")
            path = source_file(root, sd["filename"])
            if channel == "LIDAR_TOP":
                if path.stat().st_size % 20:
                    raise ValueError(f"LiDAR is not float32 Nx5: {path}")
                cloud = np.fromfile(path, dtype=np.float32).reshape(-1, 5)
                if not len(cloud) or not np.isfinite(cloud).all():
                    raise ValueError(f"Empty/non-finite LiDAR: {path}")
                point_counts.append(len(cloud))
                cloud_count += 1
                continue
            paths.append(path.resolve())
            with Image.open(path) as image:
                image.load()
                if image.size != (1280, 704) or image.mode != "RGB":
                    raise ValueError(f"Invalid native RGB: {path}")
            returned_path, boxes, intrinsic = nusc.get_sample_data(sd["token"])
            if Path(returned_path).resolve() != path.resolve():
                raise ValueError("devkit returned a different image")
            k = np.asarray(calibration["camera_intrinsic"])
            np.testing.assert_allclose(intrinsic, k, atol=1e-8, rtol=0)
            if k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0:
                raise ValueError("Invalid camera K")
            np.testing.assert_allclose(k[2], [0, 0, 1], rtol=0, atol=1e-8)
            world_to_camera = np.linalg.inv(rigid_transform(pose) @ rigid_transform(calibration))
            for box in boxes:
                global_center = annotations[box.token]["translation"]
                expected_center = world_to_camera @ np.r_[global_center, 1.0]
                np.testing.assert_allclose(box.center, expected_center[:3], rtol=0, atol=1e-5)
                box_count += 1
            image_count += 1
        if len(set(paths)) != 4:
            raise ValueError("Four physical cameras must reference four distinct images")
    return {"actual_rgb_decodes": image_count, "actual_lidar_decodes": cloud_count,
            "lidar_point_count_range": [min(point_counts), max(point_counts)],
            "devkit_camera_box_transform_checks": box_count,
            "camera_order": list(CAMERAS), "double_intrinsic_scaling": False}


def occ_readback(root: Path, tables: dict) -> dict:
    by_scene = {}
    for sample in tables["sample"]:
        by_scene.setdefault(sample["scene_token"], []).append(sample)
    records = []
    for scene in tables["scene"]:
        samples = sorted(by_scene[scene["token"]], key=lambda row: row["timestamp"])
        for index in (0, len(samples) // 2, len(samples) - 1):
            for directory in ("gts", "gts_0.2"):
                path = source_file(root, f"{directory}/{scene['name']}/{samples[index]['token']}/labels.npz")
                with np.load(path, allow_pickle=False) as payload:
                    labels = payload["semantics"]
                    if labels.ndim != 3 or not np.issubdtype(labels.dtype, np.integer):
                        raise ValueError(f"Invalid OCC semantics: {path}")
                    minimum, maximum = int(labels.min()), int(labels.max())
                    if minimum < 0 or maximum >= 20:
                        raise ValueError(f"Unexpected OCC vocabulary: {path}")
                    records.append({"scene": scene["name"], "frame": index, "product": directory,
                                    "shape": list(labels.shape), "dtype": str(labels.dtype),
                                    "class_range": [minimum, maximum]})
    return {"coverage": "first/middle/last per scene, both resolutions; full payload hashes in schema stage",
            "actual_npz_decodes": len(records), "records": records}


def model_index_gap(root: Path) -> dict:
    required = ("token", "gt_boxes", "gt_names", "gt_agent_fut_trajs", "gt_agent_fut_masks",
                "gt_ego_fut_trajs", "gt_ego_fut_masks", "gt_ego_fut_cmd", "ego_status", "map_annos")
    counts, missing = {}, Counter()
    for split in ("train", "val", "test"):
        with (root / f"nuscenes_style_infos_{split}.pkl").open("rb") as stream:
            records = PrimitiveUnpickler(stream).load()["infos"]
        counts[split] = len(records)
        for row in records:
            missing.update(key for key in required if key not in row)
    return {"status": "requires_model_adapter", "generic_index_counts": counts,
            "missing_fields_by_anchor_count": dict(missing),
            "real_model_batch": "not_executed", "real_forward_backward": "not_executed",
            "reason": "Use the existing DiffusionDrive four-camera converter/config; do not fabricate map or CAN bus labels."}


def visualize(root: Path, tables: dict, nusc, output: Path) -> dict:
    import cv2

    panels, stats = [], []
    for scene in tables["scene"]:
        samples = sorted((s for s in nusc.sample if s["scene_token"] == scene["token"]), key=lambda s: s["timestamp"])
        panels.append(f"<section><h2>{html.escape(scene['name'])}</h2>")
        for index in (0, len(samples) // 2, len(samples) - 1):
            sample = samples[index]
            lidar_sd = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
            cloud = np.fromfile(source_file(root, lidar_sd["filename"]), dtype=np.float32).reshape(-1, 5).T
            lidar_world = rigid_transform(nusc.get("ego_pose", lidar_sd["ego_pose_token"])) @ rigid_transform(nusc.get("calibrated_sensor", lidar_sd["calibrated_sensor_token"]))
            panels.append(f"<h3>Frame {index} <small>{sample['timestamp']} us</small></h3><div class='views'>")
            for channel in CAMERAS:
                sd = nusc.get("sample_data", sample["data"][channel])
                image_path, boxes, k = nusc.get_sample_data(sd["token"])
                with Image.open(image_path) as image:
                    rgb = np.asarray(image.convert("RGB"))
                overlay = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                camera_world = rigid_transform(nusc.get("ego_pose", sd["ego_pose_token"])) @ rigid_transform(nusc.get("calibrated_sensor", sd["calibrated_sensor_token"]))
                pixels, visible = project_points(cloud, np.linalg.inv(camera_world) @ lidar_world, k, 1280, 704)
                for point in pixels[:, visible][:, ::5].T.astype(int):
                    cv2.circle(overlay, tuple(point), 1, (40, 210, 255), -1)
                for box in boxes:
                    box.render_cv2(overlay, view=k, normalize=True, colors=((40, 230, 80),) * 3, linewidth=2)
                relative = Path("images") / f"{scene['token']}-{index}-{channel}.jpg"
                original = relative.with_name(relative.stem + "-rgb.jpg")
                (output / relative).parent.mkdir(exist_ok=True)
                if not cv2.imwrite(str(output / relative), overlay) or not cv2.imwrite(str(output / original), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
                    raise OSError("Failed to write projection images")
                panels.append(f"<figure><figcaption>{channel}</figcaption><img src='{original.as_posix()}' alt='native RGB'><img src='{relative.as_posix()}' alt='3D boxes and LiDAR projection'></figure>")
                stats.append({"scene": scene["name"], "frame": index, "camera": channel,
                              "visible_boxes": len(boxes), "visible_lidar_points": int(visible.sum())})
            panels.append("</div>")
        panels.append("</section>")
    page = """<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>
<title>Virtual RGB Geometry Audit</title><style>
*{box-sizing:border-box}body{margin:0;background:#f5f7f7;color:#1b272c;font:14px system-ui;letter-spacing:0}
header,section{padding:20px 28px;border-bottom:1px solid #d5dce0}h1{font-size:24px;margin:0 0 8px}h2{font-size:17px;overflow-wrap:anywhere}
h3{font-size:14px}small{font-weight:400;color:#52646e}.views{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}
figure{margin:0;min-width:0}figcaption{font-weight:600;margin:6px 0}img{width:100%;aspect-ratio:1280/704;display:block;object-fit:contain;margin-bottom:6px}
a{color:#007477}@media(max-width:900px){.views{grid-template-columns:repeat(2,minmax(0,1fr))}header,section{padding:16px}}
@media(max-width:480px){.views{grid-template-columns:1fr}}
</style><header><h1>Virtual RGB Geometry Audit</h1><a href='validation.json'>Validation receipt</a></header>""" + "".join(panels) + "</html>"
    (output / "index.html").write_text(page, encoding="utf-8")
    write_json(output / "projection_checks.json", stats)
    return {"selected_frames": len(stats) // 4, "camera_views": len(stats), "images": len(stats) * 2,
            "native_intrinsics_used_without_resize": True,
            "colors": {"green": "3D boxes", "yellow": "LiDAR"},
            "visual_fidelity_acceptance": "human_review_required"}


def run(args) -> dict:
    root, output = args.dataset_root.resolve(), args.output_dir.resolve()
    if output == root or root in output.parents or output in root.parents:
        raise ValueError("Audit output must be separate from the published dataset")
    output.mkdir(parents=True, exist_ok=False)
    report = {"dataset_root": str(root), "audited_at": datetime.now(timezone.utc).isoformat(),
              "model_target": "DiffusionDrive true-four-camera", "stages": {},
              "environment": {"python": sys.version, "platform": platform.platform()},
              "source_code_sha256": digest(Path(__file__)),
              "end_to_end_training_accepted": False}

    def stage(name, action):
        print(json.dumps({"stage": name, "status": "running"}), flush=True)
        try:
            value = action()
            report["stages"][name] = {"status": "passed", "result": value}
        except Exception as exc:
            report["stages"][name] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        write_json(output / "validation.json", report)
        print(json.dumps({"stage": name, "status": report["stages"][name]["status"]}), flush=True)

    try:
        tables = load_tables(MetadataSource(root, args.version))
        report["metadata_sha256"] = {path.name: digest(path) for path in sorted((root / args.version).glob("*.json"))}
        from nuscenes.nuscenes import NuScenes
        nusc = NuScenes(version=args.version, dataroot=str(root), verbose=False)
    except Exception as exc:
        report["stages"]["load"] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        write_json(output / "validation.json", report)
        return report
    stage("schema_and_payload", lambda: validate_generated_rgb_dataset(root, version=args.version))
    stage("table_relations", lambda: validate_tables(tables))
    stage("actual_loader_and_geometry", lambda: geometry_and_files(root, tables, nusc))
    stage("occ_readback", lambda: occ_readback(root, tables))
    stage("temporal_contract", lambda: temporal_contract(tables, output))
    stage("model_index_gap", lambda: model_index_gap(root))
    stage("visualization", lambda: visualize(root, tables, nusc, output))
    report["dataset_checks_passed"] = all(value["status"] == "passed" for value in report["stages"].values())
    report["status"] = "dataset_validated_model_training_pending" if report["dataset_checks_passed"] else "validation_failed"
    write_json(output / "validation.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--version", default="v1.0-trainval")
    args = parser.parse_args()
    result = run(args)
    print(json.dumps({"status": result.get("status", "validation_failed"), "receipt": str(args.output_dir / "validation.json"),
                      "end_to_end_training_accepted": False}), flush=True)
    raise SystemExit(0 if result.get("dataset_checks_passed") else 1)


if __name__ == "__main__":
    main()
