#!/usr/bin/env python3
"""Validate Box Gaussian against existing videos using verified GT frame tokens.

The legacy1600 variant reproduces an old intrinsic-scaling formula only for
diagnosis. It never changes the production renderer or dataset calibration.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from validate_gt_occ_conditions import digest, save_image, video_frame


def box_metrics(reference: np.ndarray, candidate: np.ndarray, threshold: int = 16) -> dict:
    if reference.shape != candidate.shape:
        raise ValueError("Metrics require equal image shapes")
    ref_mask = (255 - reference.min(axis=2)) > threshold
    mask = (255 - candidate.min(axis=2)) > threshold
    union, intersection = ref_mask | mask, ref_mask & mask
    error = np.abs(reference.astype(np.float64) - candidate)
    union_count, intersection_count = int(union.sum()), int(intersection.sum())
    return {
        "threshold_from_white": threshold,
        "reference_foreground_pixels": int(ref_mask.sum()),
        "candidate_foreground_pixels": int(mask.sum()),
        "union_pixels": union_count, "intersection_pixels": intersection_count,
        "foreground_iou": intersection_count / union_count if union_count else None,
        "global_rgb_mae": float(error.mean()),
        "foreground_rgb_mae": float(error[union].mean()) if union_count else None,
        "overlap_rgb_mae": float(error[intersection].mean()) if intersection_count else None,
    }


def foreground_diff(reference: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    a, b = (255 - reference.min(2)) > 16, (255 - candidate.min(2)) > 16
    frame = np.zeros_like(reference)
    frame[a & b] = (125, 125, 125)
    frame[a & ~b] = (60, 65, 235)
    frame[b & ~a] = (235, 190, 35)
    return frame


def rgb_overlay(rgb: np.ndarray, condition: np.ndarray) -> np.ndarray:
    mask = (255 - condition.min(2)) > 16
    result = rgb.copy()
    result[mask] = (rgb[mask] * 0.55 + condition[mask] * 0.45).astype(np.uint8)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--occ-comparison", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    opts = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "occ_render/data_processing"))
    import render_single_frame_box_gaussian as renderer
    from exo2world_geometry import preprocess_frame
    from instance_ellipsoid_renderer import render_nuscenes_camera_ellipsoid_frame
    from nuscenes.nuscenes import NuScenes

    parent_manifest = opts.occ_comparison / "manifest.json"
    parent_results = opts.occ_comparison / "results.json"
    parent = json.loads(parent_manifest.read_text())
    cases = json.loads(parent_results.read_text())["results"]
    dataset, reference_dir = Path(parent["dataset"]), Path(parent["reference"])
    metadata = reference_dir / "meta_single_frame_occ_box_prompt.json"
    if digest(metadata) != parent["reference_metadata_sha256"]:
        raise ValueError("Reference metadata changed since frame identity verification")
    rows = json.loads(metadata.read_text())
    previous = sys.argv
    try:
        sys.argv = [previous[0]]
        args = renderer.parse_args()
    finally:
        sys.argv = previous
    native_cfg = renderer.render_config(args, 1920, 1080)
    historical_cfg = renderer.render_config(args, 1280, 704)
    nusc = NuScenes(version="v1.0-trainval", dataroot=str(dataset), verbose=False)
    opts.output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": str(dataset), "reference": str(reference_dir),
        "parent_manifest_sha256": digest(parent_manifest),
        "parent_results_sha256": digest(parent_results),
        "source_frame_checks": "Every sample/camera token and original RGB SHA256 must match the preceding OCC experiment.",
        "render_config": asdict(native_cfg), "compute": "CPU analytic ellipsoid renderer, no GPU job or model inference",
        "code_sha256": {str(p.relative_to(root)): digest(p) for p in (root / "occ_render/data_processing").rglob("*.py")},
        "variants": {
            "current_at_reference_size": "Current1920 calibration -> cover resize1280x720 -> crop8px; render directly1280x704 for geometry control",
            "native_cover": "Current native1920 render ->1280x720 -> crop8px",
            "native_direct": "Current native1920 render -> direct1280x704 model resize",
            "legacy1600_diagnostic": "Old source1600x900 formula: diag(1280/1600,704/900,1) @ K; diagnostic only",
        },
        "foreground_thresholds": [8, 16, 32],
        "notes": ["White background is excluded from foreground IoU; empty-empty views have no IoU, not perfect scores.", "Reference is lossy MP4 with continuous frontness/depth shading; semantic-palette class accuracy is inappropriate here.", "No source calibration or inference preprocessing is modified."],
    }
    (opts.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    results = []
    for case in cases:
        token, camera = case["sample_token"], case["camera"]
        sample = nusc.get("sample", token)
        sd_token = sample["data"][camera]
        if sd_token != case["sample_data_token"] or sample["scene_token"] != case["scene_token"]:
            raise ValueError("Source sample identity changed")
        sd = nusc.get("sample_data", sd_token)
        if (sd["width"], sd["height"]) != (1920, 1080):
            raise ValueError("GT camera is not native1920x1080")
        rgb_path = Path(nusc.get_sample_data_path(sd_token))
        if digest(rgb_path) != case["source_rgb_sha256"]:
            raise ValueError("GT RGB changed since frame verification")
        ref_path = reference_dir / rows[case["row"]][f"box_control_file_path_{camera}"]
        reference = video_frame(ref_path, case["frame"])
        if reference.shape[:2] != (704, 1280):
            raise ValueError("Unexpected reference Box video dimensions")
        item = {"token": token, "cams": {camera: {"sample_data_token": sd_token}}}
        def render_current(config):
            rgb = renderer.render_box_condition_frame(item, camera, config, None, None, None, box_source="nuscenes", nusc=nusc)
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        native = render_current(native_cfg)
        same_size = render_current(historical_cfg)
        _, boxes, intrinsic = nusc.get_sample_data(sd_token)
        legacy_k = np.asarray(intrinsic, dtype=np.float64).copy()
        legacy_k[0] *= 1280 / 1600
        legacy_k[1] *= 704 / 900
        legacy = render_nuscenes_camera_ellipsoid_frame(boxes, legacy_k, historical_cfg, source_width=1280, source_height=704)
        variants = {
            "current_at_reference_size": same_size,
            "native_cover": preprocess_frame(native),
            "native_direct": cv2.resize(native, (1280, 704)),
            "legacy1600_diagnostic": cv2.cvtColor(legacy, cv2.COLOR_RGB2BGR),
        }
        directory = opts.output / case["directory"]
        directory.mkdir()
        source_rgb = cv2.imread(str(rgb_path))
        if source_rgb is None or source_rgb.shape[:2] != (1080, 1920):
            raise ValueError("Invalid native RGB image")
        rgb = preprocess_frame(source_rgb)
        save_image(directory / "current_native.png", native)
        save_image(directory / "reference.png", reference)
        save_image(directory / "rgb_reference_overlay.jpg", rgb_overlay(rgb, reference))
        save_image(directory / "rgb_current_overlay.jpg", rgb_overlay(rgb, variants["native_cover"]))
        record = {key: case[key] for key in ["row", "frame", "camera", "scene_name", "scene_token", "sample_token", "sample_data_token", "directory"]}
        record.update(reference_video=str(ref_path), reference_sha256=digest(ref_path), rgb_sha256=digest(rgb_path), native_K=np.asarray(intrinsic).tolist(), legacy_K=legacy_k.tolist(), boxes=[{"token": b.token, "name": b.name, "center_camera": b.center.tolist(), "wlh": b.wlh.tolist(), "rotation_camera": b.orientation.elements.tolist()} for b in boxes], metrics={})
        for name, image in variants.items():
            values = box_metrics(reference, image)
            values["threshold_sensitivity"] = {str(t): box_metrics(reference, image, t)["foreground_iou"] for t in (8, 32)}
            record["metrics"][name] = values
            save_image(directory / f"{name}.png", image)
            save_image(directory / f"{name}_diff.png", foreground_diff(reference, image))
        (directory / "metrics.json").write_text(json.dumps(record, indent=2) + "\n")
        results.append(record)
        print(json.dumps({"done": len(results), "view": directory.name, "iou_current": record["metrics"]["current_at_reference_size"]["foreground_iou"], "iou_legacy": record["metrics"]["legacy1600_diagnostic"]["foreground_iou"]}), flush=True)
    summary = {"views": len(results), "aggregate": {}, "results": results}
    for name in manifest["variants"]:
        ms = [r["metrics"][name] for r in results]
        nonempty = [m for m in ms if m["union_pixels"]]
        total_union = sum(m["union_pixels"] for m in ms)
        summary["aggregate"][name] = {
            "nonempty_views": len(nonempty), "both_empty_views": len(ms) - len(nonempty),
            "mean_foreground_iou": float(np.mean([m["foreground_iou"] for m in nonempty])) if nonempty else None,
            "pooled_foreground_iou": sum(m["intersection_pixels"] for m in ms) / total_union if total_union else None,
            "mean_foreground_rgb_mae": float(np.mean([m["foreground_rgb_mae"] for m in nonempty])) if nonempty else None,
            "mean_global_rgb_mae": float(np.mean([m["global_rgb_mae"] for m in ms])),
            "mean_overlap_rgb_mae": float(np.mean([m["overlap_rgb_mae"] for m in ms if m["overlap_rgb_mae"] is not None])),
        }
    (opts.output / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    files = [p for p in opts.output.rglob("*") if p.is_file()]
    (opts.output / "SHA256SUMS").write_text("".join(f"{digest(p)}  {p.relative_to(opts.output)}\n" for p in sorted(files)))
    print(json.dumps({"completed": True, "aggregate": summary["aggregate"]}), flush=True)


if __name__ == "__main__":
    main()
