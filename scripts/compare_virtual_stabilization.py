#!/usr/bin/env python3
"""Build a synchronized pose-stabilization A/B viewer and diagnostic metrics."""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from visualize_occ_box_conditions import CAMERAS, FRAMES, overlay, panel, validate_media, writer
from visualize_virtual_inference import verify_scene

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "occ_render/data_processing/refine_occ005"))
from occ005_constants import SEMANTIC_COLORS
from stabilize_virtual_stationary import reference_index, rotation_matrix
from audit_virtual_stationary import pose_is_exactly_constant
from prepare_virtual_conditions import digest

FIXED_SETTINGS = ("checkpoint", "checkpoint_checksum_manifest_sha256", "code_manifest_sha256", "seed",
                  "num_frames", "num_inference_steps", "guidance_scale", "shift", "dtype", "memory_mode",
                  "prompt_condition", "gaussian_scale", "gaussian_opacity", "alpha_threshold", "max_points",
                  "condition_resolution", "condition_profile", "render_source_sha256")


def pose_chart(original: Path, target: Path, corrected: Path | None = None) -> dict:
    poses = json.loads(original.read_text())
    index, bounds = reference_index(poses, .25, 5)
    positions = np.asarray([p["translation"] for p in poses])
    reference = rotation_matrix(poses[index])
    matrices = np.stack([rotation_matrix(p) for p in poses])
    from scipy.spatial.transform import Rotation
    angles = np.degrees(Rotation.from_matrix(reference.T @ matrices).magnitude())
    values = [*(positions - positions[index]).T, angles]
    result = {"anchor_frame_index": index, **bounds, "after_pose_verification": "not_provided"}
    after_values = [np.zeros(len(poses)) for _ in values]
    if corrected is not None:
        after = json.loads(corrected.read_text())
        if len(after) != len(poses) or any((a["token"], a["timestamp"]) != (b["token"], b["timestamp"])
                                          for a, b in zip(poses, after)):
            raise ValueError("Corrected poses must match original frame tokens and timestamps")
        _, after_bounds = reference_index(after, .25, 5, enforce_bounds=False)
        after_positions = np.asarray([p["translation"] for p in after])
        after_rotations = np.stack([rotation_matrix(p) for p in after])
        after_angles = np.degrees(Rotation.from_matrix(reference.T @ after_rotations).magnitude())
        after_values = [*(after_positions - positions[index]).T, after_angles]
        exactly_constant = pose_is_exactly_constant(after)
        result.update(after_pose_verification="actual_pose_file", after_pose_sha256=digest(corrected),
                      after_exact_pose_constant=exactly_constant,
                      after_translation_range_xyz_m=np.ptp(after_positions, axis=0).tolist(),
                      after_rotation_from_anchor_deg=0.0 if exactly_constant else after_bounds["max_rotation_from_anchor_deg"])
    names = ("X offset / m", "Y offset / m", "Z offset / m", "Rotation from anchor / deg")
    canvas = np.full((704, 1280, 3), 249, dtype=np.uint8)
    for i, (series, after_series, name) in enumerate(zip(values, after_values, names)):
        left, top = 70 + (i % 2) * 630, 65 + (i // 2) * 330
        low, high = min(float(series.min()), float(after_series.min()), 0), max(float(series.max()), float(after_series.max()), 0)
        extent = max(high - low, .0001)
        low, high = low - extent * .1, high + extent * .1
        def pixels(y):
            return np.column_stack((np.linspace(left, left + 510, len(y)),
                                    top + 220 - (y - low) / (high - low) * 200)).round().astype(np.int32)
        for tick in np.linspace(low, high, 5):
            line_y = int(pixels(np.full(len(series), tick))[0, 1])
            cv2.line(canvas, (left, line_y), (left + 510, line_y), (220, 225, 228), 1)
            cv2.putText(canvas, f"{tick:.4f}", (left - 60, line_y + 4), cv2.FONT_HERSHEY_SIMPLEX, .35, (90, 95, 100), 1)
        cv2.polylines(canvas, [pixels(series)], False, (140, 100, 35), 2, cv2.LINE_AA)
        cv2.polylines(canvas, [pixels(after_series)], False, (50, 130, 30), 2, cv2.LINE_AA)
        cv2.putText(canvas, name, (left, top), cv2.FONT_HERSHEY_SIMPLEX, .5, (35, 45, 50), 1, cv2.LINE_AA)
        legend = "Original / Corrected poses" if corrected else "Original / Reference = 0 (unverified)"
        cv2.putText(canvas, legend, (left, top + 265), cv2.FONT_HERSHEY_SIMPLEX, .45, (65, 80, 85), 1)
        cv2.putText(canvas, "0 s", (left, top + 243), cv2.FONT_HERSHEY_SIMPLEX, .4, (65, 80, 85), 1)
        cv2.putText(canvas, "8 s", (left + 485, top + 243), cv2.FONT_HERSHEY_SIMPLEX, .4, (65, 80, 85), 1)
    if not cv2.imwrite(str(target), canvas):
        raise RuntimeError("Could not save pose chart")
    return result


def labels(frame: np.ndarray) -> np.ndarray:
    pixels = frame[::4, ::4].astype(np.float32)
    colors = SEMANTIC_COLORS[:17, ::-1].astype(np.float32)
    distances = ((pixels[:, :, None] - colors) ** 2).sum(axis=-1)
    result = distances.argmin(axis=-1).astype(np.uint8)
    result[pixels.max(axis=-1) < 30] = 0
    return result


def background_mask(previous: list[np.ndarray], current: list[np.ndarray]) -> np.ndarray:
    arrays = previous + current
    dynamic = np.logical_or.reduce([(value >= 1) & (value <= 10) for value in arrays])
    dynamic = cv2.dilate(dynamic.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    static = np.logical_or.reduce([(value >= 11) & (value <= 16) for value in arrays])
    return static & ~dynamic


def compare_frames(previous: list[np.ndarray], current: list[np.ndarray]) -> dict:
    mask = background_mask(previous, current)
    denominator = int(mask.sum())
    return {"background_pixels": denominator,
            "before_changed": int(((previous[0] != current[0]) & mask).sum()),
            "after_changed": int(((previous[1] != current[1]) & mask).sum())}


def build(before: Path, after: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(output)
    manifests, records = zip(*(verify_scene(path) for path in (before, after)))
    for key in FIXED_SETTINGS:
        if manifests[0][key] != manifests[1][key]:
            raise ValueError(f"Not a controlled A/B: {key}")
    for key in ("text", "frame_tokens", "scene_name", "camera_names", "image_preprocess"):
        if manifests[0]["metadata_row"][key] != manifests[1]["metadata_row"][key]:
            raise ValueError(f"Not matching source frames/prompt: {key}")
    output.mkdir(parents=True)
    media = output / "media"
    media.mkdir()
    metrics, encoded = {}, []
    for camera in CAMERAS:
        readers = []
        for path, manifest in zip((before, after), manifests):
            row = manifest["metadata_row"]
            readers.append([cv2.VideoCapture(str(p)) for p in (
                path / "conditions" / row["control_file_path_" + camera],
                path / "conditions" / row["box_control_file_path_" + camera],
                path / "output/sample_000000" / f"{camera}.mp4")])
        writers = {kind: writer(media / f"{camera}_{kind}.mp4", (2560, 768) if kind == "all" else (1280, 384))
                   for kind in ("generated", "occ", "box", "overlay", "all")}
        pairs, previous = [], None
        try:
            for index in range(FRAMES):
                frames = []
                for group in readers:
                    images = []
                    for cap in group:
                        ok, image = cap.read()
                        if not ok:
                            raise ValueError(f"Missing frame {index}: {camera}")
                        images.append(image)
                    frames.append(images)
                classes = [labels(group[0]) for group in frames]
                if previous is not None:
                    pairs.append(dict(compare_frames(previous, classes), frame_pair=[index - 1, index]))
                previous = classes
                overlaid = [overlay(group[0], group[1]) for group in frames]
                streams = {"generated": [group[2] for group in frames], "occ": [group[0] for group in frames],
                           "box": [group[1] for group in frames], "overlay": overlaid}
                composites = {kind: np.hstack([panel(image, title, 640) for image, title in
                                               zip(images, ("Original", "Pose locked"))])
                              for kind, images in streams.items()}
                composites["all"] = np.vstack([
                    np.hstack([panel(image, f"{title} / {kind}", 640) for image, kind in
                               zip((group[0], group[1], overlaid[i], group[2]),
                                   ("OCC", "Box", "OCC + Box", "Generated RGB"))])
                    for i, (group, title) in enumerate(zip(frames, ("Original", "Pose locked")))])
                for kind, composite in composites.items():
                    writers[kind].write(composite)
                    if index in (0, 40, 70, 80):
                        cv2.imwrite(str(media / f"{camera}_{kind}_frame{index+1:03d}.jpg"), composite)
        finally:
            for item in writers.values():
                item.release()
            for group in readers:
                for cap in group:
                    cap.release()
        denominator = sum(pair["background_pixels"] for pair in pairs)
        metrics[camera] = {"before_background_change_pct": 100 * sum(p["before_changed"] for p in pairs) / max(denominator, 1),
                           "after_background_change_pct": 100 * sum(p["after_changed"] for p in pairs) / max(denominator, 1),
                           "background_pixel_pairs": denominator, "adjacent_pairs": pairs}
        for kind in writers:
            encoded.append(validate_media(media / f"{camera}_{kind}.mp4", 2560 if kind == "all" else 1280,
                                          768 if kind == "all" else 384))
    report = {"schema_version": 1, "scene_name": manifests[0]["metadata_row"]["scene_name"],
              "before_scene": str(before.resolve()), "after_scene": str(after.resolve()),
              "ab_unchanged_settings": list(FIXED_SETTINGS), "metrics": metrics,
              "metric_definition": "Palette-decoded OCC adjacent-label change; common static mask across both runs; "
                                   "stride 4; static union (11..16) including appearance/disappearance; "
                                   "exclude 9x9-dilated dynamic union (1..10); not RGB quality or GT",
              "input_video_count": sum(len(r) for r in records), "comparison_videos": encoded,
              "gt_rgb_available": False}
    pose_path = after.parent.parent / "original_ego_pose.json"
    if pose_path.is_file():
        corrected_path = after.parent.parent / "corrected_ego_pose.json"
        report["pose_summary"] = pose_chart(pose_path, media / "ego_pose.png",
                                             corrected_path if corrected_path.is_file() else None)
    (output / "comparison_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    write_page(output, report)
    return report


def write_page(output: Path, report: dict) -> None:
    tabs = ''.join(f'<button role="tab" data-camera="{c}" aria-selected="{str(i == 0).lower()}">{c[4:]}</button>'
                   for i, c in enumerate(CAMERAS))
    rows = ''.join(f'<tr><th>{camera[4:]}</th><td>{values["before_background_change_pct"]:.4f}%</td>'
                   f'<td>{values["after_background_change_pct"]:.4f}%</td></tr>' for camera, values in report['metrics'].items())
    page = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="icon" href="data:,"><title>Stationary Pose A/B</title><style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f7;color:#20292d;font:14px/1.5 system-ui,sans-serif;letter-spacing:0}
header{background:white;border-bottom:1px solid #d4dce0;padding:22px 28px}header>div,main{max-width:1440px;margin:auto}
h1{font-size:24px;margin:0 0 8px}.facts{display:flex;gap:8px 24px;flex-wrap:wrap;color:#59666c}.scene{overflow-wrap:anywhere}
main{padding:24px 28px}section{margin:0 0 28px}.toolbar{display:flex;gap:16px;justify-content:space-between;align-items:center;flex-wrap:wrap;margin-bottom:14px}
.tabs{display:flex;gap:4px;flex-wrap:wrap}button{font:inherit;border:1px solid #c2cdd3;background:white;color:#34464e;cursor:pointer;padding:7px 14px;border-radius:4px}
button[aria-selected=true],button[aria-pressed=true]{background:#126a58;color:white;border-color:#126a58}video{display:block;width:100%;aspect-ratio:1280/384;object-fit:contain;background:#e0e5e7;border:1px solid #cbd5da}
video.all{aspect-ratio:2560/768}h2{font-size:17px;margin:0 0 10px}table{border-collapse:collapse;width:min(100%,650px);background:white}td,th{padding:9px 14px;text-align:left;border-bottom:1px solid #dde4e7;font-variant-numeric:tabular-nums}
footer{display:flex;gap:24px;border-top:1px solid #d6dfe3;padding-top:16px;flex-wrap:wrap}a{color:#126a58}output{font-variant-numeric:tabular-nums;color:#5c6b72}img{display:block;width:min(100%,1280px);height:auto}
@media(max-width:600px){header,main{padding:16px}h1{font-size:21px}.toolbar{gap:10px}.tabs{width:100%;display:grid;grid-auto-flow:column;grid-auto-columns:minmax(0,1fr)}.tabs[role=group]{display:flex;flex-wrap:wrap}.tabs[role=group] button{padding:7px 10px}button{padding:7px 4px;font-size:12px}video{min-height:170px}.facts{font-size:12px}}
</style></head><body><header><div><h1>Stationary Pose A/B</h1><div class="facts"><span class="scene">__SCENE__</span><span>checkpoint-12000 / Prompt-On</span><span>81 frames / 10 fps / 50 steps / seed 43</span></div></div></header>
<main><section><div class="toolbar"><div class="tabs" role="tablist" aria-label="Camera">__TABS__</div><output id="frame">FRAME 01 / 81</output></div>
<div class="toolbar"><div class="tabs" role="group" aria-label="Stream"><button data-mode="generated" aria-pressed="true">Generated RGB</button><button data-mode="occ" aria-pressed="false">OCC</button><button data-mode="box" aria-pressed="false">Box</button><button data-mode="overlay" aria-pressed="false">OCC + Box</button><button data-mode="all" aria-pressed="false">All</button></div></div>
<video id="view" src="media/CAM_FRONT_generated.mp4" poster="media/CAM_FRONT_generated_frame041.jpg" controls playsinline preload="auto"></video></section>
<section><h2>Static Background Change</h2><table><thead><tr><th>Camera</th><th>Original</th><th>Pose Locked</th></tr></thead><tbody>__ROWS__</tbody></table></section>
__POSE__
<footer><a href="comparison_report.json">Comparison Report</a><a href="../source/scene000/inference_manifest.json">Inference Manifest</a><a href="../stabilization_manifest.json">Data Manifest</a></footer></main>
<script>const video=document.querySelector('#view');let camera='CAM_FRONT',mode='generated';
let changing=false,revision=0,resumeTime=0,resumePlaying=false;
function change(){
if(!changing){resumeTime=video.currentTime;resumePlaying=!video.paused;}
changing=true;const current=++revision;const url=new URL(`media/${camera}_${mode}.mp4`,document.baseURI).href;
video.pause();video.setAttribute('aria-busy','true');video.classList.toggle('all',mode==='all');video.poster=`media/${camera}_${mode}_frame041.jpg`;
video.onloadedmetadata=()=>{
if(current!==revision||video.currentSrc!==url)return;
const target=Math.min(resumeTime,Math.max(0,video.duration-.01));
const restored=()=>{if(current!==revision||video.currentSrc!==url||video.seeking||Math.abs(video.currentTime-target)>.02)return;
video.onseeked=null;changing=false;video.setAttribute('aria-busy','false');if(resumePlaying)video.play().catch(()=>{});};
video.onseeked=restored;video.currentTime=target;if(target===0)restored();};
video.src=url;}
document.querySelectorAll('[data-camera]').forEach(b=>b.onclick=()=>{camera=b.dataset.camera;document.querySelectorAll('[data-camera]').forEach(x=>x.setAttribute('aria-selected',String(x===b)));change();});
document.querySelectorAll('[data-mode]').forEach(b=>b.onclick=()=>{mode=b.dataset.mode;document.querySelectorAll('[data-mode]').forEach(x=>x.setAttribute('aria-pressed',String(x===b)));change();});
video.ontimeupdate=()=>{if(!changing)document.querySelector('#frame').textContent=`FRAME ${String(Math.min(81,Math.floor(video.currentTime*10)+1)).padStart(2,'0')} / 81`;};
</script></body></html>"""
    (output / "index.html").write_text(page.replace('__TABS__', tabs).replace('__ROWS__', rows)
                                       .replace('__SCENE__', html.escape(report['scene_name']))
                                       .replace('__POSE__', '<section><h2>Ego Pose</h2><img src="media/ego_pose.png" alt="Original and stabilized ego pose"></section>'
                                                if report.get('pose_summary') else ''), encoding='utf-8')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = build(args.before, args.after, args.output_dir)
    print(json.dumps({camera: {key: value for key, value in metric.items() if key != "adjacent_pairs"}
                      for camera, metric in report["metrics"].items()}, indent=2))


if __name__ == "__main__":
    main()
