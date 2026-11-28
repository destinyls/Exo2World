#!/usr/bin/env python3
"""Validate synchronized condition streams and build OCC/Box overlay videos."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
from pathlib import Path

import cv2
import numpy as np

from check_gt_occ_box_alignment import box_foreground, contour_overlay

CAMERAS = ("CAM_FRONT", "CAM_RIGHT", "CAM_BACK", "CAM_LEFT")
WIDTH, HEIGHT, FPS, FRAMES = 1280, 704, 10, 81


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def overlay(occ: np.ndarray, box: np.ndarray) -> np.ndarray:
    if occ.shape != box.shape:
        raise ValueError("OCC and Box frames must have identical shapes")
    return contour_overlay(occ, box, np.zeros(occ.shape[:2], dtype=bool), box_foreground(box))


def writer(path: Path, size: tuple[int, int]) -> cv2.VideoWriter:
    result = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"avc1"), FPS, size)
    if not result.isOpened():
        raise RuntimeError(f"H.264 encoder unavailable: {path}")
    return result


def panel(image: np.ndarray, title: str, width: int) -> np.ndarray:
    resized = cv2.resize(image, (width, round(width * HEIGHT / WIDTH)), interpolation=cv2.INTER_AREA)
    header = np.full((32, width, 3), 246, dtype=np.uint8)
    cv2.putText(header, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 45, 48), 1, cv2.LINE_AA)
    return np.vstack((header, resized))


def validate_media(path: Path, width: int, height: int) -> dict:
    cap = cv2.VideoCapture(str(path))
    count = 0
    try:
        if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS) - FPS) > 0.05:
            raise ValueError(f"Invalid media/FPS: {path}")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape != (height, width, 3):
                raise ValueError(f"Unexpected decoded frame size: {path}")
            count += 1
        if count != FRAMES:
            raise ValueError(f"Expected {FRAMES} decoded frames, got {count}: {path}")
    finally:
        cap.release()
    return {"file": path.name, "sha256": digest(path), "frames": count, "width": width, "height": height, "fps": FPS}


def write_page(output: Path, row: dict) -> None:
    tabs = "".join(
        f'<button role="tab" data-camera="{camera}" aria-selected="{str(i == 0).lower()}">{camera[4:]}</button>'
        for i, camera in enumerate(CAMERAS)
    )
    page = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><link rel="icon" href="data:,">
<title>Virtual OCC / Box</title><style>
*{box-sizing:border-box}body{margin:0;background:#f3f5f6;color:#20272b;font:14px/1.5 system-ui,sans-serif;letter-spacing:0}
header{background:white;border-bottom:1px solid #d6dde0;padding:24px}header>div,main{max-width:1380px;margin:auto}
h1{font-size:24px;margin:0 0 10px}h2{font-size:17px;margin:0 0 12px}.facts{display:flex;gap:8px 24px;flex-wrap:wrap;color:#536168}
main{padding:24px}section{padding-bottom:28px}.tabs{display:flex;gap:4px;margin-bottom:14px}.tabs button{border:1px solid #c8d1d5;background:white;padding:8px 18px;border-radius:4px;color:#44525a;cursor:pointer;font:inherit}.tabs button[aria-selected=true]{background:#126e61;color:white;border-color:#126e61}
video{display:block;width:100%;aspect-ratio:1920/384;background:#e3e8ea;object-fit:contain;border:1px solid #cbd4d8;border-radius:4px}video.combined{aspect-ratio:1280/704}.overview{aspect-ratio:960/832}a{color:#126e61}footer{display:flex;gap:20px;flex-wrap:wrap;border-top:1px solid #d2dade;padding-top:16px}.scene{overflow-wrap:anywhere}.modes{display:flex;gap:4px;align-items:center;margin-bottom:12px}.modes button{border:1px solid #c8d1d5;background:white;padding:6px 14px;border-radius:4px;font:inherit;cursor:pointer}.modes button[aria-pressed=true]{background:#e5eeec;border-color:#126e61;color:#126e61}.modes output{margin-left:auto;font-variant-numeric:tabular-nums;color:#536168}
@media(max-width:600px){header,main{padding:16px}h1{font-size:21px}.tabs{display:grid;grid-template-columns:repeat(4,minmax(0,1fr))}.tabs button{padding:8px 0}}
</style></head><body><header><div><h1>Virtual OCC / Box Gaussian</h1><div class="facts"><span class="scene">__SCENE__</span><span>training_1280</span><span>1280 x 704 / 81 frames / 10 fps</span></div></div></header>
<main><section><div class="tabs" role="tablist" aria-label="Camera">__TABS__</div><div class="modes" role="group" aria-label="View"><button data-mode="comparison" aria-pressed="true">OCC / Box / Overlay</button><button data-mode="overlay" aria-pressed="false">Overlay</button><output id="frame">FRAME 01 / 81</output></div><video id="view" src="media/CAM_FRONT_comparison.mp4" poster="media/CAM_FRONT_comparison.jpg" controls playsinline preload="metadata"></video></section>
<section><h2>Four-Camera Overview</h2><video class="overview" src="media/overview.mp4" poster="overview.jpg" controls playsinline preload="metadata"></video></section>
<footer><a href="validation.json">Validation</a><a href="source_metadata.json">Scene metadata</a><a id="overlay" href="media/CAM_FRONT_overlay.mp4">OCC + Box</a></footer></main>
<script>const video=document.querySelector('#view');let camera='CAM_FRONT',mode='comparison';function loadView(){
const time=video.currentTime,playing=!video.paused;video.pause();
video.classList.toggle('combined',mode==='overlay');video.poster=mode==='comparison'?`media/${camera}_comparison.jpg`:'';video.src=`media/${camera}_${mode}.mp4`;document.querySelector('#overlay').href=`media/${camera}_overlay.mp4`;
video.addEventListener('loadedmetadata',()=>{video.currentTime=Math.min(time,Math.max(0,video.duration-0.01));if(playing)video.play().catch(()=>{});},{once:true});
}document.querySelectorAll('[role=tab]').forEach(button=>button.addEventListener('click',()=>{
camera=button.dataset.camera;document.querySelectorAll('[role=tab]').forEach(b=>b.setAttribute('aria-selected',String(b===button)));loadView();
}));document.querySelectorAll('[data-mode]').forEach(button=>button.addEventListener('click',()=>{
mode=button.dataset.mode;document.querySelectorAll('[data-mode]').forEach(b=>b.setAttribute('aria-pressed',String(b===button)));loadView();
}));video.addEventListener('timeupdate',()=>{document.querySelector('#frame').textContent=`FRAME ${String(Math.min(81,Math.floor(video.currentTime*10)+1)).padStart(2,'0')} / 81`;});</script></body></html>"""
    page = page.replace("__TABS__", tabs).replace("__SCENE__", html.escape(row.get("scene_name", "Virtual scene")))
    (output / "index.html").write_text(page, encoding="utf-8")


def build(input_dir: Path, metadata: Path, output: Path, sample: int = 0) -> None:
    row = json.loads(metadata.read_text())[sample]
    if row.get("camera_names") != list(CAMERAS) or row.get("condition_profile") != "training_1280":
        raise ValueError("Expected four ordered cameras with an explicit training_1280 profile")
    if row.get("condition_rendering") != "target_intrinsics_direct":
        raise ValueError("Expected target-intrinsics direct rendering, not resized native conditions")
    tokens = row.get("frame_tokens", [])
    if len(tokens) != FRAMES or len(set(tokens)) != FRAMES:
        raise ValueError("Expected 81 unique ordered frame tokens")
    inputs = {}
    records = []
    for camera in CAMERAS:
        paths = [input_dir / row[f"control_file_path_{camera}"], input_dir / row[f"box_control_file_path_{camera}"]]
        records.extend(validate_media(path, WIDTH, HEIGHT) for path in paths)
        inputs[camera] = paths
    output.mkdir(parents=True, exist_ok=False)
    media = output / "media"
    media.mkdir()
    (output / "source_metadata.json").write_text(json.dumps([row], indent=2) + "\n")
    readers = {camera: [cv2.VideoCapture(str(p)) for p in paths] for camera, paths in inputs.items()}
    writers = {}
    try:
        for camera in CAMERAS:
            writers[f"{camera}_overlay"] = writer(media / f"{camera}_overlay.mp4", (WIDTH, HEIGHT))
            writers[f"{camera}_comparison"] = writer(media / f"{camera}_comparison.mp4", (1920, 384))
        writers["overview"] = writer(media / "overview.mp4", (960, 832))
        for frame_index in range(FRAMES):
            overview_rows = []
            for camera, caps in readers.items():
                frames = [cap.read() for cap in caps]
                if not all(ok for ok, _ in frames):
                    raise ValueError(f"Frame missing: {camera}/{frame_index}")
                occ, box = [image for _, image in frames]
                combined = overlay(occ, box)
                images = (occ, box, combined)
                titles = ("Semantic OCC", "Box Gaussian", "OCC + Box / red outline")
                comparison = np.hstack([panel(image, title, 640) for image, title in zip(images, titles)])
                writers[f"{camera}_overlay"].write(combined)
                writers[f"{camera}_comparison"].write(comparison)
                overview_rows.append(np.hstack([panel(image, f"{camera[4:]} / {title}", 320) for image, title in zip(images, titles)]))
                if frame_index in (0, 40, 80):
                    target = media / f"{camera}_frame{frame_index:03d}.jpg"
                    if not cv2.imwrite(str(target), comparison):
                        raise OSError(target)
                if frame_index == 40:
                    cv2.imwrite(str(media / f"{camera}_comparison.jpg"), comparison)
            overview = np.vstack(overview_rows)
            writers["overview"].write(overview)
            if frame_index == 40:
                cv2.imwrite(str(output / "overview.jpg"), overview)
    finally:
        for value in writers.values():
            value.release()
        for caps in readers.values():
            for cap in caps:
                cap.release()
    outputs = []
    for name in writers:
        size = (960, 832) if name == "overview" else ((WIDTH, HEIGHT) if name.endswith("_overlay") else (1920, 384))
        outputs.append(validate_media(media / f"{name}.mp4", *size))
    receipt = {"inputs": records, "outputs": outputs, "profile": "training_1280",
               "scene_token": row.get("scene_token"), "source_metadata_sha256": digest(metadata),
               "frame_tokens": tokens,
               "synchronization": "same frame index; no interpolation, padding or geometric registration",
               "overlay": "Box foreground blended at 28 percent on OCC; red Box contours; visualization only",
               "quality_claim": "qualitative alignment inspection, not equality to historical training pixels"}
    (output / "validation.json").write_text(json.dumps(receipt, indent=2) + "\n")
    write_page(output, row)
    print(json.dumps({"viewer": str(output / "index.html"), "source_videos": len(records), "frames_each": FRAMES}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample", type=int, default=0)
    args = parser.parse_args()
    build(args.input_dir.resolve(), args.metadata.resolve(), args.output.resolve(), args.sample)
