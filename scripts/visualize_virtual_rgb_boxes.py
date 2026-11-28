#!/usr/bin/env python3
"""Export bounded, native-calibration box projections from generated nuScenes RGB."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

CAMERAS = ("CAM_FRONT", "CAM_RIGHT", "CAM_BACK", "CAM_LEFT")
WIDTH, HEIGHT, FPS, FRAMES = 1280, 704, 10, 81
COLORS = {"vehicle": (100, 220, 65), "human": (210, 100, 235), "cycle": (230, 210, 60),
          "other": (40, 190, 245)}


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def scene_identity(scene: dict) -> str:
    return scene["name"].split("_virtual_", 1)[0]


def select_scenes(scenes: list[dict], splits: dict, count: int = 6) -> list[dict]:
    if count != 6:
        raise ValueError("This preview selects exactly six scenes, two per split")
    chosen, identities = [], set()
    for split in ("train", "val", "test"):
        members = set(splits[split])
        candidates = sorted((s for s in scenes if s["name"] in members), key=lambda s: s["name"])
        for fraction in (1 / 3, 2 / 3):
            start = min(int(len(candidates) * fraction), len(candidates) - 1)
            options = candidates[start:] + candidates[:start]
            scene = next((s for s in options if scene_identity(s) not in identities), None)
            if scene is None:
                raise ValueError(f"Not enough distinct source scenes in {split}")
            chosen.append({**scene, "split": split})
            identities.add(scene_identity(scene))
    return chosen


def scene_samples(nusc, scene: dict) -> list[dict]:
    rows, token, seen = [], scene["first_sample_token"], set()
    while token:
        if token in seen:
            raise ValueError("Cyclic sample chain")
        seen.add(token)
        row = nusc.get("sample", token)
        if row["scene_token"] != scene["token"] or row["prev"] != (rows[-1]["token"] if rows else ""):
            raise ValueError("Sample chain crosses scenes or has invalid prev")
        rows.append(row)
        token = row["next"]
    if len(rows) != FRAMES or rows[-1]["token"] != scene["last_sample_token"]:
        raise ValueError("Expected complete 81-frame scene")
    if any(b["timestamp"] - a["timestamp"] != 100000 for a, b in zip(rows, rows[1:])):
        raise ValueError("Expected exact 10 Hz samples")
    return rows


class Video:
    def __init__(self, path: Path, size: tuple[int, int]):
        import av

        self.av = av
        self.path, self.size, self.count = path, size, 0
        if path.exists():
            raise FileExistsError(path)
        self.container = av.open(str(path), "w", options={"movflags": "+faststart"})
        self.stream = self.container.add_stream("libx264", rate=FPS)
        self.stream.width, self.stream.height = size
        self.stream.pix_fmt = "yuv420p"
        self.stream.options = {"preset": "veryfast", "crf": "20"}
        self.stream.thread_count = 2

    def __enter__(self) -> Video:
        return self

    def write(self, frame: np.ndarray) -> None:
        if frame.shape != (self.size[1], self.size[0], 3) or frame.dtype != np.uint8:
            raise ValueError("Invalid video frame")
        for packet in self.stream.encode(self.av.VideoFrame.from_ndarray(frame, format="bgr24")):
            self.container.mux(packet)
        self.count += 1

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        try:
            for packet in self.stream.encode():
                self.container.mux(packet)
        finally:
            self.container.close()
        if exc_type is None and self.count != FRAMES:
            raise RuntimeError(f"Incomplete video: {self.path}, frames={self.count}")


def validate_video(path: Path, size: tuple[int, int]) -> dict:
    capture, count = cv2.VideoCapture(str(path)), 0
    try:
        if not capture.isOpened() or abs(capture.get(cv2.CAP_PROP_FPS) - FPS) > .01:
            raise ValueError(f"Invalid media/FPS: {path}")
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame.shape != (size[1], size[0], 3):
                raise ValueError(f"Invalid decoded size: {path}")
            count += 1
        if count != FRAMES:
            raise ValueError(f"Expected {FRAMES} frames, got {count}: {path}")
    finally:
        capture.release()
    return {"file": path.name, "sha256": digest(path), "frames": count,
            "width": size[0], "height": size[1], "fps": FPS, "encoding": "h264"}


def box_color(category: str) -> tuple[int, int, int]:
    group = "cycle" if any(s in category for s in ("bicycle", "motorcycle")) else category.split(".")[0]
    return COLORS.get(group, COLORS["other"])


def project_camera(nusc, sample: dict, channel: str) -> tuple[np.ndarray, np.ndarray, dict]:
    from pyquaternion import Quaternion

    sd = nusc.get("sample_data", sample["data"][channel])
    if sd["timestamp"] != sample["timestamp"] or (sd["width"], sd["height"]) != (WIDTH, HEIGHT):
        raise ValueError("Camera/sample timestamp or native size mismatch")
    # get_sample_data already transforms global annotations into this camera frame.
    path, boxes, intrinsic = nusc.get_sample_data(sd["token"])
    rgb = cv2.imread(str(path))
    if rgb is None or rgb.shape != (HEIGHT, WIDTH, 3):
        raise ValueError(f"Invalid native RGB: {path}")
    k = np.asarray(intrinsic, dtype=np.float64)
    if k.shape != (3, 3) or not np.isfinite(k).all():
        raise ValueError("Invalid camera intrinsic")
    calibration = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
    pose = nusc.get("ego_pose", sd["ego_pose_token"])
    ego_r = Quaternion(pose["rotation"]).rotation_matrix
    camera_r = ego_r @ Quaternion(calibration["rotation"]).rotation_matrix
    camera_t = ego_r @ np.asarray(calibration["translation"]) + np.asarray(pose["translation"])
    annotated, errors, tokens = rgb.copy(), [], []
    for box in boxes:
        annotation = nusc.get("sample_annotation", box.token)
        expected = camera_r.T @ (np.asarray(annotation["translation"]) - camera_t)
        error = float(np.linalg.norm(expected - box.center))
        if error > 1e-6 or not np.all(box.corners()[2] > 0.1):
            raise ValueError(f"Invalid camera box transform/visibility: {box.token}, error={error}")
        color = box_color(box.name)
        box.render_cv2(annotated, view=k, normalize=True, colors=(color,) * 3, linewidth=2)
        center = k @ box.center
        center = center[:2] / center[2]
        if 0 <= center[0] < WIDTH and 0 <= center[1] < HEIGHT:
            label = f"{box.name.rsplit('.', 1)[-1]} {annotation['instance_token'][:4]}"
            (width, height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .45, 1)
            x, y = int(np.clip(center[0], 0, WIDTH - width - 8)), int(np.clip(center[1], height + 6, HEIGHT - baseline - 3))
            cv2.rectangle(annotated, (x, y - height - 5), (x + width + 6, y + baseline + 2), (25, 29, 30), -1)
            cv2.putText(annotated, label, (x + 3, y - 1), cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1, cv2.LINE_AA)
        errors.append(error)
        tokens.append(box.token)
    record = {"sample_data_token": sd["token"], "image": sd["filename"], "image_sha256": digest(Path(path)),
              "calibrated_sensor_token": sd["calibrated_sensor_token"], "intrinsic": k.tolist(),
              "visible_annotation_tokens": tokens, "max_center_error_m": max(errors, default=0.0)}
    return rgb, annotated, record


def save_image(path: Path, image: np.ndarray) -> None:
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 94]):
        raise RuntimeError(f"Failed to save {path}")


def render_scene(nusc, scene: dict, output: Path, index: int) -> dict:
    target = output / f"scene{index:03d}"
    target.mkdir()
    samples = scene_samples(nusc, scene)
    frames, positions = [], []
    counts = {camera: 0 for camera in CAMERAS}
    with ExitStack() as stack:
        videos = {camera: stack.enter_context(Video(target / f"{camera}_comparison.mp4", (WIDTH * 2, HEIGHT))) for camera in CAMERAS}
        overview = stack.enter_context(Video(target / "overview.mp4", (WIDTH, HEIGHT)))
        for frame_index, sample in enumerate(samples):
            overlays, records = [], {}
            for camera in CAMERAS:
                rgb, projected, record = project_camera(nusc, sample, camera)
                comparison = np.hstack((rgb, projected))
                videos[camera].write(comparison)
                overlays.append(cv2.resize(projected, (WIDTH // 2, HEIGHT // 2), interpolation=cv2.INTER_AREA))
                records[camera] = record
                counts[camera] += len(record["visible_annotation_tokens"])
                if frame_index in (0, 40, 80):
                    save_image(target / f"{camera}_{frame_index:03d}_comparison.jpg", comparison)
                    save_image(target / f"{camera}_{frame_index:03d}_boxes.jpg", projected)
            surround = np.vstack((np.hstack(overlays[:2]), np.hstack(overlays[2:])))
            overview.write(surround)
            if frame_index in (0, 40, 80):
                save_image(target / f"overview_{frame_index:03d}.jpg", surround)
            frames.append({"index": frame_index, "sample_token": sample["token"], "timestamp_us": sample["timestamp"], "cameras": records})
            sd = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
            positions.append(nusc.get("ego_pose", sd["ego_pose_token"])["translation"])
    positions = np.asarray(positions)
    motion = float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum())
    if not any(counts.values()):
        raise ValueError(f"No visible annotations in selected scene: {scene['name']}")
    media = [validate_video(target / f"{camera}_comparison.mp4", (WIDTH * 2, HEIGHT)) for camera in CAMERAS]
    media.append(validate_video(target / "overview.mp4", (WIDTH, HEIGHT)))
    write_json(target / "projection_receipt.json", {"scene": scene, "frames": frames, "media": media,
        "box_camera_transform_max_error_m": max(r["max_center_error_m"] for f in frames for r in f["cameras"].values()),
        "intrinsics_rescaled": False, "native_width": WIDTH, "native_height": HEIGHT})
    print(json.dumps({"completed_scene": index + 1, "name": scene["name"], "projected_boxes": counts}), flush=True)
    return {"name": scene["name"], "token": scene["token"], "split": scene["split"], "folder": target.name,
            "sample_tokens": [s["token"] for s in samples], "path_length_m": motion,
            "projected_boxes": counts, "media": media}


def write_page(output: Path, scenes: list[dict]) -> None:
    data = json.dumps(scenes, ensure_ascii=True).replace("<", "\\u003c")
    (output / "index.html").write_text(PAGE.replace("__DATA__", data), encoding="utf-8")


def export(root: Path, output: Path, version: str = "v1.0-trainval") -> dict:
    root, output = root.resolve(), output.resolve()
    if output == root or root in output.parents:
        raise ValueError("Preview must be outside the source dataset")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite preview: {output}")
    receipt = json.loads((root / "validation_receipt.json").read_text())
    if receipt.get("status") != "complete":
        raise ValueError("Dataset validation is not complete")
    from nuscenes.nuscenes import NuScenes

    output.mkdir(parents=True)
    cv2.setNumThreads(2)
    scenes = json.loads((root / version / "scene.json").read_text())
    splits = json.loads((root / version / "split.json").read_text())
    selected = select_scenes(scenes, splits)
    print(json.dumps({"selected_scenes": selected}), flush=True)
    nusc = NuScenes(version=version, dataroot=str(root), verbose=False)
    rows = [render_scene(nusc, scene, output, index) for index, scene in enumerate(selected)]
    thumbs = []
    for i, row in enumerate(rows):
        thumb = cv2.resize(cv2.imread(str(output / row["folder"] / "overview_040.jpg")), (640, 352))
        band = np.full((40, 640, 3), 245, dtype=np.uint8)
        cv2.putText(band, f"{i + 1:02d}  {row['split']}  {row['name']}", (8, 25), cv2.FONT_HERSHEY_SIMPLEX, .42, (45, 50, 54), 1, cv2.LINE_AA)
        thumbs.append(np.vstack((band, thumb)))
    save_image(output / "contact_sheet.jpg", np.vstack((np.hstack(thumbs[:3]), np.hstack(thumbs[3:]))))
    manifest = {"status": "complete", "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_root": str(root), "dataset_validation_sha256": digest(root / "validation_receipt.json"),
        "script_sha256": digest(Path(__file__)), "scenes": rows, "scene_count": len(rows),
        "source_rgb_frames": len(rows) * FRAMES * len(CAMERAS), "camera_order": CAMERAS,
        "native_size": [WIDTH, HEIGHT], "fps": FPS, "frames_per_scene": FRAMES,
        "projection": "nuScenes-devkit get_sample_data + Box.render_cv2; native exported K, no second resize",
        "rgb_is_ground_truth": False, "annotations": "dataset labels, not model detections",
        "preview_encoding": "H.264 CRF20; original JPGs unchanged; overview downscaled only after projection"}
    write_json(output / "manifest.json", manifest)
    write_page(output, rows)
    print(json.dumps({"status": "complete", "output": str(output), "scene_count": len(rows)}), flush=True)
    return manifest


PAGE = '''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><link rel="icon" href="data:,"><title>Virtual RGB · 3D Box Projection</title><style>
*{box-sizing:border-box}body{margin:0;background:#f5f7f8;color:#22292d;font:14px/1.5 system-ui,sans-serif;letter-spacing:0}header{padding:20px 28px;background:white;border-bottom:1px solid #dbe2e5}h1{font-size:23px;margin:0 0 6px}h2{font-size:16px;margin:0}p{margin:6px 0}.facts{display:flex;gap:8px 22px;flex-wrap:wrap;color:#606c73;font-size:13px}main{display:grid;grid-template-columns:245px minmax(0,1fr);max-width:1800px;margin:auto}aside{padding:22px 16px;border-right:1px solid #dbe2e5;background:#fff}#scenes{display:grid;gap:12px;margin-top:14px}.scene{text-align:left;border:1px solid #d7dfe3;border-radius:4px;background:white;cursor:pointer;padding:0;overflow:hidden;color:inherit;font:inherit}.scene img{display:block;width:100%;aspect-ratio:1280/704;object-fit:contain}.scene span{display:block;padding:6px 9px;font-size:12px;overflow-wrap:anywhere}.scene[aria-pressed=true]{border-color:#07856b;box-shadow:0 0 0 1px #07856b}.scene b{color:#07856b;font-weight:600}.workspace{min-width:0;padding:22px 26px}.toolbar{display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:12px}.tabs{display:flex;flex-wrap:wrap;gap:2px;border-bottom:1px solid #d5dde1}button.tab{font:inherit;border:0;padding:8px 12px;background:transparent;color:#58676e;cursor:pointer;min-height:38px}button.tab[aria-selected=true]{color:#06765f;background:#e5f2ed;box-shadow:inset 0 -2px #07856b}video{width:100%;display:block;background:#111;aspect-ratio:1280/704;object-fit:contain;max-height:70vh}.labels{display:flex;justify-content:space-around;background:#eef2f4;color:#55636a;font-size:12px;padding:5px}.transport{display:flex;align-items:center;gap:14px;margin-top:12px}input[type=range]{flex:1;min-width:50px;accent-color:#07856b}output{font-variant-numeric:tabular-nums;white-space:nowrap;font-size:13px}.details{margin-top:18px;border-top:1px solid #dbe2e5;padding-top:14px;color:#56646b;font-size:13px}.token{font:12px/1.6 ui-monospace,monospace;overflow-wrap:anywhere}.legend{display:flex;gap:18px;flex-wrap:wrap;margin:14px 0}.legend span:before{content:'';display:inline-block;width:9px;height:9px;margin-right:6px;background:var(--color)}a{color:#06765f;text-decoration:none}footer{display:flex;gap:18px;flex-wrap:wrap;padding:16px 0}.snapshots{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin-top:16px}.snapshots img{width:100%;aspect-ratio:1280/704;display:block}.snapshots a{font-size:12px}.note{color:#68767d;font-size:12px}#status{color:#9d4326}button:focus-visible,a:focus-visible,input:focus-visible{outline:2px solid #07856b;outline-offset:3px}
.scene{display:grid;grid-template-columns:88px minmax(0,1fr);align-items:center;padding:8px;min-height:94px}.scene span{padding:0 0 0 8px}.scene .long-name{padding:2px 0 0;font-size:10px;line-height:1.4}.details h2{overflow-wrap:anywhere}
@media(max-width:800px){header{padding:16px}h1{font-size:20px}main{display:block}aside{padding:14px 16px;border-right:0;border-bottom:1px solid #dbe2e5}#scenes{grid-template-columns:repeat(3,minmax(0,1fr));gap:8px;margin-top:10px}.scene{display:block;min-height:0;padding:0}.scene span{font-size:11px;padding:5px}.workspace{padding:16px}.tabs{width:100%}button.tab{padding:8px 9px;font-size:12px}video{max-height:none}.snapshots{gap:6px}.scene .long-name{display:none}}
</style></head><body><header><h1>Virtual RGB / 3D 目标框投影</h1><div class="facts"><span>6 个不同源场景 · train / val / test 各 2 个</span><span>1280 × 704 原生标定</span><span>81 帧 · 10 Hz</span><span>checkpoint-12000 · 50 denoise steps</span></div></header><main><aside><h2>序列</h2><div id="scenes"></div></aside><div class="workspace"><div class="toolbar"><div class="tabs" role="tablist" aria-label="Camera"><button class="tab" data-camera="overview" role="tab">四相机</button><button class="tab" data-camera="CAM_FRONT" role="tab">FRONT</button><button class="tab" data-camera="CAM_RIGHT" role="tab">RIGHT</button><button class="tab" data-camera="CAM_BACK" role="tab">BACK</button><button class="tab" data-camera="CAM_LEFT" role="tab">LEFT</button></div><a id="download" download>MP4</a></div><div class="labels" id="labels"></div><video id="video" controls playsinline preload="auto"></video><div class="transport"><label for="timeline">帧</label><input id="timeline" type="range" min="0" max="80" step="1" value="0"><output id="frame">01 / 81</output></div><p id="status" role="status"></p><div class="legend"><span style="--color:#41dc64">Vehicle</span><span style="--color:#eb64d2">Pedestrian</span><span style="--color:#3cd2e6">Cycle</span><span style="--color:#f5be28">Other</span></div><div class="details"><h2 id="name"></h2><p id="metrics"></p><p class="token" id="sample"></p><p class="token" id="scene-token"></p><p class="note">RGB 为模型生成结果，非 GT 图像。3D 框来自数据集标注，非模型检测；颜色按类别，短 ID 按 instance。</p></div><div class="snapshots" id="snapshots"></div><footer><a id="receipt">投影凭证</a><a href="manifest.json">总清单</a><a href="contact_sheet.jpg">六序列总览</a></footer></div></main><script>
const scenes=__DATA__,video=document.querySelector('#video'),timeline=document.querySelector('#timeline');let selected=0,camera='overview',revision=0;
const list=document.querySelector('#scenes');scenes.forEach((s,i)=>{const button=document.createElement('button');button.className='scene';button.setAttribute('aria-label',`${i+1} ${s.split} ${s.name}`);const img=document.createElement('img');img.src=`${s.folder}/overview_040.jpg`;img.alt=s.name;const caption=document.createElement('span'),short=document.createElement('b');short.textContent=`0${i+1} · ${s.split.toUpperCase()}`;caption.append(short,document.createElement('br'));const name=document.createElement('span');name.className='long-name';name.textContent=s.name;caption.append(name);button.append(img,caption);button.addEventListener('click',()=>{selected=i;load(0,false)});list.append(button)});
function frame(){const f=Math.min(80,Math.floor(video.currentTime*10+.0001));timeline.value=f;document.querySelector('#frame').textContent=`${String(f+1).padStart(2,'0')} / 81`;document.querySelector('#sample').textContent=`sample: ${scenes[selected].sample_tokens[f]}`}
function load(time=video.currentTime||0,playing=!video.paused){const s=scenes[selected],rev=++revision;video.pause();document.querySelector('#status').textContent='';const overview=camera==='overview';video.style.aspectRatio=overview?'1280/704':'2560/704';video.poster=`${s.folder}/${overview?'overview_000.jpg':camera+'_000_comparison.jpg'}`;video.src=`${s.folder}/${overview?'overview.mp4':camera+'_comparison.mp4'}`;document.querySelector('#download').href=video.src;document.querySelector('#labels').textContent=overview?'上：FRONT / RIGHT　　下：BACK / LEFT':'左：生成 RGB　　右：标注 3D 框投影';video.addEventListener('loadedmetadata',()=>{if(rev!==revision)return;video.currentTime=Math.min(time,8);frame();if(playing)video.play().catch(()=>{});},{once:true});document.querySelector('#name').textContent=s.name;document.querySelector('#metrics').textContent=`${s.split.toUpperCase()} · ego 路径 ${s.path_length_m.toFixed(2)} m · 4 相机 · 81 帧`;document.querySelector('#scene-token').textContent=`scene: ${s.token}`;document.querySelector('#receipt').href=`${s.folder}/projection_receipt.json`;document.querySelectorAll('.scene').forEach((b,i)=>b.setAttribute('aria-pressed',String(i===selected)));document.querySelectorAll('[data-camera]').forEach(b=>b.setAttribute('aria-selected',String(b.dataset.camera===camera)));const snapshots=document.querySelector('#snapshots');snapshots.replaceChildren();[0,40,80].forEach(f=>{const a=document.createElement('a');a.href=`${s.folder}/${overview?'overview':camera+'_'+String(f).padStart(3,'0')+'_boxes'}`+(overview?'_'+String(f).padStart(3,'0')+'.jpg':'.jpg');a.target='_blank';const img=document.createElement('img');img.src=a.href;img.alt=`Frame ${f+1}`;a.append(img,document.createTextNode(`Frame ${f+1}`));snapshots.append(a)});}
document.querySelectorAll('[data-camera]').forEach(b=>b.addEventListener('click',()=>{camera=b.dataset.camera;load()}));video.addEventListener('timeupdate',frame);video.addEventListener('seeked',frame);video.addEventListener('error',()=>document.querySelector('#status').textContent='视频加载失败，请检查本地文件。');timeline.addEventListener('input',()=>{video.pause();video.currentTime=Number(timeline.value)/10;frame()});load(0,false);
</script></body></html>'''


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    export(args.dataset_root, args.output_dir)
