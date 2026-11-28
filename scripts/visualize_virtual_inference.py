#!/usr/bin/env python3
"""Build a verified multi-sequence Virtual OCC/Box/overlay/generated-RGB viewer."""
from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path

import cv2
import numpy as np

from visualize_occ_box_conditions import CAMERAS, FRAMES, FPS, digest, overlay, panel, validate_media, writer

KINDS = ('OCC', 'Box', 'OCC + Box', 'Generated RGB')


def verify_scene(scene: Path) -> tuple[dict, list[dict]]:
    if (scene / 'exitcode').read_text().strip() != '0':
        raise ValueError(f'Incomplete inference: {scene}')
    manifest = json.loads((scene / 'inference_manifest.json').read_text())
    row = manifest['metadata_row']
    if manifest['num_inference_steps'] != 50 or manifest['prompt_condition'] != 'on':
        raise ValueError('Expected full 50-step Prompt-On inference')
    if row['condition_profile'] != 'training_1280' or row['condition_rendering'] != 'target_intrinsics_direct':
        raise ValueError('Unexpected condition profile')
    if len(row['frame_tokens']) != FRAMES or len(set(row['frame_tokens'])) != FRAMES:
        raise ValueError('Expected 81 unique ordered sample tokens')
    if tuple(row['camera_names']) != CAMERAS:
        raise ValueError('Unexpected camera order')
    motion = manifest.get('ego_motion')
    if motion is not None:
        if (motion['path_length_m'] <= 5 or motion['moving_interval_fraction'] <= .5
                or [frame['sample_token'] for frame in motion['trajectory']] != row['frame_tokens']):
            raise ValueError('Invalid moving-ego trajectory or frame order')
        if not all(math.isfinite(motion[key]) for key in ('path_length_m', 'net_displacement_m', 'yaw_net_deg')):
            raise ValueError('Invalid ego motion metrics')
    metadata = scene / 'conditions/meta_single_frame_occ_box_prompt.json'
    if digest(metadata) != manifest['metadata_sha256']:
        raise ValueError('Metadata checksum mismatch')
    records = []
    output_receipt = json.loads((scene / 'output_receipt.json').read_text())
    for folder, items in ((scene / 'conditions', manifest['inputs']),
                          (scene / 'output/sample_000000', output_receipt['outputs'])):
        for item in items:
            path = folder / item['path']
            record = validate_media(path, 1280, 704)
            if record['sha256'] != item['sha256']:
                raise ValueError(f'Checksum mismatch: {path}')
            records.append(record)
    if len(manifest['inputs']) != 8 or len(output_receipt['outputs']) != 4:
        raise ValueError('Expected eight condition and four output videos')
    return manifest, records


def scene_media(scene: Path, destination: Path, row: dict) -> list[dict]:
    destination.mkdir(parents=True, exist_ok=False)
    cameras = {camera: writer(destination / f'{camera}.mp4', (1280, 768)) for camera in CAMERAS}
    overview = writer(destination / 'overview.mp4', (1280, 832))
    readers = {camera: [cv2.VideoCapture(str(path)) for path in (
        scene / 'conditions' / row['control_file_path_' + camera],
        scene / 'conditions' / row['box_control_file_path_' + camera],
        scene / 'output/sample_000000' / f'{camera}.mp4')]
        for camera in CAMERAS}
    try:
        for index in range(FRAMES):
            overview_rows = []
            for camera, caps in readers.items():
                frames = []
                for cap in caps:
                    ok, frame = cap.read()
                    if not ok:
                        raise ValueError(f'Missing frame {index}: {camera}')
                    frames.append(frame)
                occ, box, generated = frames
                images = (occ, box, overlay(occ, box), generated)
                cells = [panel(image, label, 640) for image, label in zip(images, KINDS)]
                composite = np.vstack((np.hstack(cells[:2]), np.hstack(cells[2:])))
                cameras[camera].write(composite)
                overview_rows.append(np.hstack([panel(image, f'{camera[4:]} / {label}', 320)
                                                for image, label in zip(images, KINDS)]))
                if index in (0, 40, 80):
                    cv2.imwrite(str(destination / f'{camera}_frame{index+1:03d}.jpg'), composite)
            combined = np.vstack(overview_rows)
            overview.write(combined)
            if index == 40:
                cv2.imwrite(str(destination / 'overview.jpg'), combined)
    finally:
        overview.release()
        for item in cameras.values():
            item.release()
        for caps in readers.values():
            for cap in caps:
                cap.release()
    return [validate_media(path, 1280, 832 if path.stem == 'overview' else 768)
            for path in sorted(destination.glob('*.mp4'))]


def trajectory_image(motion: dict, target: Path):
    points = np.array([frame['relative_xy_m'] for frame in motion['trajectory']], dtype=float)
    if points.shape != (FRAMES, 2) or not np.isfinite(points).all():
        raise ValueError('Invalid ego trajectory coordinates')
    canvas = np.full((360, 640, 3), 255, dtype=np.uint8)
    low, high = points.min(axis=0), points.max(axis=0)
    scale = min(540 / max(high[0]-low[0], 1), 250 / max(high[1]-low[1], 1))
    center = (low+high)/2
    pixels = (points-center)*[scale, -scale] + [320, 195]
    pixels = np.rint(pixels).astype(np.int32)
    for x in range(50, 601, 50):
        cv2.line(canvas, (x, 70), (x, 320), (235, 237, 237), 1)
    for y in range(70, 321, 50):
        cv2.line(canvas, (50, y), (600, y), (235, 237, 237), 1)
    cv2.polylines(canvas, [pixels], False, (82, 140, 25), 3, cv2.LINE_AA)
    cv2.circle(canvas, tuple(pixels[0]), 6, (50, 120, 20), -1, cv2.LINE_AA)
    cv2.circle(canvas, tuple(pixels[-1]), 6, (65, 70, 200), -1, cv2.LINE_AA)
    for index, label in ((0, 'START'), (-1, 'END')):
        point = pixels[index]
        label_y = int(point[1])+20 if point[1] < 100 else int(point[1])-9
        cv2.putText(canvas, label, (max(5, min(int(point[0])+9, 550)), label_y),
                    cv2.FONT_HERSHEY_SIMPLEX, .4, (40, 50, 55), 1, cv2.LINE_AA)
    cv2.putText(canvas, 'Ego trajectory / source global XY / equal metric scale', (24, 30),
                cv2.FONT_HERSHEY_SIMPLEX, .5, (40, 50, 55), 1, cv2.LINE_AA)
    cv2.putText(canvas, f'Path {motion["path_length_m"]:.1f} m | Yaw {motion["yaw_net_deg"]:+.1f} deg',
                (24, 53), cv2.FONT_HERSHEY_SIMPLEX, .45, (70, 80, 85), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(target), canvas):
        raise ValueError('Failed to save ego trajectory')


def page_data(root: Path, scenes: list[Path], manifests: list[dict]) -> list[dict]:
    result = []
    for scene, manifest in zip(scenes, manifests):
        row, streams = manifest['metadata_row'], {}
        for camera in CAMERAS:
            streams[camera] = {
                'comparison': f'media/{scene.name}/{camera}.mp4',
                'poster': f'media/{scene.name}/{camera}_frame041.jpg',
                'generated': f'source/{scene.name}/output/sample_000000/{camera}.mp4',
                'occ': f'media/{scene.name}/{camera}_occ.mp4',
                'box': f'media/{scene.name}/{camera}_box.mp4',
                'raw_occ': f'source/{scene.name}/conditions/{row["control_file_path_" + camera]}',
                'raw_box': f'source/{scene.name}/conditions/{row["box_control_file_path_" + camera]}'}
        result.append({'id': scene.name, 'name': row['scene_name'], 'token': row['scene_token'],
            'sample_tokens': row['frame_tokens'], 'prompt': row['text'], 'streams': streams,
            'overview': f'media/{scene.name}/overview.mp4',
            'overviewPoster': f'media/{scene.name}/overview.jpg',
            'motion': {key: value for key, value in manifest.get('ego_motion', {}).items() if key != 'trajectory'},
            'motion_case': manifest.get('motion_case'),
            'trajectory_image': f'media/{scene.name}/ego_trajectory.png' if manifest.get('ego_motion') else None,
            'manifest': f'source/{scene.name}/inference_manifest.json'})
    return result


def browser_condition_media(scene: Path, destination: Path, row: dict) -> list[dict]:
    records = []
    for camera in CAMERAS:
        for kind, prefix in (('occ', 'control_file_path_'), ('box', 'box_control_file_path_')):
            target = destination / f'{camera}_{kind}.mp4'
            if target.exists():
                raise FileExistsError(target)
            cap = cv2.VideoCapture(str(scene / 'conditions' / row[prefix + camera]))
            encoded = writer(target, (1280, 704))
            try:
                for index in range(FRAMES):
                    ok, frame = cap.read()
                    if not ok or frame.shape != (704, 1280, 3):
                        raise ValueError(f'Missing or invalid condition frame {index}')
                    encoded.write(frame)
            finally:
                cap.release()
                encoded.release()
            record = validate_media(target, 1280, 704)
            record.update(scene=scene.name, kind=kind, encoding='H264 browser copy; not a model input')
            records.append(record)
    return records


def write_index(output: Path, scenes: list[Path], manifests: list[dict]):
    data = page_data(output, scenes, manifests)
    page = PAGE.replace('__DATA__', json.dumps(data).replace('<', '\\u003c'))
    page = page.replace('__COUNT__', str(len(data)))
    page = page.replace('__OPTIONS__', ''.join(
        f'<option value="{index}">{index + 1:02d} / {html.escape(item["name"])}</option>'
        for index, item in enumerate(data)))
    (output / 'index.html').write_text(page)


def build(source: Path, output: Path):
    if output.exists():
        raise FileExistsError(f'Refusing to replace existing viewer: {output}')
    scenes = sorted(source.glob('scene[0-9][0-9][0-9]'))
    if not scenes:
        raise ValueError('No sequence results')
    verified = [verify_scene(scene) for scene in scenes]
    tokens = [item[0]['metadata_row']['scene_token'] for item in verified]
    if len(set(tokens)) != len(tokens):
        raise ValueError('Duplicate scene identities')
    output.mkdir(parents=True)
    # Original media stay independently downloadable; no placeholder RGB is copied.
    import shutil
    for scene in scenes:
        shutil.copytree(scene, output / 'source' / scene.name,
                        ignore=shutil.ignore_patterns('triton-cache', 'run.lock', 'RGB_*.mp4'))
    browser_records = []
    for scene, (manifest, _) in zip(scenes, verified):
        browser_records.extend(scene_media(scene, output / 'media' / scene.name, manifest['metadata_row']))
        browser_records.extend(browser_condition_media(scene, output / 'media' / scene.name, manifest['metadata_row']))
        if manifest.get('ego_motion'):
            trajectory_image(manifest['ego_motion'], output / 'media' / scene.name / 'ego_trajectory.png')
    write_index(output, scenes, [item[0] for item in verified])
    receipt = {'sequences': len(scenes), 'source_videos': [record for _, records in verified for record in records],
               'browser_videos': browser_records, 'frames_per_video': 81,
               'synchronization': 'same ordered sample tokens and frame index; no padding',
               'gt_rgb': 'unavailable; Virtual placeholders excluded',
               'overlay': 'visualization only; model receives separate OCC and Box streams'}
    motion_records = [{'scene': scene.name, 'case': manifest.get('motion_case'),
                       'metrics': {key: value for key, value in manifest['ego_motion'].items() if key != 'trajectory'}}
                      for scene, (manifest, _) in zip(scenes, verified) if manifest.get('ego_motion')]
    if motion_records:
        receipt['ego_motion'] = motion_records
    (output / 'validation.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({'viewer': str(output / 'index.html'), 'sequences': len(scenes),
                      'verified_original_videos': len(receipt['source_videos'])}))


PAGE = '''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><link rel="icon" href="data:,">
<title>Virtual OCC / Stage2 Inference</title><style>
*{box-sizing:border-box}body{margin:0;font:14px system-ui,sans-serif;color:#20272b;background:#f5f6f7;letter-spacing:0}
header,main{max-width:1280px;margin:auto;padding:20px 24px}header{border-bottom:1px solid #dce2e5;background:white}
h1{font-size:24px;margin:0 0 10px}h2{font-size:16px;margin:0 0 12px}.meta{display:flex;gap:16px;flex-wrap:wrap;color:#5c676c;font-size:13px}
section{padding:20px 0;border-bottom:1px solid #dce2e5}.toolbar{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin-bottom:12px}
select{font:inherit;padding:8px;max-width:100%;min-width:0;border:1px solid #c9d1d5;border-radius:4px;background:white}
#sequence{width:100%;margin-bottom:14px}.tabs{display:flex;gap:2px;border-bottom:1px solid #d3dade;max-width:100%;flex-wrap:wrap}
button{font:inherit;border:0;background:transparent;padding:9px 12px;color:#5c676c;cursor:pointer;min-height:36px}
button[aria-selected="true"]{color:#09765e;box-shadow:inset 0 -2px #09765e;background:#e8f3ef}a{color:#09765e;text-decoration:none}
video{display:block;width:100%;background:#111;aspect-ratio:1280/768;object-fit:contain;max-height:74vh}#overview{aspect-ratio:1280/832;max-height:none}
.raw{display:flex;gap:20px;flex-wrap:wrap;font-size:13px;margin-top:12px}.prompt{line-height:1.6;margin:0;max-width:100%;overflow-wrap:anywhere}
.receipt{font-family:monospace;font-size:12px;overflow-wrap:anywhere;color:#59666a}.foot{display:flex;gap:18px;padding:20px 0;flex-wrap:wrap}
#trajectory{display:block;width:100%;max-width:640px;height:auto;margin-top:14px}#motion-metrics{line-height:1.8;overflow-wrap:anywhere}
@media(max-width:600px){header,main{padding:16px 12px}h1{font-size:21px}button{padding:9px 10px}.toolbar{gap:8px}video{max-height:none}}
</style></head><body><header><h1>Virtual OCC / Stage2 Inference</h1><div class="meta"><span>__COUNT__ sequences</span><span>checkpoint-12000</span><span>Prompt-On</span><span>81 frames / 10 fps</span><span>50 denoise steps</span><span>1280 x 704</span></div></header>
<main><section><label for="sequence">Sequence</label><select id="sequence">__OPTIONS__</select><div class="toolbar"><div class="tabs" role="tablist" aria-label="Camera">
<button data-camera="CAM_FRONT" aria-selected="true" role="tab">Front</button><button data-camera="CAM_RIGHT" aria-selected="false" role="tab">Right</button><button data-camera="CAM_BACK" aria-selected="false" role="tab">Rear</button><button data-camera="CAM_LEFT" aria-selected="false" role="tab">Left</button></div>
<select id="mode" aria-label="Video view"><option value="comparison">OCC / Box / Overlay / RGB</option><option value="generated">Generated RGB</option><option value="occ">OCC</option><option value="box">Box</option></select><span id="frame">Frame 1 / 81</span></div>
<video id="comparison" controls playsinline preload="auto"></video><div class="raw"><a id="raw-occ" download>OCC MP4</a><a id="raw-box" download>Box MP4</a><a id="raw-rgb" download>Generated RGB MP4</a><a id="raw-comparison" download>Comparison MP4</a></div></section>
<section><h2>Four-Camera Overview</h2><video id="overview" controls playsinline preload="auto"></video></section>
<section id="ego-motion" hidden><h2>Ego Motion</h2><div id="motion-metrics"></div><img id="trajectory" alt="Measured ego trajectory in source global XY coordinates" width="640" height="360"></section>
<section><h2>Sequence Provenance</h2><p id="identity" class="receipt"></p><p id="sample" class="receipt"></p><p class="receipt">GT RGB: unavailable for Virtual samples. Overlay: visualization only.</p><p class="receipt">Condition: training_1280 / direct target-intrinsics Gaussian rendering / no point thinning.</p></section>
<section><h2>Prompt</h2><p id="prompt" class="prompt"></p></section><div class="foot"><a id="manifest">Inference manifest</a><a href="validation.json">Media validation</a></div></main>
<script>const scenes=__DATA__;
const video=document.querySelector('#comparison'),overview=document.querySelector('#overview');let sceneIndex=0,camera='CAM_FRONT',generation=0,loading=false,viewTime=0,viewPlaying=false;
function frame(){if(!loading)viewTime=video.currentTime;const index=Math.min(80,Math.floor(viewTime*10+.001));document.querySelector('#frame').textContent=`Frame ${index+1} / 81`;document.querySelector('#sample').textContent=`Sample token: ${scenes[sceneIndex].sample_tokens[index]}`;}
function refresh(){if(!loading){viewTime=video.currentTime||0;viewPlaying=!video.paused;}const time=viewTime,playing=viewPlaying,revision=++generation,item=scenes[sceneIndex],streams=item.streams[camera],mode=document.querySelector('#mode').value;loading=true;
video.pause();video.poster=mode==='comparison'?streams.poster:'';video.src=streams[mode];video.style.aspectRatio=mode==='comparison'?'1280/768':'1280/704';
video.addEventListener('loadedmetadata',()=>{if(revision!==generation)return;const target=Math.min(time,Math.max(0,video.duration-.1));const finish=()=>{if(revision!==generation)return;loading=false;frame();if(playing)video.play().catch(()=>{});};if(Math.abs(video.currentTime-target)<.001)finish();else{video.addEventListener('seeked',finish,{once:true});video.currentTime=target;}},{once:true});
for(const key of ['occ','box','rgb','comparison'])document.querySelector('#raw-'+key).href=streams[key==='rgb'?'generated':(key==='comparison'?key:'raw_'+key)];
document.querySelector('#identity').textContent=`${item.name} / ${item.token}`;document.querySelector('#prompt').textContent=item.prompt;document.querySelector('#manifest').href=item.manifest;
document.querySelector('#ego-motion').hidden=!item.trajectory_image;if(item.trajectory_image){const m=item.motion;document.querySelector('#trajectory').src=item.trajectory_image;document.querySelector('#motion-metrics').textContent=`${item.motion_case.replaceAll('_',' ')} | Path ${m.path_length_m.toFixed(1)} m | Net displacement ${m.net_displacement_m.toFixed(1)} m | Yaw ${m.yaw_net_deg.toFixed(1)} deg | Mean speed ${m.mean_speed_mps.toFixed(1)} m/s | ${m.duration_s.toFixed(1)} s | LIDAR_TOP ego pose`;}
const next=new URL(item.overview,location.href).href;if(overview.src!==next){overview.pause();overview.poster=item.overviewPoster;overview.src=item.overview;}
for(const button of document.querySelectorAll('[data-camera]'))button.setAttribute('aria-selected',String(button.dataset.camera===camera));}
document.querySelector('#sequence').addEventListener('change',event=>{sceneIndex=Number(event.target.value);refresh();});
document.querySelector('#mode').addEventListener('change',refresh);for(const button of document.querySelectorAll('[data-camera]'))button.addEventListener('click',()=>{camera=button.dataset.camera;refresh();});
video.addEventListener('timeupdate',frame);refresh();</script></body></html>'''


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    build(args.source.resolve(), args.output.resolve())
