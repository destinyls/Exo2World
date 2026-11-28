#!/usr/bin/env python3
"""Compare native GT projection with the independently exported GT RGB."""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "occ_render"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data_processing"))
from data_processing.native_rgb_frames import sha256, write_json
from data_processing.refine_occ005.exo2world_geometry import preprocess_frame
from data_processing.virtual_rgb_payload import source_file


def visualize(source: Path, dataset: Path, output: Path) -> dict:
    from nuscenes.nuscenes import NuScenes

    output = output.resolve()
    for root in (source.resolve(), dataset.resolve()):
        if output == root or root in output.parents or output in root.parents:
            raise ValueError("Preview output must be independent of datasets")
    if output.exists():
        raise FileExistsError(output)
    nusc = NuScenes(version="v1.0-trainval", dataroot=str(dataset), verbose=False)
    scene = nusc.scene[0]
    anchors = json.loads((dataset / "source_camera_calibrations.json").read_text())
    images = {row["sample_data_token"]: row for row in
              map(json.loads, (dataset / "gt_images.jsonl").read_text().splitlines())}
    output.mkdir(parents=True)
    cameras = ("CAM_FRONT", "CAM_RIGHT", "CAM_BACK", "CAM_LEFT")
    token, frame_index, results, gallery, contact = scene["first_sample_token"], 0, [], [], []
    while token:
        sample = nusc.get("sample", token)
        if frame_index in (0, 40, 80):
            for camera in cameras:
                sd = nusc.get("sample_data", sample["data"][camera])
                item = images[sd["token"]]
                original = cv2.imread(str(source_file(source, item["source_path"])))
                if original is None or original.shape != (1080, 1920, 3):
                    raise ValueError("Invalid original GT")
                path, boxes, intrinsic = nusc.get_sample_data(sd["token"])
                converted = cv2.imread(str(path))
                if converted is None or converted.shape != (704, 1280, 3):
                    raise ValueError("Invalid resized GT")
                mae = float(np.abs(preprocess_frame(original).astype(float) - converted.astype(float)).mean())
                old_k = np.asarray(anchors[sd["calibrated_sensor_token"]]["camera_intrinsic"])
                native_overlay, exported_overlay = original.copy(), converted.copy()
                for box in boxes:
                    colors = ((60, 220, 80),) * 3
                    box.render_cv2(native_overlay, view=old_k, normalize=True, colors=colors, linewidth=2)
                    box.render_cv2(exported_overlay, view=intrinsic, normalize=True, colors=colors, linewidth=2)
                left = cv2.resize(native_overlay, (1280, 720), interpolation=cv2.INTER_AREA)
                right = cv2.copyMakeBorder(exported_overlay, 8, 8, 0, 0, cv2.BORDER_CONSTANT, value=(40, 40, 40))
                panel = np.full((760, 2564, 3), 245, np.uint8)
                panel[40:, :1280], panel[40:, 1284:] = left, right
                cv2.putText(panel, f"{camera} / frame {frame_index:03d} / Original GT + native K",
                            (12, 27), cv2.FONT_HERSHEY_SIMPLEX, .7, (30, 30, 30), 1, cv2.LINE_AA)
                cv2.putText(panel, "1280x704 GT + updated K / gray edges = crop",
                            (1296, 27), cv2.FONT_HERSHEY_SIMPLEX, .7, (30, 30, 30), 1, cv2.LINE_AA)
                filename = f"{camera}_{frame_index:03d}.jpg"
                if not cv2.imwrite(str(output / filename), panel, [cv2.IMWRITE_JPEG_QUALITY, 92]):
                    raise RuntimeError("Preview JPEG encoding failed")
                results.append({"camera": camera, "frame_index": frame_index, "sample_token": token,
                                "sample_data_token": sd["token"], "boxes": len(boxes), "image": filename,
                                "jpeg_mean_absolute_error": mae, "source_sha256": item["source_sha256"],
                                "output_sha256": item["sha256"]})
                gallery.append(f'<figure><figcaption>{camera} / frame {frame_index:03d}</figcaption>'
                               f'<img src="{filename}" loading="lazy" alt="GT calibration comparison"></figure>')
                if frame_index == 40:
                    contact.append(cv2.resize(panel, (1282, 380), interpolation=cv2.INTER_AREA))
        token, frame_index = sample["next"], frame_index + 1
    if len(results) != 12:
        raise ValueError("Expected four cameras at frames 0/40/80")
    cv2.imwrite(str(output / "contact_sheet.jpg"), np.vstack([np.hstack(contact[:2]), np.hstack(contact[2:])]))
    page = ('<!doctype html><html lang="en"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>GT RGB 1280x704</title><style>body{margin:24px auto;padding:0 16px;max-width:1600px;'
            'font:14px system-ui;color:#222;background:#f5f6f7}h1{font-size:24px}figure{margin:20px 0}'
            'img{display:block;width:100%;height:auto}figcaption{padding:8px 0;font-weight:600}'
            'p{overflow-wrap:anywhere}</style><h1>GT RGB / 1280 x 704</h1><p>'
            + html.escape(scene["name"]) + '</p><p>Original camera RGB and GT 3D annotations. '
            'Left: native projection. Right: cropped RGB and transformed intrinsics.</p>'
            + ''.join(gallery) + '</html>')
    (output / "index.html").write_text(page)
    receipt = {"scene_name": scene["name"], "source": str(source), "dataset": str(dataset),
               "script_sha256": sha256(Path(__file__)),
               "dataset_validation_sha256": sha256(dataset / "validation_receipt.json"),
               "frames": results, "projection_source": "nuScenes-devkit camera-frame GT boxes"}
    write_json(output / "preview_receipt.json", receipt)
    return {"scene": scene["name"], "panels": len(results), "output": str(output)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(visualize(args.source_root, args.dataset_root, args.output_root)))


if __name__ == "__main__":
    main()
