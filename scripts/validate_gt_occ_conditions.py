#!/usr/bin/env python3
"""Compare the current Gaussian OCC renderer with an existing GT condition set.

Uses RGB companions to establish frame identity independently of OCC similarity.
The 1280x704 direct render is a diagnostic control, not a production condition.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def video_frame(path, index):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened() or index >= int(cap.get(cv2.CAP_PROP_FRAME_COUNT)):
            raise ValueError(f"Missing video/frame: {path}:{index}")
        # Sequential decode avoids codec-dependent approximate seeking.
        for _ in range(index + 1):
            ok, image = cap.read()
            if not ok:
                raise ValueError(f"Could not decode {path}:{index}")
        return image
    finally:
        cap.release()


def nearest_class(image, palette):
    image = image.astype(np.int32)
    best = np.full(image.shape[:2], np.iinfo(np.int32).max, np.int32)
    labels = np.zeros(image.shape[:2], np.uint8)
    for label, color in enumerate(palette):
        distance = np.sum((image - color.astype(np.int32)) ** 2, axis=-1)
        mask = distance < best
        labels[mask] = label
        best[mask] = distance[mask]
    return labels


def metrics(reference, candidate, palette):
    if reference.shape != candidate.shape:
        raise ValueError("Metrics require exactly equal image shapes")
    a, b = nearest_class(reference, palette), nearest_class(candidate, palette)
    count = len(palette)
    confusion = np.bincount(a.ravel().astype(int) * count + b.ravel(), minlength=count**2)
    confusion = confusion.reshape(count, count)
    union = confusion.sum(0) + confusion.sum(1) - confusion.diagonal()
    foreground_classes = np.flatnonzero((union > 0) & (np.arange(count) != 0))
    iou = {str(i): float(confusion[i, i] / union[i]) for i in np.flatnonzero(union)}
    fg = (a != 0) | (b != 0)
    boundary = np.zeros(a.shape, np.uint8)
    boundary[1:] |= a[1:] != a[:-1]
    boundary[:, 1:] |= a[:, 1:] != a[:, :-1]
    interior = cv2.dilate(boundary, np.ones((5, 5), np.uint8)) == 0
    mismatch = a != b
    return {
        "rgb_mae_0_255": float(np.abs(reference.astype(float) - candidate).mean()),
        "psnr_db": float(cv2.PSNR(reference, candidate)),
        "class_agreement": float((~mismatch).mean()),
        "foreground_agreement": float((~mismatch)[fg].mean()) if fg.any() else None,
        "interior_agreement_excluding_2px_boundary": float((~mismatch)[interior].mean()),
        "foreground_miou": float(np.mean([iou[str(i)] for i in foreground_classes])) if len(foreground_classes) else None,
        "class_iou": iou,
        "confusion": confusion.tolist(),
    }, mismatch


def save_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Failed to write {path}")


def identify_scenes(cfg, rows, reference_dir, indices, frames, preprocess):
    infos = {item["token"]: item for item in cfg["infos"]}
    candidates = []
    for tokens in cfg["scene_tokens"]:
        thumbs = []
        for frame in frames:
            image = cv2.imread(infos[tokens[frame]]["cams"]["CAM_FRONT"]["data_path"])
            if image is None:
                raise ValueError("Missing GT RGB for identity check")
            thumbs.append(cv2.resize(preprocess(image), (160, 88), interpolation=cv2.INTER_AREA))
        candidates.append(np.stack(thumbs).astype(float))
    candidates = np.stack(candidates)
    matches = []
    for index in indices:
        row = rows[index]
        refs = np.stack([
            cv2.resize(video_frame(reference_dir / row["file_path_CAM_FRONT"], f), (160, 88), interpolation=cv2.INTER_AREA)
            for f in frames
        ]).astype(float)
        scores = np.abs(candidates - refs).mean(axis=(1, 2, 3, 4))
        order = np.argsort(scores)
        if scores[order[0]] > 6 or scores[order[1]] <= scores[order[0]] * 1.5:
            raise ValueError(f"Ambiguous RGB frame mapping for row {index}: {scores[order[:3]]}")
        tokens = cfg["scene_tokens"][int(order[0])]
        item = infos[tokens[0]]
        matches.append({
            "reference_row": index, "cfg_scene_index": int(order[0]),
            "scene_name": item["scene_name"], "scene_token": item["scene_token"],
            "tokens": tokens,
            "rgb_matching": {"method": "three-frame CAM_FRONT RGB thumbnail MAE, all trainval scenes", "best_mae": float(scores[order[0]]), "runner_up_mae": float(scores[order[1]])},
        })
    return matches, infos


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--metadata", default="meta_single_frame_occ_box_prompt.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rasterizer", type=Path, required=True)
    parser.add_argument("--rows", default="0,83,165")
    parser.add_argument("--frames", default="0,40,80")
    opts = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "occ_render/data_processing"))
    import render_single_frame_occ_gaussian as renderer

    previous_argv = sys.argv
    try:
        sys.argv = [previous_argv[0]]
        args = renderer.parse_args()
    finally:
        sys.argv = previous_argv
    renderer.validate_semantic_render_contract(args)
    frames = [int(v) for v in opts.frames.split(",")]
    rows = json.loads((opts.reference / opts.metadata).read_text())
    indices = [int(v) for v in opts.rows.split(",")]
    cameras = args.camera_names.split(",")
    for index in indices:
        meta = rows[index]
        p = meta.get("image_preprocess", {})
        expected = {"source_width": 1920, "source_height": 1080, "resize_width": 1280, "resize_height": 720, "target_width": 1280, "target_height": 704, "crop_left": 0, "crop_top": 8}
        if any(p.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Unsupported reference geometry: {p}")
        if meta.get("camera_names") != cameras:
            raise ValueError("Reference camera order differs from the current contract")
    opts.output.mkdir(parents=True, exist_ok=False)
    cfg = renderer.load_index_cfg(args, opts.dataset)
    matches, infos = identify_scenes(cfg, rows, opts.reference, indices, frames, renderer.preprocess_frame)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "dataset": str(opts.dataset),
        "reference": str(opts.reference), "reference_metadata_sha256": digest(opts.reference / opts.metadata),
        "rows": indices, "frames": frames, "cameras": cameras, "mapping": matches,
        "native_size": [1920, 1080], "reference_size": [1280, 704],
        "gaussian": {"scale": args.gaussian_scale, "opacity": args.gaussian_opacity, "alpha_threshold": args.alpha_threshold, "max_points": args.max_points, "occ_frame": args.occ_frame, "origin": args.coarse_origin, "resolution": args.coarse_res},
        "code_sha256": {str(p.relative_to(Path(__file__).resolve().parents[1])): digest(p) for p in (Path(__file__).resolve().parents[1] / "occ_render/data_processing").rglob("*.py")},
        "variants": {"historical_rerender": "Current Gaussian renderer directly at1280x704, historical cover/crop K; diagnostic only", "native_cover": "1920x1080 current render, resized1280x720 and center cropped; production model preprocessing", "native_direct": "1920x1080 current render, stretch-resized1280x704; diagnostic only, not the production loader"},
        "notes": ["Reference MP4 is lossy, so exact RGB equality is not required.", "Nearest-palette semantic scores are approximate decoded-video comparisons, not raw-label ground truth.", "No model inference, retraining, dataset modification or registration optimization is performed."],
    }
    # Verify every selected view with RGB before using any OCC similarity.
    identity = []
    for match in matches:
        for frame in frames:
            item = infos[match["tokens"][frame]]
            for cam in cameras:
                rgb = cv2.imread(item["cams"][cam]["data_path"])
                if rgb is None or rgb.shape[:2] != (1080, 1920):
                    raise ValueError("GT RGB is not native1920x1080")
                ref = video_frame(opts.reference / rows[match["reference_row"]][f"file_path_{cam}"], frame)
                rgb_psnr = float(cv2.PSNR(ref, renderer.preprocess_frame(rgb)))
                if rgb_psnr < 30:
                    raise ValueError(f"RGB identity failed: {match['reference_row']}:{frame}:{cam}, PSNR={rgb_psnr}")
                identity.append({"row": match["reference_row"], "frame": frame, "camera": cam, "sample_token": item["token"], "rgb_psnr_db": rgb_psnr})
    manifest["rgb_identity_checks"] = identity
    (opts.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"phase": "identity_verified", "views": len(identity), "min_rgb_psnr": min(x["rgb_psnr_db"] for x in identity)}), flush=True)
    render = renderer.import_gaussian_renderer(str(opts.rasterizer))
    palette = renderer.palette_for_args(args)
    palette_bgr = palette[:args.num_classes, ::-1]
    results = []
    for match in matches:
        index = match["reference_row"]
        for frame in frames:
            token = match["tokens"][frame]
            item = infos[token]
            occ_path = Path(renderer.resolve_occ_path(str(opts.dataset / "gts"), token))
            points, semantics = renderer.points_for_token(item, token, args, opts.dataset / "gts")
            occ_hash = digest(occ_path)
            print(json.dumps({"phase": "render", "row": index, "frame": frame, "points": len(points)}), flush=True)
            for cam in cameras:
                directory = opts.output / f"row{index:03d}_frame{frame:03d}_{cam}"
                directory.mkdir()
                info = item["cams"][cam]
                cam_to_ego = renderer.make_transform(info["sensor2ego_rotation"], info["sensor2ego_translation"])
                native_k = renderer.camera_intrinsic(info, 1920, 1080)
                historical_k = renderer.camera_intrinsic(info, 1280, 704)
                np.testing.assert_allclose(native_k, np.asarray(info["camera_intrinsics"]), atol=1e-5)
                native = renderer.rasterize_semantic_frame(render, points, semantics, args.gaussian_scale, cam_to_ego, native_k, palette, args)
                diagnostic = copy.copy(args)
                diagnostic.image_width, diagnostic.image_height = 1280, 704
                diagnostic.allow_approximate_semantic_render = True
                old_size = renderer.rasterize_semantic_frame(render, points, semantics, args.gaussian_scale, cam_to_ego, historical_k, palette, diagnostic)
                ref_path = opts.reference / rows[index][f"control_file_path_{cam}"]
                reference = video_frame(ref_path, frame)
                rgb = cv2.imread(info["data_path"])
                save_image(directory / "gt_rgb_native.png", rgb)
                save_image(directory / "current_native.png", native)
                save_image(directory / "reference.png", reference)
                save_image(directory / "rgb_historical_crop.png", renderer.preprocess_frame(rgb))
                variants = {"historical_rerender": old_size, "native_cover": renderer.preprocess_frame(native), "native_direct": cv2.resize(native, (1280, 704))}
                record = {"row": index, "frame": frame, "camera": cam, "scene_name": match["scene_name"], "scene_token": match["scene_token"], "sample_token": token, "sample_data_token": info["sample_data_token"], "source_rgb": info["data_path"], "source_rgb_sha256": digest(info["data_path"]), "occ_path": str(occ_path), "occ_sha256": occ_hash, "reference_video": str(ref_path), "reference_sha256": digest(ref_path), "points": len(points), "native_K": native_k.tolist(), "historical_K": historical_k.tolist(), "directory": directory.name, "metrics": {}}
                for name, image in variants.items():
                    values, mismatch = metrics(reference, image, palette_bgr)
                    record["metrics"][name] = values
                    save_image(directory / f"{name}.png", image)
                    save_image(directory / f"{name}_overlay.png", cv2.addWeighted(reference, 0.5, image, 0.5, 0))
                    heat = np.zeros_like(image)
                    heat[mismatch] = (65, 60, 235)
                    save_image(directory / f"{name}_class_diff.png", heat)
                (directory / "metrics.json").write_text(json.dumps(record, indent=2) + "\n")
                results.append(record)
                print(json.dumps({"done": len(results), "view": directory.name, "historical_agreement": record["metrics"]["historical_rerender"]["class_agreement"], "direct_agreement": record["metrics"]["native_direct"]["class_agreement"]}), flush=True)
    summary = {"views": len(results), "aggregate": {}, "results": results}
    for variant in manifest["variants"]:
        summary["aggregate"][variant] = {key: float(np.mean([r["metrics"][variant][key] for r in results])) for key in ["rgb_mae_0_255", "class_agreement", "foreground_agreement", "foreground_miou", "interior_agreement_excluding_2px_boundary"]}
    (opts.output / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"completed": True, "views": summary["views"], "aggregate": summary["aggregate"]}), flush=True)


if __name__ == "__main__":
    main()
