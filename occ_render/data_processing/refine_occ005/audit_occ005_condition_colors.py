#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence

import cv2
import numpy as np

try:
    from occ005_constants import SEMANTIC_COLORS, SURROUND_CAMERA_ORDER
except ImportError:
    from .occ005_constants import SEMANTIC_COLORS, SURROUND_CAMERA_ORDER


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit OCC005 semantic condition color/config consistency.")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--scene_count", type=int, default=700)
    parser.add_argument("--scene_start", type=int, default=0)
    parser.add_argument("--num_scenes", type=int, default=None)
    parser.add_argument("--expected_color_order", choices=("rgb", "legacy_opencv"), default="rgb")
    parser.add_argument("--sample_cameras", nargs="+", default=["CAM_FRONT"])
    parser.add_argument("--max_bad_examples", type=int, default=30)
    parser.add_argument("--distance_margin", type=float, default=8.0)
    return parser.parse_args()


def config_path(output_dir: Path, scene_index: int) -> Path:
    return output_dir / f"OCC005_CONFIG_{scene_index:06d}.json"


def semantic_path(output_dir: Path, scene_index: int, cam_name: str) -> Path:
    return output_dir / f"SEMANTIC_OCC005_{scene_index:06d}_{cam_name}.mp4"


def read_config_color_order(path: Path) -> str:
    if not path.exists():
        return "missing_config"
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return "bad_config_json"
    config = record.get("config", record)
    value = config.get("semantic_condition_color_order")
    return str(value) if value is not None else "missing_key"


def read_first_rgb(path: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    try:
        ok, frame_bgr = cap.read()
    finally:
        cap.release()
    if not ok or frame_bgr is None:
        raise RuntimeError(f"Failed to read first video frame: {path}")
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)


def mean_nearest_distance(frame_rgb: np.ndarray, palette: np.ndarray) -> float:
    flat = frame_rgb.reshape(-1, 3).astype(np.float32)
    colors = palette.astype(np.float32)
    chunk = 250_000
    total = 0.0
    count = 0
    for start in range(0, flat.shape[0], chunk):
        part = flat[start : start + chunk]
        dist = np.sqrt(((part[:, None, :] - colors[None, :, :]) ** 2).sum(axis=2))
        total += float(dist.min(axis=1).sum())
        count += int(part.shape[0])
    return total / max(1, count)


def selected_indices(args: argparse.Namespace) -> Sequence[int]:
    end = args.scene_count if args.num_scenes is None else min(args.scene_count, args.scene_start + args.num_scenes)
    return list(range(args.scene_start, end))


def main() -> None:
    args = parse_args()
    palette_rgb = SEMANTIC_COLORS[:20]
    palette_swapped = palette_rgb[:, ::-1]
    color_order_counts: Dict[str, int] = {}
    wrong_config: List[int] = []
    suspicious_colors: List[str] = []
    missing_videos: List[str] = []

    for scene_index in selected_indices(args):
        order = read_config_color_order(config_path(args.output_dir, scene_index))
        color_order_counts[order] = color_order_counts.get(order, 0) + 1
        if order != args.expected_color_order:
            wrong_config.append(scene_index)

        if order != args.expected_color_order:
            continue
        for cam_name in args.sample_cameras:
            if cam_name == "all":
                cameras = SURROUND_CAMERA_ORDER
            else:
                cameras = (cam_name,)
            for camera in cameras:
                path = semantic_path(args.output_dir, scene_index, camera)
                if not path.exists():
                    missing_videos.append(f"{scene_index:06d}:{camera}")
                    continue
                frame_rgb = read_first_rgb(path)
                rgb_dist = mean_nearest_distance(frame_rgb, palette_rgb)
                swapped_dist = mean_nearest_distance(frame_rgb, palette_swapped)
                if swapped_dist + args.distance_margin < rgb_dist:
                    suspicious_colors.append(
                        f"{scene_index:06d}:{camera}:rgb_dist={rgb_dist:.2f}:swapped_dist={swapped_dist:.2f}"
                    )

    print("semantic_condition_color_order counts:", color_order_counts)
    print(f"wrong/missing config scenes: {len(wrong_config)}")
    if wrong_config:
        print("first wrong/missing config scenes:", wrong_config[: args.max_bad_examples])
    print(f"missing sampled semantic videos: {len(missing_videos)}")
    if missing_videos:
        print("first missing videos:", missing_videos[: args.max_bad_examples])
    print(f"suspicious swapped-color sampled videos: {len(suspicious_colors)}")
    if suspicious_colors:
        print("first suspicious videos:", suspicious_colors[: args.max_bad_examples])


if __name__ == "__main__":
    main()
