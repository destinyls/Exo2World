#!/usr/bin/env python3
"""Visualize nuScenes official camera-frame boxes for a scene frame."""

import argparse
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import cv2
import numpy as np

PARENT_DIR = Path(__file__).resolve().parent.parent
if str(PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(PARENT_DIR))

from occ005_constants import SURROUND_CAMERA_ORDER


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render official nuScenes camera boxes on RGB images.")
    parser.add_argument("--info_file", type=Path, required=True)
    parser.add_argument("--nuscenes_dataroot", type=Path, required=True)
    parser.add_argument("--nuscenes_version", type=str, default="v1.0-trainval")
    parser.add_argument("--scene_index", type=int, default=0)
    parser.add_argument("--token_index", type=int, default=0)
    parser.add_argument("--frame_stride", type=int, default=6)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=704)
    parser.add_argument("--save_path", type=Path, required=True)
    return parser.parse_args()


def load_cfg(info_file: Path) -> Dict[str, Any]:
    with info_file.open("rb") as handle:
        return pickle.load(handle)


def scale_intrinsic(intrinsic: np.ndarray, width: int, height: int) -> np.ndarray:
    scaled = np.asarray(intrinsic, dtype=np.float64).copy()
    scaled[0, :] *= width / 1600.0
    scaled[1, :] *= height / 900.0
    return scaled


def selected_token(cfg: Dict[str, Any], scene_index: int, token_index: int, frame_stride: int) -> str:
    tokens = list(cfg["scene_tokens"][scene_index][:: max(1, frame_stride)])
    if token_index < 0 or token_index >= len(tokens):
        raise IndexError(f"token_index={token_index} outside selected token length {len(tokens)}")
    return tokens[token_index]


def load_nuscenes(version: str, dataroot: Path) -> Any:
    from nuscenes.nuscenes import NuScenes

    return NuScenes(version=version, dataroot=str(dataroot), verbose=False)


def render_camera(nusc: Any, sample_data_token: str, width: int, height: int) -> np.ndarray:
    image_path, boxes, camera_intrinsic = nusc.get_sample_data(sample_data_token)
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Failed to read image: {image_path}")
    image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
    view = scale_intrinsic(np.asarray(camera_intrinsic, dtype=np.float64), width, height)
    for box in boxes:
        box.render_cv2(image, view=view, normalize=True)
    return image


def label_image(image: np.ndarray, label: str) -> np.ndarray:
    cv2.rectangle(image, (0, 0), (min(image.shape[1], 420), 32), (0, 0, 0), -1)
    cv2.putText(image, label, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
    return image


def make_surround(images: Sequence[np.ndarray]) -> np.ndarray:
    resized: List[np.ndarray] = [cv2.resize(image, (426, 234), interpolation=cv2.INTER_AREA) for image in images]
    return np.concatenate(resized, axis=1)


def main() -> None:
    args = parse_args()
    cfg = load_cfg(args.info_file)
    token = selected_token(cfg, args.scene_index, args.token_index, args.frame_stride)
    info_by_token = {item["token"]: item for item in cfg["infos"]}
    item = info_by_token[token]
    nusc = load_nuscenes(args.nuscenes_version, args.nuscenes_dataroot)

    images = []
    for cam_name in SURROUND_CAMERA_ORDER:
        sample_data_token = item["cams"][cam_name]["sample_data_token"]
        image = render_camera(nusc, sample_data_token, args.width, args.height)
        images.append(label_image(image, cam_name))

    args.save_path.parent.mkdir(parents=True, exist_ok=True)
    surround = make_surround(images)
    if not cv2.imwrite(str(args.save_path), surround):
        raise RuntimeError(f"Failed to write {args.save_path}")
    print(args.save_path)


if __name__ == "__main__":
    main()
