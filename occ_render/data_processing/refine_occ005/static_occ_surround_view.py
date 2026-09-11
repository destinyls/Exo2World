import logging
import os
from typing import Dict, Sequence

import cv2
import numpy as np

try:
    from occ005_constants import SURROUND_CAMERA_ROWS
except ImportError:
    from .occ005_constants import SURROUND_CAMERA_ROWS


LOGGER = logging.getLogger(__name__)
SURROUND_LAYOUT = [list(row) for row in SURROUND_CAMERA_ROWS]


def add_label_strip(image: np.ndarray, label: str, label_height: int) -> np.ndarray:
    if label_height <= 0:
        return image
    strip = np.zeros((label_height, image.shape[1], 3), dtype=np.uint8)
    baseline = max(18, label_height - 9)
    cv2.putText(strip, label, (12, baseline), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
    return np.concatenate([strip, image], axis=0)


def load_surround_tile(path: str, tile_width: int, label: str, label_height: int, labels: bool) -> np.ndarray:
    image_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise FileNotFoundError(f"Failed to read surround tile: {path}")
    image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    if tile_width > 0 and image.shape[1] != tile_width:
        tile_height = max(1, int(round(image.shape[0] * tile_width / image.shape[1])))
        image = cv2.resize(image, (tile_width, tile_height), interpolation=cv2.INTER_AREA)
    if labels:
        image = add_label_strip(image, label, label_height)
    return image


def required_surround_cameras(layout: Sequence[Sequence[str]] = SURROUND_LAYOUT) -> Sequence[str]:
    return [cam for row in layout for cam in row]


def make_surround_image(
    camera_paths: Dict[str, str],
    output_path: str,
    tile_width: int,
    labels: bool,
    label_height: int,
) -> str:
    missing = [cam for cam in required_surround_cameras() if cam not in camera_paths]
    if missing:
        raise KeyError(f"Cannot make surround image, missing camera outputs: {missing}")

    rows = []
    target_height = None
    target_width = None
    for row in SURROUND_LAYOUT:
        tiles = [
            load_surround_tile(
                path=camera_paths[cam],
                tile_width=tile_width,
                label=cam,
                label_height=label_height,
                labels=labels,
            )
            for cam in row
        ]
        if target_height is None:
            target_height = tiles[0].shape[0]
            target_width = tiles[0].shape[1]
        normalized_tiles = []
        for tile in tiles:
            if tile.shape[:2] != (target_height, target_width):
                tile = cv2.resize(tile, (target_width, target_height), interpolation=cv2.INTER_AREA)
            normalized_tiles.append(tile)
        rows.append(np.concatenate(normalized_tiles, axis=1))

    surround = np.concatenate(rows, axis=0)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    if not cv2.imwrite(output_path, cv2.cvtColor(surround, cv2.COLOR_RGB2BGR)):
        raise RuntimeError(f"Failed to write surround image: {output_path}")
    LOGGER.info("Wrote surround image: %s", output_path)
    return output_path
