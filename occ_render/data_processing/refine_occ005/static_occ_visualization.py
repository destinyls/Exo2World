import os
from typing import Sequence, Tuple

import cv2
import numpy as np

try:
    from static_occ_fusion_utils import SEMANTIC_COLORS
except ImportError:
    from .static_occ_fusion_utils import SEMANTIC_COLORS


def export_bev_png(
    tile_paths: Sequence[str],
    output_path: str,
    global_origin: Sequence[float],
    global_shape: Tuple[int, int, int],
    fine_res: float,
    pixel_size: float,
) -> int:
    if pixel_size <= 0.0:
        raise ValueError(f"pixel_size must be positive, got {pixel_size}")

    scale = float(fine_res) / float(pixel_size)
    width = max(1, int(np.ceil(global_shape[0] * scale)))
    height = max(1, int(np.ceil(global_shape[1] * scale)))
    image = np.zeros((height, width, 3), dtype=np.uint8)
    best_score = np.full((height, width), -1.0, dtype=np.float32)
    best_z = np.full((height, width), -1, dtype=np.int32)

    total_points = 0
    for path in tile_paths:
        with np.load(path) as data:
            grid_xyz = data["grid_xyz"].astype(np.int64)
            if grid_xyz.shape[0] == 0:
                continue
            semantic = data["semantic"].astype(np.uint8)
            occ_score = data["occ_score"].astype(np.float32)

        px = np.floor(grid_xyz[:, 0].astype(np.float64) * scale).astype(np.int64)
        py = np.floor(grid_xyz[:, 1].astype(np.float64) * scale).astype(np.int64)
        valid = (px >= 0) & (px < width) & (py >= 0) & (py < height)
        if not np.any(valid):
            continue

        px = px[valid]
        py = py[valid]
        z = grid_xyz[valid, 2]
        score = occ_score[valid]
        sem = semantic[valid]
        rows = height - 1 - py

        order = np.lexsort((z, score))
        for idx in order:
            row = rows[idx]
            col = px[idx]
            if score[idx] > best_score[row, col] or (
                np.isclose(score[idx], best_score[row, col]) and z[idx] > best_z[row, col]
            ):
                best_score[row, col] = score[idx]
                best_z[row, col] = z[idx]
                image[row, col] = SEMANTIC_COLORS[int(sem[idx])]
        total_points += int(valid.sum())

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(output_path, image_bgr):
        raise RuntimeError(f"Failed to write BEV image: {output_path}")
    return total_points
