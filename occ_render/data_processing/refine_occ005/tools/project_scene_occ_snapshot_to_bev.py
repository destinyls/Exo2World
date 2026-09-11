import argparse
import glob
import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, Sequence, Tuple

import cv2
import numpy as np

PARENT_DIR = Path(__file__).resolve().parent.parent
if str(PARENT_DIR) not in sys.path:
    sys.path.append(str(PARENT_DIR))

try:
    from occ_label_mapping import OCC_LABEL_NAMES
except ImportError:
    from .occ_label_mapping import OCC_LABEL_NAMES


LOGGER = logging.getLogger(__name__)


UNIFIED_COLORS = np.zeros((256, 3), dtype=np.uint8)
UNIFIED_COLORS[:20] = np.asarray(
    [
        [70, 130, 255],
        [255, 192, 203],
        [255, 255, 0],
        [0, 150, 245],
        [0, 255, 255],
        [255, 127, 0],
        [255, 0, 0],
        [255, 240, 150],
        [135, 60, 0],
        [160, 32, 240],
        [255, 0, 255],
        [139, 137, 137],
        [75, 0, 75],
        [150, 240, 80],
        [230, 230, 250],
        [0, 175, 0],
        [0, 255, 127],
        [222, 155, 161],
        [140, 62, 69],
        [70, 130, 255],
    ],
    dtype=np.uint8,
)
UNIFIED_COLORS[1] = [255, 64, 64]
UNIFIED_COLORS[2] = [255, 255, 0]
UNIFIED_COLORS[3] = [0, 150, 245]
UNIFIED_COLORS[4] = [0, 255, 255]
UNIFIED_COLORS[5] = [255, 127, 0]
UNIFIED_COLORS[6] = [255, 0, 0]
UNIFIED_COLORS[7] = [255, 240, 150]
UNIFIED_COLORS[8] = [255, 160, 0]
UNIFIED_COLORS[9] = [160, 32, 240]
UNIFIED_COLORS[10] = [255, 0, 255]
UNIFIED_COLORS[11] = [70, 220, 255]
UNIFIED_COLORS[12] = [255, 245, 64]
UNIFIED_COLORS[13] = [80, 120, 255]
UNIFIED_COLORS[14] = [170, 80, 255]
UNIFIED_COLORS[15] = [255, 80, 220]
UNIFIED_COLORS[16] = [0, 255, 110]
UNIFIED_COLORS[17] = [120, 120, 120]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render a unified scene OCC snapshot as a BEV image.")
    parser.add_argument("--snapshot_dir", type=str, required=True)
    parser.add_argument("--save_path", type=str, required=True)
    parser.add_argument("--pixel_size", type=float, default=0.1)
    parser.add_argument("--min_valid_votes", type=int, default=0)
    parser.add_argument("--num_classes", type=int, default=20)
    parser.add_argument("--crop_to_occupied", action="store_true")
    parser.add_argument("--crop_margin_pixels", type=int, default=24)
    parser.add_argument("--draw_legend", action="store_true")
    parser.add_argument("--legend_row_height", type=int, default=32)
    parser.add_argument("--chunk_size", type=int, default=1_000_000)
    return parser.parse_args()


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")


def load_json(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_snapshot_metadata(snapshot_dir: str) -> Dict:
    local = os.path.join(snapshot_dir, "metadata.json")
    if os.path.exists(local):
        metadata = load_json(local)
        if "world_grid" in metadata:
            return metadata
    root = os.path.abspath(os.path.join(snapshot_dir, "..", ".."))
    root_metadata = os.path.join(root, "metadata.json")
    if os.path.exists(root_metadata):
        return load_json(root_metadata)
    raise FileNotFoundError(f"Could not locate metadata for snapshot: {snapshot_dir}")


def iter_snapshot_chunks(
    snapshot_dir: str,
    chunk_size: int,
    min_valid_votes: int,
) -> Iterable[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    for path in sorted(glob.glob(os.path.join(snapshot_dir, "tiles", "*.npz"))):
        with np.load(path) as data:
            grid_xyz = data["grid_xyz"].astype(np.int64)
            class_votes = data["class_votes"].astype(np.uint16)
            valid_votes = data["valid_votes"].astype(np.int32) if "valid_votes" in data else class_votes.sum(axis=0)
            source_type = data["source_type"].astype(np.uint8) if "source_type" in data else np.zeros((grid_xyz.shape[0],), dtype=np.uint8)
            grid_keys = data["grid_keys"].astype(np.int64) if "grid_keys" in data else np.arange(grid_xyz.shape[0], dtype=np.int64)
            keep = valid_votes >= int(min_valid_votes)
            grid_xyz = grid_xyz[keep]
            class_votes = class_votes[:, keep]
            source_type = source_type[keep]
            grid_keys = grid_keys[keep]
        for start in range(0, grid_xyz.shape[0], chunk_size):
            end = min(start + chunk_size, grid_xyz.shape[0])
            yield grid_xyz[start:end], class_votes[:, start:end], source_type[start:end], grid_keys[start:end]


def update_bev_buffers(
    semantic_buffer: np.ndarray,
    vote_buffer: np.ndarray,
    z_buffer: np.ndarray,
    source_buffer: np.ndarray,
    key_buffer: np.ndarray,
    grid_xyz: np.ndarray,
    class_votes: np.ndarray,
    source_type: np.ndarray,
    grid_keys: np.ndarray,
    scale: float,
) -> int:
    winner_class = np.argmax(class_votes, axis=0).astype(np.int64)
    winner_votes = np.max(class_votes, axis=0).astype(np.int32)
    px = np.floor(grid_xyz[:, 0].astype(np.float64) * scale).astype(np.int64)
    py = np.floor(grid_xyz[:, 1].astype(np.float64) * scale).astype(np.int64)
    height, width = semantic_buffer.shape
    valid = (px >= 0) & (px < width) & (py >= 0) & (py < height)
    if not np.any(valid):
        return 0

    px = px[valid]
    py = py[valid]
    z = grid_xyz[valid, 2].astype(np.int32)
    winner_class = winner_class[valid]
    winner_votes = winner_votes[valid]
    source_type = source_type[valid]
    grid_keys = grid_keys[valid]

    rows = height - 1 - py
    priority_source = np.where(source_type == 2, 2, np.where(source_type == 3, 1, 0)).astype(np.int32)
    linear = rows * width + px
    order = np.lexsort((grid_keys, -priority_source, -z, -winner_votes, linear))
    linear_sorted = linear[order]
    first = np.concatenate([[True], linear_sorted[1:] != linear_sorted[:-1]])
    chosen = order[first]

    row = rows[chosen]
    col = px[chosen]
    better = winner_votes[chosen] > vote_buffer[row, col]
    tied_votes = winner_votes[chosen] == vote_buffer[row, col]
    better |= tied_votes & (z[chosen] > z_buffer[row, col])
    tied_z = tied_votes & (z[chosen] == z_buffer[row, col])
    better |= tied_z & (priority_source[chosen] > source_buffer[row, col])
    tied_source = tied_z & (priority_source[chosen] == source_buffer[row, col])
    better |= tied_source & (grid_keys[chosen] < key_buffer[row, col])
    if not np.any(better):
        return 0

    selected = chosen[better]
    selected_row = rows[selected]
    selected_col = px[selected]
    semantic_buffer[selected_row, selected_col] = np.clip(winner_class[selected], 0, 255).astype(np.uint8)
    vote_buffer[selected_row, selected_col] = winner_votes[selected]
    z_buffer[selected_row, selected_col] = z[selected]
    source_buffer[selected_row, selected_col] = priority_source[selected]
    key_buffer[selected_row, selected_col] = grid_keys[selected]
    return int(selected.shape[0])


def crop_to_occupied_pixels(image: np.ndarray, mask: np.ndarray, margin: int) -> np.ndarray:
    ys, xs = np.where(mask)
    if xs.shape[0] == 0:
        return image
    x0 = max(0, int(xs.min()) - margin)
    y0 = max(0, int(ys.min()) - margin)
    x1 = min(image.shape[1], int(xs.max()) + margin + 1)
    y1 = min(image.shape[0], int(ys.max()) + margin + 1)
    return image[y0:y1, x0:x1]


def append_legend(image: np.ndarray, semantic: np.ndarray, row_height: int) -> np.ndarray:
    present = [int(value) for value in sorted(np.unique(semantic)) if value > 0 and value < len(OCC_LABEL_NAMES)]
    if not present:
        return image
    legend = np.zeros((row_height, image.shape[1], 3), dtype=np.uint8)
    x = 12
    for class_id in present:
        label = f"{class_id}:{OCC_LABEL_NAMES[class_id]}"
        if x + 120 > image.shape[1]:
            break
        color = tuple(int(value) for value in UNIFIED_COLORS[class_id])
        cv2.rectangle(legend, (x, 7), (x + 18, 25), color, thickness=-1)
        cv2.rectangle(legend, (x, 7), (x + 18, 25), (235, 235, 235), thickness=1)
        cv2.putText(legend, label, (x + 25, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (235, 235, 235), 1, cv2.LINE_AA)
        x += 26 + max(74, int(len(label) * 8.4))
    return np.concatenate([image, legend], axis=0)


def render_bev(args: argparse.Namespace) -> None:
    metadata = load_snapshot_metadata(args.snapshot_dir)
    global_shape = tuple(int(value) for value in metadata["world_grid"]["shape"])
    fine_res = float(metadata["fusion"]["fine_res"])
    if args.pixel_size <= 0.0:
        raise ValueError(f"pixel_size must be positive, got {args.pixel_size}")
    scale = fine_res / float(args.pixel_size)
    width = max(1, int(np.ceil(global_shape[0] * scale)))
    height = max(1, int(np.ceil(global_shape[1] * scale)))

    semantic_buffer = np.zeros((height, width), dtype=np.uint8)
    vote_buffer = np.full((height, width), -1, dtype=np.int32)
    z_buffer = np.full((height, width), np.iinfo(np.int32).min, dtype=np.int32)
    source_buffer = np.full((height, width), -1, dtype=np.int32)
    key_buffer = np.full((height, width), np.iinfo(np.int64).max, dtype=np.int64)

    updated = 0
    for grid_xyz, class_votes, source_type, grid_keys in iter_snapshot_chunks(
        args.snapshot_dir,
        args.chunk_size,
        args.min_valid_votes,
    ):
        updated += update_bev_buffers(
            semantic_buffer,
            vote_buffer,
            z_buffer,
            source_buffer,
            key_buffer,
            grid_xyz,
            class_votes,
            source_type,
            grid_keys,
            scale,
        )

    mask = vote_buffer >= 0
    image = UNIFIED_COLORS[np.clip(semantic_buffer, 0, UNIFIED_COLORS.shape[0] - 1)]
    image[~mask] = 0
    if args.crop_to_occupied:
        image = crop_to_occupied_pixels(image, mask, args.crop_margin_pixels)
    if args.draw_legend:
        image = append_legend(image, semantic_buffer[mask], args.legend_row_height)

    os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
    if not cv2.imwrite(args.save_path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
        raise RuntimeError(f"Failed to write BEV image: {args.save_path}")
    LOGGER.info("BEV updated_pixels=%d image_shape=%s output=%s", updated, image.shape[:2], args.save_path)


def main() -> None:
    configure_logging()
    render_bev(parse_args())


if __name__ == "__main__":
    main()
