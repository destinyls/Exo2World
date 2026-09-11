import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import cv2
import numpy as np

PARENT_DIR = Path(__file__).resolve().parent.parent
if str(PARENT_DIR) not in sys.path:
    sys.path.append(str(PARENT_DIR))

try:
    from occ005_constants import SEMANTIC_COLORS
    from occ_label_mapping import OCC_LABEL_NAMES
except ImportError:
    from ..occ005_constants import SEMANTIC_COLORS
    from ..occ_label_mapping import OCC_LABEL_NAMES


STATIC_CLASS_NAMES: Dict[int, str] = {
    class_id: OCC_LABEL_NAMES[class_id]
    for class_id in (1, 8, 11, 12, 13, 14, 15, 16)
}

STATIC_CONTRAST_COLORS = np.asarray(SEMANTIC_COLORS).copy()
STATIC_CONTRAST_COLORS[1] = [255, 64, 64]
STATIC_CONTRAST_COLORS[8] = [255, 160, 0]
STATIC_CONTRAST_COLORS[11] = [70, 220, 255]
STATIC_CONTRAST_COLORS[12] = [255, 245, 64]
STATIC_CONTRAST_COLORS[13] = [80, 120, 255]
STATIC_CONTRAST_COLORS[14] = [170, 80, 255]
STATIC_CONTRAST_COLORS[15] = [255, 80, 220]
STATIC_CONTRAST_COLORS[16] = [0, 255, 110]


def get_color_table(palette_name: str) -> np.ndarray:
    if palette_name == "dataset":
        return np.asarray(SEMANTIC_COLORS, dtype=np.uint8)
    if palette_name == "static_contrast":
        return STATIC_CONTRAST_COLORS.astype(np.uint8)
    raise ValueError(f"Unknown color palette: {palette_name}")


def legend_entries(palette_name: str, class_ids: Iterable[int]) -> List[Tuple[str, Tuple[int, int, int]]]:
    color_table = get_color_table(palette_name)
    entries = []
    for class_id in class_ids:
        if class_id < 0 or class_id >= color_table.shape[0]:
            continue
        label = f"{class_id}:{STATIC_CLASS_NAMES.get(class_id, 'class')}"
        color = tuple(int(value) for value in color_table[class_id])
        entries.append((label, color))
    return entries


def append_legend(image: np.ndarray, entries: List[Tuple[str, Tuple[int, int, int]]], row_height: int = 34) -> np.ndarray:
    if not entries:
        return image

    width = image.shape[1]
    legend = np.zeros((row_height, width, 3), dtype=np.uint8)
    x = 12
    for label, color in entries:
        if x > width - 120:
            break
        cv2.rectangle(legend, (x, 8), (x + 18, 26), color, thickness=-1)
        cv2.rectangle(legend, (x, 8), (x + 18, 26), (240, 240, 240), thickness=1)
        cv2.putText(legend, label, (x + 26, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1, cv2.LINE_AA)
        x += 26 + max(74, int(len(label) * 8.6))
    return np.concatenate([image, legend], axis=0)
