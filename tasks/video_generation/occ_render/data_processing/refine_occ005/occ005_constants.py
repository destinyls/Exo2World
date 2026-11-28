from typing import Dict, Tuple

import numpy as np


# These are the raw channel values used by the original 0.4m GenieDrive
# condition path before writing frames with OpenCV VideoWriter.
LEGACY_OPENCV_SEMANTIC_COLORS = np.zeros((256, 3), dtype=np.uint8)
LEGACY_OPENCV_SEMANTIC_COLORS[:20] = np.asarray(
    [
        [255, 120, 50],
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
        [227, 164, 30],
    ],
    dtype=np.uint8,
)

# All refine_occ005 renderers operate internally in RGB.  To match decoded
# original 0.4m condition videos, use the visual RGB colors obtained after
# OpenCV interprets the legacy raw values as BGR.
SEMANTIC_COLORS = np.zeros((256, 3), dtype=np.uint8)
SEMANTIC_COLORS[:20] = LEGACY_OPENCV_SEMANTIC_COLORS[:20, ::-1]

OCC_CAMERA_INDEX: Dict[str, int] = {
    "CAM_FRONT": 0,
    "CAM_FRONT_RIGHT": 1,
    "CAM_BACK_RIGHT": 2,
    "CAM_BACK": 3,
    "CAM_BACK_LEFT": 4,
    "CAM_FRONT_LEFT": 5,
}
OCC_CAMERA_INDEX_ORDER: Tuple[str, ...] = (
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_FRONT_LEFT",
)
SURROUND_CAMERA_ROWS: Tuple[Tuple[str, ...], ...] = (
    ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT"),
    ("CAM_BACK_RIGHT", "CAM_BACK", "CAM_BACK_LEFT"),
)
SURROUND_CAMERA_ORDER: Tuple[str, ...] = tuple(cam for row in SURROUND_CAMERA_ROWS for cam in row)
