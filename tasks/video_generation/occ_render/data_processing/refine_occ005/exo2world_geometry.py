from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import cv2
import numpy as np

SOURCE_IMAGE_WIDTH = 1920
SOURCE_IMAGE_HEIGHT = 1080
TARGET_IMAGE_WIDTH = 1280
TARGET_IMAGE_HEIGHT = 704

OCC_COARSE_ORIGIN = (-64.0, -64.0, -6.0)
OCC_COARSE_RES = (0.1, 0.1, 0.1)
OCC_FRAME = "ego"


@dataclass(frozen=True)
class ImagePreprocess:
    source_width: int
    source_height: int
    resize_width: int
    resize_height: int
    target_width: int
    target_height: int
    crop_left: int
    crop_top: int
    resize: str = "cover"
    crop: str = "center"

    def to_dict(self) -> dict[str, int | str]:
        return asdict(self)


def compute_image_preprocess(
    target_width: int = TARGET_IMAGE_WIDTH,
    target_height: int = TARGET_IMAGE_HEIGHT,
    source_width: int = SOURCE_IMAGE_WIDTH,
    source_height: int = SOURCE_IMAGE_HEIGHT,
) -> ImagePreprocess:
    if min(source_width, source_height, target_width, target_height) <= 0:
        raise ValueError("Source and target image dimensions must be positive")
    scale = max(float(target_width) / float(source_width), float(target_height) / float(source_height))
    resize_width = max(int(target_width), int(round(float(source_width) * scale)))
    resize_height = max(int(target_height), int(round(float(source_height) * scale)))
    crop_left = max((resize_width - int(target_width)) // 2, 0)
    crop_top = max((resize_height - int(target_height)) // 2, 0)
    return ImagePreprocess(
        source_width=int(source_width),
        source_height=int(source_height),
        resize_width=resize_width,
        resize_height=resize_height,
        target_width=int(target_width),
        target_height=int(target_height),
        crop_left=crop_left,
        crop_top=crop_top,
    )


def preprocess_frame(
    frame: np.ndarray,
    target_width: int = TARGET_IMAGE_WIDTH,
    target_height: int = TARGET_IMAGE_HEIGHT,
) -> np.ndarray:
    preprocess = compute_image_preprocess(target_width=target_width, target_height=target_height)
    resized = cv2.resize(
        frame,
        (preprocess.resize_width, preprocess.resize_height),
        interpolation=cv2.INTER_AREA,
    )
    y0 = preprocess.crop_top
    x0 = preprocess.crop_left
    cropped = resized[y0 : y0 + preprocess.target_height, x0 : x0 + preprocess.target_width]
    if cropped.shape[:2] != (preprocess.target_height, preprocess.target_width):
        raise ValueError(
            "Preprocessed frame has unexpected shape "
            f"{cropped.shape[:2]}, expected {(preprocess.target_height, preprocess.target_width)}"
        )
    return np.ascontiguousarray(cropped)


def scale_intrinsic(
    intrinsic: Sequence[Sequence[float]] | np.ndarray,
    target_width: int = TARGET_IMAGE_WIDTH,
    target_height: int = TARGET_IMAGE_HEIGHT,
    dtype: np.dtype | type = np.float64,
    *,
    source_width: int = SOURCE_IMAGE_WIDTH,
    source_height: int = SOURCE_IMAGE_HEIGHT,
) -> np.ndarray:
    preprocess = compute_image_preprocess(
        target_width=target_width, target_height=target_height,
        source_width=source_width, source_height=source_height,
    )
    scaled = np.asarray(intrinsic, dtype=dtype).copy()
    scale_x = float(preprocess.resize_width) / float(preprocess.source_width)
    scale_y = float(preprocess.resize_height) / float(preprocess.source_height)
    scaled[0, :] *= scale_x
    scaled[1, :] *= scale_y
    scaled[0, 2] -= float(preprocess.crop_left)
    scaled[1, 2] -= float(preprocess.crop_top)
    return scaled


def image_preprocess_metadata(
    target_width: int = TARGET_IMAGE_WIDTH,
    target_height: int = TARGET_IMAGE_HEIGHT,
) -> dict[str, int | str]:
    return compute_image_preprocess(target_width=target_width, target_height=target_height).to_dict()
