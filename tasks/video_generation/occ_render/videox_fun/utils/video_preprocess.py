from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np


def resize_frame_for_model(
    frame: np.ndarray,
    sample_size: Sequence[int],
    *,
    mode: str = "stretch",
    expected_source_size: tuple[int, int] | None = None,
    interpolation: int | None = None,
) -> np.ndarray:
    """Resize one HWC frame to ``(height, width)`` for model input."""
    if frame.ndim not in (2, 3):
        raise ValueError(f"Expected a 2D or 3D frame, got shape {frame.shape}")
    target_height, target_width = (int(sample_size[0]), int(sample_size[1]))
    if min(target_height, target_width) <= 0:
        raise ValueError(f"Target dimensions must be positive, got {target_width}x{target_height}")

    source_height, source_width = frame.shape[:2]
    if expected_source_size is not None:
        expected_height, expected_width = expected_source_size
        if (source_height, source_width) != (expected_height, expected_width):
            raise ValueError(
                "Condition frame must remain at native resolution before model preprocessing: "
                f"got {source_width}x{source_height}, expected {expected_width}x{expected_height}."
            )

    if interpolation is None:
        is_downsample = target_height < source_height or target_width < source_width
        interpolation = cv2.INTER_AREA if is_downsample else cv2.INTER_LINEAR

    if mode == "stretch":
        resized = cv2.resize(frame, (target_width, target_height), interpolation=interpolation)
        return np.ascontiguousarray(resized)
    if mode != "cover":
        raise ValueError(f"Unsupported resize mode {mode!r}; expected 'stretch' or 'cover'")

    scale = max(
        float(target_width) / float(source_width),
        float(target_height) / float(source_height),
    )
    resize_width = max(target_width, int(round(float(source_width) * scale)))
    resize_height = max(target_height, int(round(float(source_height) * scale)))
    resized = cv2.resize(frame, (resize_width, resize_height), interpolation=interpolation)
    crop_left = max((resize_width - target_width) // 2, 0)
    crop_top = max((resize_height - target_height) // 2, 0)
    cropped = resized[crop_top : crop_top + target_height, crop_left : crop_left + target_width]
    if cropped.shape[:2] != (target_height, target_width):
        raise ValueError(
            f"Preprocessed frame has shape {cropped.shape[:2]}, expected {(target_height, target_width)}"
        )
    return np.ascontiguousarray(cropped)
