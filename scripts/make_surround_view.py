#!/usr/bin/env python3
"""Create a four-camera surround-view mosaic from Exo2World output videos."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


LAYOUT = [
    ["CAM_FRONT", "CAM_RIGHT"],
    ["CAM_BACK", "CAM_LEFT"],
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a 2x2 four-camera surround-view video.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--sample-id", default="000000")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=None)
    return parser.parse_args()


def open_caps(input_dir: Path, sample_id: str) -> dict[str, cv2.VideoCapture]:
    caps = {}
    for row in LAYOUT:
        for cam in row:
            path = input_dir / f"{sample_id}_{cam}.mp4"
            if not path.exists():
                raise FileNotFoundError(path)
            cap = cv2.VideoCapture(str(path))
            if not cap.isOpened():
                raise RuntimeError(f"Failed to open {path}")
            caps[cam] = cap
    return caps


def main() -> None:
    args = parse_args()
    sample_id = str(args.sample_id).zfill(6)
    caps = open_caps(args.input_dir, sample_id)

    first_cap = next(iter(caps.values()))
    width = int(first_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(first_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(min(cap.get(cv2.CAP_PROP_FRAME_COUNT) for cap in caps.values()))
    fps = args.fps or first_cap.get(cv2.CAP_PROP_FPS) or 10.0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(args.output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width * len(LAYOUT[0]), height * len(LAYOUT)),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open writer: {args.output}")

    try:
        for _ in range(frame_count):
            rows = []
            for row in LAYOUT:
                frames = []
                for cam in row:
                    ok, frame = caps[cam].read()
                    if not ok:
                        raise RuntimeError(f"Failed to read frame from {cam}")
                    if frame.shape[:2] != (height, width):
                        frame = cv2.resize(frame, (width, height))
                    frames.append(frame)
                rows.append(np.concatenate(frames, axis=1))
            writer.write(np.concatenate(rows, axis=0))
    finally:
        writer.release()
        for cap in caps.values():
            cap.release()

    print(f"Wrote {args.output} ({frame_count} frames, {width * len(LAYOUT[0])}x{height * len(LAYOUT)}, {fps} FPS)")


if __name__ == "__main__":
    main()
