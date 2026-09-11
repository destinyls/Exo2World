#!/usr/bin/env python3
"""Create a GT RGB vs generated RGB comparison video."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


CAMERA_LAYOUT = (
    ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT"),
    ("CAM_BACK_RIGHT", "CAM_BACK", "CAM_BACK_LEFT"),
)


@dataclass(frozen=True)
class VideoSpec:
    width: int
    height: int
    frames: int
    fps: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Stack GT six-view RGB and generated six-view RGB into one comparison "
            "video. Inputs can be a prebuilt surround mp4 or six per-camera mp4s."
        )
    )
    parser.add_argument("--gt-surround", type=Path, default=None)
    parser.add_argument("--gt-dir", type=Path, default=None)
    parser.add_argument("--generated-surround", type=Path, default=None)
    parser.add_argument("--generated-dir", type=Path, default=None)
    parser.add_argument("--sample-id", default="000000")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preview", type=Path, default=None)
    parser.add_argument("--fps", type=float, default=None)
    return parser.parse_args()


def ensure_single_source(name: str, surround: Path | None, directory: Path | None) -> None:
    if (surround is None) == (directory is None):
        raise ValueError(f"Provide exactly one of --{name}-surround or --{name}-dir")


def open_video(path: Path) -> cv2.VideoCapture:
    if not path.exists():
        raise FileNotFoundError(path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {path}")
    return cap


def video_spec(cap: cv2.VideoCapture) -> VideoSpec:
    fps = cap.get(cv2.CAP_PROP_FPS) or 12.0
    return VideoSpec(
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        fps=float(fps),
    )


def camera_video_path(directory: Path, sample_id: str, camera: str) -> Path:
    candidates = (
        directory / f"RGB_{sample_id}_{camera}.mp4",
        directory / f"{sample_id}_{camera}.mp4",
        directory / f"{camera}.mp4",
    )
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Missing camera video for {camera} in {directory}")


class SurroundReader:
    def __init__(self, surround: Path | None, directory: Path | None, sample_id: str) -> None:
        self._caps: dict[str, cv2.VideoCapture] = {}
        self._surround_cap: cv2.VideoCapture | None = None
        self._surround_spec: VideoSpec | None = None
        self._camera_width = 0
        self._camera_height = 0

        if surround is not None:
            self._surround_cap = open_video(surround)
            self._surround_spec = video_spec(self._surround_cap)
            return

        assert directory is not None
        for row in CAMERA_LAYOUT:
            for camera in row:
                self._caps[camera] = open_video(camera_video_path(directory, sample_id, camera))

        first_cap = next(iter(self._caps.values()))
        first_spec = video_spec(first_cap)
        self._camera_width = first_spec.width
        self._camera_height = first_spec.height

    @property
    def spec(self) -> VideoSpec:
        if self._surround_spec is not None:
            return self._surround_spec

        frame_count = min(video_spec(cap).frames for cap in self._caps.values())
        fps = next(iter(self._caps.values())).get(cv2.CAP_PROP_FPS) or 12.0
        return VideoSpec(
            width=self._camera_width * 3,
            height=self._camera_height * 2,
            frames=int(frame_count),
            fps=float(fps),
        )

    def read(self) -> np.ndarray | None:
        if self._surround_cap is not None:
            ok, frame = self._surround_cap.read()
            return frame if ok else None

        rows = []
        for row in CAMERA_LAYOUT:
            frames = []
            for camera in row:
                ok, frame = self._caps[camera].read()
                if not ok:
                    return None
                if frame.shape[:2] != (self._camera_height, self._camera_width):
                    frame = cv2.resize(frame, (self._camera_width, self._camera_height))
                frames.append(frame)
            rows.append(np.concatenate(frames, axis=1))
        return np.concatenate(rows, axis=0)

    def release(self) -> None:
        if self._surround_cap is not None:
            self._surround_cap.release()
        for cap in self._caps.values():
            cap.release()


def draw_label(frame: np.ndarray, label: str) -> None:
    cv2.rectangle(frame, (0, 0), (max(118, len(label) * 14), 28), (0, 0, 0), -1)
    cv2.putText(
        frame,
        label,
        (8, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 0),
        1,
        cv2.LINE_AA,
    )


def normalize_size(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    if frame.shape[1] == width and frame.shape[0] == height:
        return frame
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


def write_preview(path: Path, frame: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), frame):
        raise RuntimeError(f"Failed to write preview: {path}")


def main() -> None:
    args = parse_args()
    sample_id = str(args.sample_id).zfill(6)
    ensure_single_source("gt", args.gt_surround, args.gt_dir)
    ensure_single_source("generated", args.generated_surround, args.generated_dir)

    gt_reader = SurroundReader(args.gt_surround, args.gt_dir, sample_id)
    generated_reader = SurroundReader(args.generated_surround, args.generated_dir, sample_id)
    gt_spec = gt_reader.spec
    gen_spec = generated_reader.spec

    width = min(gt_spec.width, gen_spec.width)
    row_height = min(gt_spec.height, gen_spec.height)
    frame_count = min(gt_spec.frames, gen_spec.frames)
    fps = args.fps or gen_spec.fps or gt_spec.fps or 12.0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(args.output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, row_height * 2),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open writer: {args.output}")

    first_frame: np.ndarray | None = None
    try:
        for _ in range(frame_count):
            gt_frame = gt_reader.read()
            generated_frame = generated_reader.read()
            if gt_frame is None or generated_frame is None:
                break

            gt_frame = normalize_size(gt_frame, width, row_height)
            generated_frame = normalize_size(generated_frame, width, row_height)
            draw_label(gt_frame, "GT RGB")
            draw_label(generated_frame, "Generated RGB")
            comparison = np.concatenate((gt_frame, generated_frame), axis=0)
            if first_frame is None:
                first_frame = comparison.copy()
            writer.write(comparison)
    finally:
        writer.release()
        gt_reader.release()
        generated_reader.release()

    if first_frame is None:
        raise RuntimeError("No frames were written")

    preview = args.preview or args.output.with_name(f"{args.output.stem}_preview.png")
    write_preview(preview, first_frame)
    print(
        f"Wrote {args.output} and {preview} "
        f"({frame_count} frames / {fps:g} FPS / {width}x{row_height * 2})"
    )


if __name__ == "__main__":
    main()
