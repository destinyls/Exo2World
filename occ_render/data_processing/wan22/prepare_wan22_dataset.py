#!/usr/bin/env python3
"""Prepare nuScenes OCC videos for Wan2.2 TI2V training.

The tool preserves the existing meta schema and prompts, while resizing/cropping
RGB, Semantic OCC, and Box Gaussian condition videos into Wan2.2's 1280x704
landscape training canvas.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2


CAMERA_NAMES = (
    "CAM_FRONT_LEFT",
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
)
VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


@dataclass(frozen=True)
class MediaTask:
    src: Path
    dst: Path
    width: int
    height: int
    fps: float | None
    overwrite: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Resize/crop OCC training videos for Wan2.2 TI2V.")
    parser.add_argument("--src-dir", type=Path, required=True, help="Source dataset root.")
    parser.add_argument("--src-meta", type=Path, required=True, help="Source meta json/csv.")
    parser.add_argument("--dst-dir", type=Path, required=True, help="Destination dataset root.")
    parser.add_argument("--dst-meta", type=Path, default=None, help="Destination meta path.")
    parser.add_argument("--width", type=int, default=1280, help="Target width.")
    parser.add_argument("--height", type=int, default=704, help="Target height.")
    parser.add_argument("--fps", type=float, default=None, help="Override output FPS. Default keeps source FPS.")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker count.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing converted media.")
    parser.add_argument("--box-control-prefix", default="BOX_GAUSSIAN_OCC005", help="Box condition filename prefix.")
    parser.add_argument("--dry-run", action="store_true", help="Only report discovered media tasks.")
    return parser.parse_args()


def load_meta(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".csv":
        with path.open("r", newline="") as handle:
            return [dict(row) for row in csv.DictReader(handle)]
    with path.open("r") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError(f"Expected list meta in {path}, got {type(data).__name__}")
    return data


def dump_meta(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".csv":
        fieldnames = sorted({key for row in rows for key in row})
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        return
    with path.open("w") as handle:
        json.dump(rows, handle, indent=2, ensure_ascii=False)


def resolve_path(root: Path, value: str | None) -> Path | None:
    if not value:
        return None
    path = Path(value)
    if path.is_absolute():
        return path
    return root / path


def relative_output_path(src_root: Path, src: Path) -> Path:
    try:
        return src.resolve().relative_to(src_root.resolve())
    except ValueError:
        return Path(src.name)


def output_meta_value(src_root: Path, src: Path) -> str:
    return relative_output_path(src_root, src).as_posix()


def infer_box_path(control_src: Path, box_prefix: str) -> Path | None:
    name = control_src.name
    for semantic_prefix in ("SEMANTIC_OCC005", "SEMANTIC_OCC", "SEMANTIC"):
        semantic_marker = f"{semantic_prefix}_"
        if name.startswith(semantic_marker):
            return control_src.with_name(name.replace(semantic_marker, f"{box_prefix}_", 1))
    return None


def media_keys(row: dict[str, Any]) -> list[str]:
    keys: list[str] = []
    for base in ("file_path", "control_file_path", "box_control_file_path", "box_gaussian_file_path", "box_file_path"):
        if row.get(base):
            keys.append(base)
    for cam_name in CAMERA_NAMES:
        for base in ("file_path", "control_file_path", "box_control_file_path", "box_gaussian_file_path", "box_file_path"):
            key = f"{base}_{cam_name}"
            if row.get(key):
                keys.append(key)
    return keys


def cover_resize_crop(frame, width: int, height: int):
    src_h, src_w = frame.shape[:2]
    scale = max(width / src_w, height / src_h)
    resized_w = max(width, int(round(src_w * scale)))
    resized_h = max(height, int(round(src_h * scale)))
    resized = cv2.resize(frame, (resized_w, resized_h), interpolation=cv2.INTER_AREA)
    left = max((resized_w - width) // 2, 0)
    top = max((resized_h - height) // 2, 0)
    return resized[top : top + height, left : left + width]


def convert_image(task: MediaTask) -> str:
    if task.dst.exists() and not task.overwrite:
        return "skipped"
    task.dst.parent.mkdir(parents=True, exist_ok=True)
    image = cv2.imread(str(task.src), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Failed to read image: {task.src}")
    image = cover_resize_crop(image, task.width, task.height)
    if not cv2.imwrite(str(task.dst), image):
        raise ValueError(f"Failed to write image: {task.dst}")
    return "converted"


def convert_video(task: MediaTask) -> str:
    if task.dst.exists() and task.dst.stat().st_size > 0 and not task.overwrite:
        return "skipped"

    task.dst.parent.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(task.src))
    if not capture.isOpened():
        raise ValueError(f"Failed to open video: {task.src}")

    source_fps = capture.get(cv2.CAP_PROP_FPS)
    fps = task.fps or source_fps or 12.0
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(task.dst), fourcc, fps, (task.width, task.height))
    if not writer.isOpened():
        capture.release()
        raise ValueError(f"Failed to open video writer: {task.dst}")

    frame_count = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        writer.write(cover_resize_crop(frame, task.width, task.height))
        frame_count += 1

    capture.release()
    writer.release()
    if frame_count == 0:
        raise ValueError(f"No frames written for {task.src}")
    return "converted"


def convert_media(task: MediaTask) -> str:
    suffix = task.src.suffix.lower()
    if suffix in VIDEO_SUFFIXES:
        return convert_video(task)
    if suffix in IMAGE_SUFFIXES:
        return convert_image(task)
    raise ValueError(f"Unsupported media suffix for {task.src}")


def collect_tasks(
    rows: list[dict[str, Any]],
    src_root: Path,
    dst_root: Path,
    width: int,
    height: int,
    fps: float | None,
    overwrite: bool,
    box_prefix: str,
) -> tuple[list[dict[str, Any]], list[MediaTask]]:
    new_rows: list[dict[str, Any]] = []
    tasks_by_dst: dict[Path, MediaTask] = {}

    def add_task(src: Path | None) -> str | None:
        if src is None:
            return None
        rel = relative_output_path(src_root, src)
        dst = dst_root / rel
        if src.suffix.lower() not in VIDEO_SUFFIXES | IMAGE_SUFFIXES:
            return output_meta_value(src_root, src)
        tasks_by_dst[dst] = MediaTask(src=src, dst=dst, width=width, height=height, fps=fps, overwrite=overwrite)
        return rel.as_posix()

    for row in rows:
        new_row = dict(row)
        for key in media_keys(row):
            src = resolve_path(src_root, row.get(key))
            new_value = add_task(src)
            if new_value is not None:
                new_row[key] = new_value

        for cam_name in CAMERA_NAMES:
            control_key = f"control_file_path_{cam_name}"
            if not row.get(control_key):
                continue
            control_src = resolve_path(src_root, row.get(control_key))
            if control_src is None:
                continue
            inferred_box = infer_box_path(control_src, box_prefix)
            if inferred_box is not None and inferred_box.exists():
                add_task(inferred_box)

        new_row["wan22_preprocess"] = {
            "width": width,
            "height": height,
            "resize": "cover",
            "crop": "center",
        }
        new_rows.append(new_row)

    return new_rows, list(tasks_by_dst.values())


def run_tasks(tasks: list[MediaTask], workers: int) -> None:
    if not tasks:
        logging.info("No media tasks found.")
        return

    converted = 0
    skipped = 0
    with ProcessPoolExecutor(max_workers=max(workers, 1)) as executor:
        futures = {executor.submit(convert_media, task): task for task in tasks}
        for index, future in enumerate(as_completed(futures), start=1):
            task = futures[future]
            status = future.result()
            converted += int(status == "converted")
            skipped += int(status == "skipped")
            if index == 1 or index % 100 == 0 or index == len(tasks):
                logging.info(
                    "Processed %d/%d media files, converted=%d, skipped=%d, latest=%s",
                    index,
                    len(tasks),
                    converted,
                    skipped,
                    task.dst,
                )


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    src_root = args.src_dir.resolve()
    dst_root = args.dst_dir.resolve()
    dst_meta = args.dst_meta or dst_root / args.src_meta.name
    rows = load_meta(args.src_meta)
    new_rows, tasks = collect_tasks(
        rows=rows,
        src_root=src_root,
        dst_root=dst_root,
        width=args.width,
        height=args.height,
        fps=args.fps,
        overwrite=args.overwrite,
        box_prefix=args.box_control_prefix,
    )

    logging.info("Loaded %d meta rows and discovered %d unique media files.", len(rows), len(tasks))
    if args.dry_run:
        for task in tasks[:20]:
            logging.info("DRY RUN %s -> %s", task.src, task.dst)
        logging.info("Dry run complete.")
        return

    run_tasks(tasks, args.workers)
    dump_meta(dst_meta, new_rows)
    logging.info("Wrote Wan2.2 meta to %s", dst_meta)


if __name__ == "__main__":
    main()
