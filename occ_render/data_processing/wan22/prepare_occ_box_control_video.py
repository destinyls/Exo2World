from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np


CAM_NAMES = (
    "CAM_FRONT_LEFT",
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
)

LOGGER = logging.getLogger("prepare_occ_box_control_video")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compose Semantic OCC and Box Gaussian videos into one Wan2.2-Fun control video."
    )
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--meta_in", type=Path, required=True)
    parser.add_argument("--meta_out", type=Path, required=True)
    parser.add_argument("--semantic_prefix", type=str, default="SEMANTIC_OCC005")
    parser.add_argument("--box_prefix", type=str, default="BOX_GAUSSIAN_OCC005")
    parser.add_argument("--output_prefix", type=str, default="OCC_BOX_CONTROL")
    parser.add_argument("--box_alpha", type=float, default=0.65)
    parser.add_argument("--box_threshold", type=int, default=8)
    parser.add_argument("--fourcc", type=str, default="mp4v")
    parser.add_argument("--fps", type=float, default=12.0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_meta(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        meta = json.load(f)
    if not isinstance(meta, list):
        raise ValueError(f"Expected list metadata: {path}")
    return meta


def write_meta(path: Path, meta: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
        f.write("\n")


def resolve_existing_video(data_root: Path, row: dict[str, Any], key: str, fallback: Path) -> Path:
    value = row.get(key)
    if value:
        path = Path(value)
        if not path.is_absolute():
            path = data_root / path
        if path.exists():
            return path
    if fallback.exists():
        return fallback
    raise FileNotFoundError(f"Cannot resolve video for {key}: {fallback}")


def open_capture(path: Path) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Failed to open video: {path}")
    return cap


def make_writer(path: Path, width: int, height: int, fps: float, fourcc_name: str) -> cv2.VideoWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*fourcc_name)
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to create video writer: {path}")
    return writer


def composite_frame(semantic_bgr: np.ndarray, box_bgr: np.ndarray, box_alpha: float, threshold: int) -> np.ndarray:
    if semantic_bgr.shape != box_bgr.shape:
        box_bgr = cv2.resize(box_bgr, (semantic_bgr.shape[1], semantic_bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
    box_mask = np.any(box_bgr > threshold, axis=2)
    if not np.any(box_mask):
        return semantic_bgr
    blended = semantic_bgr.astype(np.float32)
    box_float = box_bgr.astype(np.float32)
    blended[box_mask] = (1.0 - box_alpha) * blended[box_mask] + box_alpha * box_float[box_mask]
    return np.clip(blended, 0, 255).astype(np.uint8)


def compose_video(
    semantic_path: Path,
    box_path: Path,
    output_path: Path,
    fps: float,
    fourcc_name: str,
    box_alpha: float,
    box_threshold: int,
    overwrite: bool,
) -> None:
    if output_path.exists() and not overwrite:
        LOGGER.info("Skip existing %s", output_path)
        return

    tmp_output_path = output_path.with_name(f"{output_path.stem}.tmp{output_path.suffix}")
    if tmp_output_path.exists():
        tmp_output_path.unlink()

    sem_cap = open_capture(semantic_path)
    box_cap = open_capture(box_path)
    try:
        width = int(sem_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(sem_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        source_fps = sem_cap.get(cv2.CAP_PROP_FPS)
        writer_fps = source_fps if source_fps and source_fps > 0 else fps
        writer = make_writer(tmp_output_path, width, height, writer_fps, fourcc_name)
        try:
            frame_count = 0
            while True:
                ok_sem, sem_frame = sem_cap.read()
                ok_box, box_frame = box_cap.read()
                if not ok_sem or not ok_box:
                    break
                writer.write(composite_frame(sem_frame, box_frame, box_alpha, box_threshold))
                frame_count += 1
            if frame_count == 0:
                raise RuntimeError(f"No frames written for {output_path}")
        finally:
            writer.release()
        tmp_output_path.replace(output_path)
    except Exception:
        if tmp_output_path.exists():
            tmp_output_path.unlink()
        raise
    finally:
        sem_cap.release()
        box_cap.release()


def relative_to_root(path: Path, data_root: Path) -> str:
    try:
        return str(path.relative_to(data_root))
    except ValueError:
        return str(path)


def process_row(
    row: dict[str, Any],
    sample_idx: int,
    data_root: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    updated = dict(row)
    for cam_name in CAM_NAMES:
        semantic_fallback = data_root / f"{args.semantic_prefix}_{sample_idx:06d}_{cam_name}.mp4"
        box_fallback = data_root / f"{args.box_prefix}_{sample_idx:06d}_{cam_name}.mp4"
        semantic_path = resolve_existing_video(
            data_root,
            row,
            f"control_file_path_{cam_name}",
            semantic_fallback,
        )
        box_path = resolve_existing_video(
            data_root,
            row,
            f"box_control_file_path_{cam_name}",
            box_fallback,
        )
        output_path = data_root / f"{args.output_prefix}_{sample_idx:06d}_{cam_name}.mp4"
        compose_video(
            semantic_path=semantic_path,
            box_path=box_path,
            output_path=output_path,
            fps=args.fps,
            fourcc_name=args.fourcc,
            box_alpha=args.box_alpha,
            box_threshold=args.box_threshold,
            overwrite=args.overwrite,
        )
        updated[f"control_file_path_{cam_name}"] = relative_to_root(output_path, data_root)
    return updated


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    args = parse_args()
    data_root = args.data_root.resolve()
    meta = load_meta(args.meta_in)
    limit = len(meta) if args.limit is None else min(args.limit, len(meta))

    updated_meta = [dict(row) for row in meta]
    if args.num_workers <= 1:
        for sample_idx, row in enumerate(meta[:limit]):
            LOGGER.info("Compose sample %06d", sample_idx)
            updated_meta[sample_idx] = process_row(row, sample_idx, data_root, args)
    else:
        LOGGER.info("Compose %d samples with %d workers", limit, args.num_workers)
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.num_workers) as executor:
            future_to_idx = {
                executor.submit(process_row, meta[sample_idx], sample_idx, data_root, args): sample_idx
                for sample_idx in range(limit)
            }
            for future in concurrent.futures.as_completed(future_to_idx):
                sample_idx = future_to_idx[future]
                updated_meta[sample_idx] = future.result()
                LOGGER.info("Finished sample %06d", sample_idx)

    write_meta(args.meta_out, updated_meta)
    LOGGER.info("Wrote updated metadata: %s", args.meta_out)


if __name__ == "__main__":
    main()
