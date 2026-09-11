#!/usr/bin/env python3
"""Audit synchronized RGB, Semantic OCC, and Box Gaussian videos."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger("audit_condition_dataset")


@dataclass(frozen=True)
class VideoProbe:
    path: str
    valid: bool
    frame_count: int = 0
    width: int = 0
    height: int = 0
    error: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit RGB/OCC/Box condition videos referenced by a metadata JSON file.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--root", type=Path, required=True, help="Condition dataset directory.")
    parser.add_argument("--meta", type=Path, required=True, help="Metadata JSON path.")
    parser.add_argument("--min-frames", type=int, default=1)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--clean-meta", type=Path, default=None)
    parser.add_argument(
        "--split-file",
        type=Path,
        default=None,
        help="Optional split.json used to verify scene membership and split disjointness.",
    )
    parser.add_argument(
        "--allowed-splits",
        type=str,
        default=None,
        help="Comma-separated split names allowed in this metadata, for example train,val.",
    )
    parser.add_argument(
        "--grid-output",
        type=Path,
        default=None,
        help="First-frame RGB/OCC/Box grid. Defaults beside the metadata report.",
    )
    parser.add_argument("--grid-row", type=int, default=0, help="Metadata row used for the alignment grid.")
    parser.add_argument("--grid-cell-width", type=int, default=320)
    parser.add_argument("--skip-grid", action="store_true", help="Skip alignment-grid generation.")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_metadata(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"Expected a metadata list in {path}, got {type(payload).__name__}.")
    if not payload:
        raise ValueError(f"Metadata is empty: {path}")
    if not all(isinstance(item, dict) for item in payload):
        raise ValueError(f"Every metadata entry must be an object: {path}")
    return payload


def camera_names(item: dict[str, Any], row_index: int) -> tuple[str, ...]:
    value = item.get("camera_names") or item.get("cam_names")
    if isinstance(value, str):
        names = tuple(part.strip() for part in value.split(",") if part.strip())
    elif isinstance(value, (list, tuple)):
        names = tuple(str(part).strip() for part in value if str(part).strip())
    else:
        raise KeyError(f"Metadata row {row_index} is missing camera_names.")
    if not names or len(names) != len(set(names)):
        raise ValueError(f"Invalid camera_names at row {row_index}: {names}")
    return names


def resolve_path(root: Path, value: Any) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else root / path


def parse_allowed_splits(value: str | None) -> tuple[str, ...]:
    if value is None:
        return tuple()
    names = tuple(part.strip() for part in value.split(",") if part.strip())
    if not names or len(names) != len(set(names)):
        raise ValueError(f"Invalid --allowed-splits value: {value!r}")
    return names


def load_split_definitions(path: Path) -> dict[str, set[str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not payload:
        raise ValueError(f"Expected a non-empty split object in {path}")

    definitions: dict[str, set[str]] = {}
    for split_name, scene_names in payload.items():
        if not isinstance(scene_names, list):
            raise ValueError(f"Expected split[{split_name!r}] to be a list in {path}")
        normalized = [str(name).strip() for name in scene_names]
        if any(not name for name in normalized):
            raise ValueError(f"Split {split_name!r} contains an empty scene name in {path}")
        if len(normalized) != len(set(normalized)):
            raise ValueError(f"Split {split_name!r} contains duplicate scene names in {path}")
        definitions[str(split_name)] = set(normalized)
    return definitions


def audit_split_membership(
    rows: list[dict[str, Any]],
    split_file: Path | None,
    allowed_splits: tuple[str, ...],
) -> dict[str, Any]:
    if split_file is None:
        if allowed_splits:
            raise ValueError("--allowed-splits requires --split-file")
        return {"enabled": False, "valid": None}
    if not allowed_splits:
        raise ValueError("--split-file requires --allowed-splits")

    split_file = split_file.resolve()
    definitions = load_split_definitions(split_file)
    missing_splits = sorted(set(allowed_splits) - set(definitions))
    if missing_splits:
        raise KeyError(f"Unknown allowed splits {missing_splits}; available={sorted(definitions)}")

    overlaps: dict[str, list[str]] = {}
    for left, right in combinations(sorted(definitions), 2):
        shared = sorted(definitions[left] & definitions[right])
        if shared:
            overlaps[f"{left}|{right}"] = shared

    allowed_scenes = set().union(*(definitions[name] for name in allowed_splits))
    missing_scene_id_rows: list[int] = []
    unknown_scenes: dict[str, list[int]] = {}
    forbidden_scenes: dict[str, dict[str, Any]] = {}
    metadata_scenes: set[str] = set()
    for row_index, item in enumerate(rows):
        scene_name = str(item.get("scene_name", "")).strip()
        if not scene_name:
            missing_scene_id_rows.append(row_index)
            continue
        metadata_scenes.add(scene_name)
        memberships = sorted(name for name, values in definitions.items() if scene_name in values)
        if not memberships:
            unknown_scenes.setdefault(scene_name, []).append(row_index)
        elif scene_name not in allowed_scenes:
            record = forbidden_scenes.setdefault(scene_name, {"rows": [], "splits": memberships})
            record["rows"].append(row_index)

    valid = not (overlaps or missing_scene_id_rows or unknown_scenes or forbidden_scenes)
    return {
        "enabled": True,
        "valid": valid,
        "split_file": str(split_file),
        "allowed_splits": list(allowed_splits),
        "metadata_scene_count": len(metadata_scenes),
        "definition_counts": {name: len(values) for name, values in sorted(definitions.items())},
        "overlaps": overlaps,
        "missing_scene_id_rows": missing_scene_id_rows,
        "unknown_scenes": unknown_scenes,
        "forbidden_scenes": forbidden_scenes,
    }


def video_fields(item: dict[str, Any], cam_name: str) -> dict[str, Any]:
    return {
        "rgb": item.get(f"file_path_{cam_name}"),
        "occ": item.get(f"control_file_path_{cam_name}"),
        "box": (
            item.get(f"box_control_file_path_{cam_name}")
            or item.get(f"box_gaussian_file_path_{cam_name}")
            or item.get(f"box_file_path_{cam_name}")
        ),
    }


def referenced_paths(root: Path, rows: list[dict[str, Any]]) -> tuple[tuple[str, ...], dict[str, Path]]:
    expected_order: tuple[str, ...] | None = None
    references: dict[str, Path] = {}
    for row_index, item in enumerate(rows):
        row_order = camera_names(item, row_index)
        if expected_order is None:
            expected_order = row_order
        elif row_order != expected_order:
            raise ValueError(
                f"Inconsistent camera order at row {row_index}: "
                f"expected={expected_order}, got={row_order}"
            )
        for cam_name in row_order:
            for modality, value in video_fields(item, cam_name).items():
                if not value:
                    raise KeyError(f"Metadata row {row_index} is missing {modality} for {cam_name}.")
                path = resolve_path(root, value)
                references[str(path)] = path
    if expected_order is None:
        raise ValueError("No camera order could be resolved.")
    return expected_order, references


def probe_video(path: Path, min_frames: int) -> VideoProbe:
    if not path.exists():
        return VideoProbe(path=str(path), valid=False, error="missing")
    if path.stat().st_size <= 0:
        return VideoProbe(path=str(path), valid=False, error="empty")
    try:
        frame_count, frame = decode_video_head(path)
        height, width = frame.shape[:2]
        if frame_count < min_frames:
            return VideoProbe(
                path=str(path),
                valid=False,
                frame_count=frame_count,
                width=width,
                height=height,
                error=f"short:{frame_count}",
            )
        return VideoProbe(
            path=str(path),
            valid=True,
            frame_count=frame_count,
            width=width,
            height=height,
        )
    except Exception as exc:  # noqa: BLE001 - preserve decoder diagnostics in the report.
        return VideoProbe(path=str(path), valid=False, error=f"{type(exc).__name__}:{exc}")


def decode_video_head(path: Path) -> tuple[int, Any]:
    try:
        from decord import VideoReader
    except ImportError:
        import cv2

        capture = cv2.VideoCapture(str(path))
        try:
            if not capture.isOpened():
                raise ValueError(f"OpenCV cannot open {path}")
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            ok, frame_bgr = capture.read()
            if not ok or frame_bgr is None:
                raise ValueError(f"OpenCV cannot decode the first frame of {path}")
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            return frame_count, frame_rgb
        finally:
            capture.release()

    reader = VideoReader(str(path), num_threads=1)
    frame_count = len(reader)
    if frame_count <= 0:
        raise ValueError(f"No frames in {path}")
    return frame_count, reader[0].asnumpy()


def probe_all(paths: Iterable[Path], min_frames: int, workers: int) -> dict[str, VideoProbe]:
    results: dict[str, VideoProbe] = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = {executor.submit(probe_video, path, min_frames): path for path in paths}
        for completed, future in enumerate(as_completed(futures), start=1):
            probe = future.result()
            results[probe.path] = probe
            if not probe.valid:
                LOGGER.warning("Invalid video: %s (%s)", probe.path, probe.error)
            elif completed % 250 == 0:
                LOGGER.info("Probed %d/%d videos", completed, len(futures))
    return results


def decode_first_frame(path: Path) -> Any:
    _frame_count, frame = decode_video_head(path)
    return frame


def save_alignment_grid(
    root: Path,
    row: dict[str, Any],
    row_index: int,
    output_path: Path,
    cell_width: int,
    overwrite: bool,
) -> None:
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite {output_path}; pass --overwrite.")
    if cell_width <= 0:
        raise ValueError("--grid-cell-width must be positive")

    from PIL import Image, ImageDraw, ImageOps

    cameras = camera_names(row, row_index)
    modality_labels = (("rgb", "RGB"), ("occ", "Semantic OCC"), ("box", "Box Gaussian"))
    frames: dict[tuple[str, str], Any] = {}
    first_size: tuple[int, int] | None = None
    for modality, _label in modality_labels:
        for camera in cameras:
            value = video_fields(row, camera)[modality]
            if not value:
                raise KeyError(f"Metadata row {row_index} is missing {modality} for {camera}.")
            image = Image.fromarray(decode_first_frame(resolve_path(root, value))).convert("RGB")
            frames[(modality, camera)] = image
            if first_size is None:
                first_size = image.size

    if first_size is None:
        raise ValueError(f"No frames resolved for metadata row {row_index}")
    cell_height = max(1, round(cell_width * first_size[1] / first_size[0]))
    row_label_width = 112
    header_height = 28
    canvas = Image.new(
        "RGB",
        (row_label_width + len(cameras) * cell_width, header_height + len(modality_labels) * cell_height),
        color="white",
    )
    draw = ImageDraw.Draw(canvas)
    for column, camera in enumerate(cameras):
        draw.text((row_label_width + column * cell_width + 6, 7), camera, fill="black")
    for row_number, (modality, label) in enumerate(modality_labels):
        top = header_height + row_number * cell_height
        draw.text((6, top + 8), label, fill="black")
        for column, camera in enumerate(cameras):
            fitted = ImageOps.fit(frames[(modality, camera)], (cell_width, cell_height))
            canvas.paste(fitted, (row_label_width + column * cell_width, top))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, quality=95)


def row_errors(
    root: Path,
    rows: list[dict[str, Any]],
    probes: dict[str, VideoProbe],
) -> dict[int, list[str]]:
    errors: dict[int, list[str]] = {}
    for row_index, item in enumerate(rows):
        row_error: list[str] = []
        for cam_name in camera_names(item, row_index):
            modality_probes: dict[str, VideoProbe] = {}
            for modality, value in video_fields(item, cam_name).items():
                path = resolve_path(root, value)
                probe = probes[str(path)]
                modality_probes[modality] = probe
                if not probe.valid:
                    row_error.append(f"{cam_name}/{modality}:{probe.error}")
            valid_probes = [probe for probe in modality_probes.values() if probe.valid]
            signatures = {(probe.frame_count, probe.width, probe.height) for probe in valid_probes}
            if len(valid_probes) == 3 and len(signatures) != 1:
                details = {
                    name: (probe.frame_count, probe.width, probe.height)
                    for name, probe in modality_probes.items()
                }
                row_error.append(f"{cam_name}/shape_mismatch:{details}")
        if row_error:
            errors[row_index] = row_error
    return errors


def write_json(path: Path, payload: Any, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite {path}; pass --overwrite.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    root = args.root.resolve()
    meta_path = args.meta.resolve()
    rows = load_metadata(meta_path)
    order, references = referenced_paths(root, rows)
    allowed_splits = parse_allowed_splits(args.allowed_splits)
    split_report = audit_split_membership(rows, args.split_file, allowed_splits)
    LOGGER.info("Rows=%d cameras=%s videos=%d", len(rows), ",".join(order), len(references))

    probes = probe_all(references.values(), min_frames=args.min_frames, workers=args.workers)
    errors = row_errors(root, rows, probes)
    invalid_videos = [asdict(probe) for probe in probes.values() if not probe.valid]
    grid_path: Path | None = None
    if not args.skip_grid and not errors and split_report.get("valid") is not False:
        if args.grid_row < 0 or args.grid_row >= len(rows):
            raise IndexError(f"--grid-row={args.grid_row} outside metadata row range 0..{len(rows) - 1}")
        grid_path = args.grid_output or meta_path.with_name(f"{meta_path.stem}.first_frame_grid.jpg")
        grid_path = grid_path.resolve()
        save_alignment_grid(
            root=root,
            row=rows[args.grid_row],
            row_index=args.grid_row,
            output_path=grid_path,
            cell_width=args.grid_cell_width,
            overwrite=args.overwrite,
        )

    report = {
        "root": str(root),
        "meta": str(meta_path),
        "camera_names": list(order),
        "total_rows": len(rows),
        "valid_rows": len(rows) - len(errors),
        "invalid_rows": len(errors),
        "total_videos": len(probes),
        "invalid_videos": invalid_videos,
        "row_errors": {str(index): value for index, value in errors.items()},
        "split_audit": split_report,
        "alignment_grid": str(grid_path) if grid_path is not None else None,
        "alignment_grid_requires_manual_review": grid_path is not None,
    }

    report_path = args.report or meta_path.with_name(f"{meta_path.stem}.audit.json")
    write_json(report_path, report, overwrite=args.overwrite)
    if args.clean_meta is not None:
        clean_rows = [item for index, item in enumerate(rows) if index not in errors]
        write_json(args.clean_meta, clean_rows, overwrite=args.overwrite)

    LOGGER.info("Audit report: %s", report_path)
    if grid_path is not None:
        LOGGER.info("Alignment grid (manual review required): %s", grid_path)
    LOGGER.info("Valid rows=%d/%d", report["valid_rows"], report["total_rows"])
    if errors or split_report.get("valid") is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
