#!/usr/bin/env python3
"""Training-free quality scoring and selection for multi-camera inference videos."""

from __future__ import annotations

import json
import math
import re
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")


@dataclass(frozen=True)
class CandidateConfig:
    name: str
    seed: int
    guidance_scale: float
    shift: float
    num_inference_steps: int


@dataclass(frozen=True)
class QualityConfig:
    expected_frames: int
    expected_fps: float
    fps_tolerance: float = 0.25
    analysis_width: int = 320
    temporal_stride: int = 1
    max_blank_fraction: float = 0.10
    max_clipped_fraction: float = 0.80


def _finite_float(value: Any, label: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return parsed


def _candidate_from_mapping(raw: Mapping[str, Any], defaults: CandidateConfig) -> CandidateConfig:
    name = str(raw.get("name", "")).strip()
    if not _SAFE_NAME.fullmatch(name):
        raise ValueError(f"Invalid candidate name {name!r}; use 1-80 safe filename characters")
    seed = int(raw.get("seed", defaults.seed))
    guidance_scale = _finite_float(raw.get("guidance_scale", defaults.guidance_scale), "guidance_scale")
    shift = _finite_float(raw.get("shift", defaults.shift), "shift")
    num_inference_steps = int(raw.get("num_inference_steps", defaults.num_inference_steps))
    if not 0 <= seed < 2**63:
        raise ValueError(f"seed must be in [0, 2**63), got {seed}")
    if not 1.0 <= guidance_scale <= 30.0:
        raise ValueError(f"guidance_scale must be in [1, 30], got {guidance_scale}")
    if not 0.01 <= shift <= 100.0:
        raise ValueError(f"shift must be in [0.01, 100], got {shift}")
    if not 1 <= num_inference_steps <= 200:
        raise ValueError(f"num_inference_steps must be in [1, 200], got {num_inference_steps}")
    return CandidateConfig(
        name=name,
        seed=seed,
        guidance_scale=guidance_scale,
        shift=shift,
        num_inference_steps=num_inference_steps,
    )


def load_candidate_plan(
    path: str | Path,
    defaults: CandidateConfig,
    max_candidates: int = 32,
) -> list[CandidateConfig]:
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw_candidates = payload.get("candidates") if isinstance(payload, dict) else payload
    if not isinstance(raw_candidates, list) or not raw_candidates:
        raise ValueError(f"Candidate plan must contain a non-empty candidates list: {path}")
    if len(raw_candidates) > max_candidates:
        raise ValueError(f"Candidate plan has {len(raw_candidates)} entries; maximum is {max_candidates}")
    candidates = []
    for index, raw in enumerate(raw_candidates):
        if not isinstance(raw, dict):
            raise ValueError(f"Candidate {index} must be an object")
        candidates.append(_candidate_from_mapping(raw, defaults))
    names = [candidate.name for candidate in candidates]
    if len(names) != len(set(names)):
        raise ValueError(f"Candidate names must be unique: {names}")
    return candidates


def write_candidate_config(path: Path, candidate: CandidateConfig) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(candidate), indent=2) + "\n", encoding="utf-8")


def _open_capture(path: Path) -> cv2.VideoCapture:
    if not path.is_file() or path.stat().st_size <= 0:
        raise FileNotFoundError(f"Missing or empty video: {path}")
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    return capture


def _analysis_gray(frame: np.ndarray, target_width: int) -> np.ndarray:
    height, width = frame.shape[:2]
    if width > target_width:
        target_height = max(1, int(round(height * target_width / width)))
        frame = cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def _edge_alignment(generated_gray: np.ndarray, condition_frame: np.ndarray) -> float | None:
    condition_gray = _analysis_gray(condition_frame, generated_gray.shape[1])
    if condition_gray.shape != generated_gray.shape:
        condition_gray = cv2.resize(
            condition_gray,
            (generated_gray.shape[1], generated_gray.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
    generated_edges = cv2.Canny(generated_gray, 60, 140)
    condition_edges = cv2.Canny(condition_gray, 30, 90)
    condition_mask = condition_edges > 0
    if int(condition_mask.sum()) < 16 or int((generated_edges > 0).sum()) < 16:
        return None
    distances = cv2.distanceTransform(255 - generated_edges, cv2.DIST_L2, 3)
    return float(np.exp(-distances[condition_mask] / 4.0).mean())


def _flow_residual(previous: np.ndarray, current: np.ndarray) -> tuple[float, float, float]:
    backward_flow = cv2.calcOpticalFlowFarneback(
        current,
        previous,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0,
    )
    grid_x, grid_y = np.meshgrid(
        np.arange(current.shape[1], dtype=np.float32),
        np.arange(current.shape[0], dtype=np.float32),
    )
    warped_previous = cv2.remap(
        previous,
        grid_x + backward_flow[..., 0],
        grid_y + backward_flow[..., 1],
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT101,
    )
    residual = float(np.mean(cv2.absdiff(current, warped_previous)) / 255.0)
    current_edges = cv2.Canny(current, 60, 140)
    previous_edges = cv2.Canny(warped_previous, 60, 140)
    edge_residual = float(np.mean(cv2.absdiff(current_edges, previous_edges)) / 255.0)
    motion = float(np.linalg.norm(backward_flow, axis=2).mean())
    return residual, edge_residual, motion


def _reference_similarity(generated_gray: np.ndarray, reference_frame: np.ndarray) -> float:
    reference_gray = _analysis_gray(reference_frame, generated_gray.shape[1])
    if reference_gray.shape != generated_gray.shape:
        reference_gray = cv2.resize(
            reference_gray,
            (generated_gray.shape[1], generated_gray.shape[0]),
            interpolation=cv2.INTER_AREA,
        )
    generated = generated_gray.astype(np.float32)
    reference = reference_gray.astype(np.float32)
    generated -= generated.mean()
    reference -= reference.mean()
    denominator = float(np.linalg.norm(generated) * np.linalg.norm(reference))
    if denominator <= 1e-6:
        return 0.0
    return float(np.clip(np.sum(generated * reference) / denominator, -1.0, 1.0) * 0.5 + 0.5)


def score_camera_video(
    video_path: Path,
    config: QualityConfig,
    condition_path: Path | None = None,
    box_path: Path | None = None,
    reference_path: Path | None = None,
) -> dict[str, Any]:
    captures: dict[str, cv2.VideoCapture] = {"generated": _open_capture(video_path)}
    for name, path in (("condition", condition_path), ("box", box_path), ("reference", reference_path)):
        if path is not None:
            captures[name] = _open_capture(path)

    fps = float(captures["generated"].get(cv2.CAP_PROP_FPS))
    frame_count = 0
    blank_frames = 0
    sharpness: list[float] = []
    clipped: list[float] = []
    luma_mean: list[float] = []
    luma_std: list[float] = []
    temporal_residuals: list[float] = []
    edge_residuals: list[float] = []
    motions: list[float] = []
    condition_alignments: list[float] = []
    box_alignments: list[float] = []
    reference_similarities: list[float] = []
    previous_gray: np.ndarray | None = None
    try:
        while True:
            ok, frame = captures["generated"].read()
            if not ok:
                break
            companions: dict[str, np.ndarray] = {}
            for name, capture in captures.items():
                if name == "generated":
                    continue
                companion_ok, companion = capture.read()
                if not companion_ok:
                    raise ValueError(f"{name} video ended before generated video at frame {frame_count}: {video_path}")
                companions[name] = companion

            gray = _analysis_gray(frame, config.analysis_width)
            mean = float(gray.mean() / 255.0)
            std = float(gray.std() / 255.0)
            luma_mean.append(mean)
            luma_std.append(std)
            if std < 0.01 or mean < 0.005 or mean > 0.995:
                blank_frames += 1
            sharpness.append(float(cv2.Laplacian(gray, cv2.CV_32F).var()))
            clipped.append(float(np.mean((gray <= 3) | (gray >= 252))))

            if "condition" in companions:
                value = _edge_alignment(gray, companions["condition"])
                if value is not None:
                    condition_alignments.append(value)
            if "box" in companions:
                value = _edge_alignment(gray, companions["box"])
                if value is not None:
                    box_alignments.append(value)
            if "reference" in companions:
                reference_similarities.append(_reference_similarity(gray, companions["reference"]))

            if previous_gray is not None and frame_count % config.temporal_stride == 0:
                residual, edge_residual, motion = _flow_residual(previous_gray, gray)
                temporal_residuals.append(residual)
                edge_residuals.append(edge_residual)
                motions.append(motion)
            previous_gray = gray
            frame_count += 1

        for name, capture in captures.items():
            if name == "generated":
                continue
            extra_ok, _ = capture.read()
            if extra_ok:
                raise ValueError(f"{name} video has more frames than generated video: {video_path}")
    finally:
        for capture in captures.values():
            capture.release()

    if frame_count == 0:
        raise ValueError(f"Decoded zero frames: {video_path}")
    if frame_count != config.expected_frames:
        raise ValueError(f"Decoded {frame_count} frames from {video_path}, expected {config.expected_frames}")
    if not math.isfinite(fps) or abs(fps - config.expected_fps) > config.fps_tolerance:
        raise ValueError(
            f"Video fps={fps:g} for {video_path}, expected {config.expected_fps:g} "
            f"within {config.fps_tolerance:g}"
        )

    def average(values: Sequence[float]) -> float | None:
        return float(np.mean(values)) if values else None

    return {
        "path": str(video_path),
        "frames": frame_count,
        "fps": fps,
        "blank_fraction": blank_frames / frame_count,
        "clipped_fraction": average(clipped),
        "luma_mean": average(luma_mean),
        "luma_std": average(luma_std),
        "sharpness": average(sharpness),
        "temporal_residual": average(temporal_residuals),
        "edge_temporal_residual": average(edge_residuals),
        "mean_flow_pixels": average(motions),
        "condition_edge_alignment": average(condition_alignments),
        "box_edge_alignment": average(box_alignments),
        "reference_similarity": average(reference_similarities),
    }


def _aggregate_camera_metrics(camera_reports: Mapping[str, Mapping[str, Any]]) -> dict[str, float | None]:
    metric_names = (
        "blank_fraction",
        "clipped_fraction",
        "luma_mean",
        "luma_std",
        "sharpness",
        "temporal_residual",
        "edge_temporal_residual",
        "mean_flow_pixels",
        "condition_edge_alignment",
        "box_edge_alignment",
        "reference_similarity",
    )
    aggregated: dict[str, float | None] = {}
    for name in metric_names:
        values = [float(report[name]) for report in camera_reports.values() if report.get(name) is not None]
        aggregated[name] = float(np.mean(values)) if values else None
    return aggregated


def _quality_score(metrics: Mapping[str, float | None], use_reference: bool) -> tuple[float, dict[str, float]]:
    def metric(name: str, default: float) -> float:
        value = metrics.get(name)
        return default if value is None else float(value)

    temporal_residual = metric("temporal_residual", 1.0)
    edge_residual = metric("edge_temporal_residual", 1.0)
    sharpness = metric("sharpness", 0.0)
    clipped = metric("clipped_fraction", 0.0)
    luma_mean = metric("luma_mean", 0.5)
    component_scores: dict[str, float] = {
        "temporal_consistency": math.exp(-8.0 * temporal_residual),
        "edge_temporal_consistency": math.exp(-4.0 * edge_residual),
        "detail": 1.0 - math.exp(-sharpness / 180.0),
        "exposure": max(0.0, 1.0 - min(1.0, clipped * 3.0 + abs(luma_mean - 0.5) * 0.6)),
    }
    weights = {
        "temporal_consistency": 0.30,
        "edge_temporal_consistency": 0.15,
        "detail": 0.10,
        "exposure": 0.10,
    }
    if metrics.get("condition_edge_alignment") is not None:
        component_scores["condition_alignment"] = float(metrics["condition_edge_alignment"])
        weights["condition_alignment"] = 0.25
    if metrics.get("box_edge_alignment") is not None:
        component_scores["box_alignment"] = float(metrics["box_edge_alignment"])
        weights["box_alignment"] = 0.10
    if use_reference and metrics.get("reference_similarity") is not None:
        component_scores["reference_similarity"] = float(metrics["reference_similarity"])
        weights["reference_similarity"] = 0.30
    active_weight = sum(weights[name] for name in component_scores)
    score = sum(weights[name] * value for name, value in component_scores.items()) / active_weight
    return float(score), component_scores


def evaluate_candidates(
    candidates: Mapping[str, Mapping[str, Path]],
    camera_names: Sequence[str],
    config: QualityConfig,
    condition_videos: Mapping[str, Path] | None = None,
    box_videos: Mapping[str, Path] | None = None,
    reference_videos: Mapping[str, Path] | None = None,
    candidate_configs: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    if not candidates:
        raise ValueError("No inference candidates were provided")
    candidate_reports = []
    for candidate_name, videos in candidates.items():
        missing = [camera for camera in camera_names if camera not in videos]
        if missing:
            raise ValueError(f"Candidate {candidate_name!r} is missing cameras: {missing}")
        camera_reports: dict[str, dict[str, Any]] = {}
        errors: list[str] = []
        for camera in camera_names:
            try:
                camera_reports[camera] = score_camera_video(
                    videos[camera],
                    config,
                    condition_path=(condition_videos or {}).get(camera),
                    box_path=(box_videos or {}).get(camera),
                    reference_path=(reference_videos or {}).get(camera),
                )
            except (FileNotFoundError, ValueError) as exc:
                errors.append(f"{camera}: {exc}")
        metrics = _aggregate_camera_metrics(camera_reports)
        valid = not errors
        gate_failures = []
        if valid and float(metrics.get("blank_fraction") or 0.0) > config.max_blank_fraction:
            gate_failures.append("blank_fraction")
        if valid and float(metrics.get("clipped_fraction") or 0.0) > config.max_clipped_fraction:
            gate_failures.append("clipped_fraction")
        valid = valid and not gate_failures
        score, component_scores = _quality_score(metrics, use_reference=reference_videos is not None)
        candidate_reports.append(
            {
                "name": candidate_name,
                "valid": valid,
                "score": score if valid else None,
                "gate_failures": gate_failures,
                "errors": errors,
                "config": dict((candidate_configs or {}).get(candidate_name, {})),
                "metrics": metrics,
                "component_scores": component_scores,
                "cameras": camera_reports,
            }
        )
    valid_reports = [report for report in candidate_reports if report["valid"]]
    if not valid_reports:
        raise ValueError("All inference candidates failed quality validation")
    valid_reports.sort(key=lambda report: (-float(report["score"]), str(report["name"])))
    rank_by_name = {str(report["name"]): rank for rank, report in enumerate(valid_reports, start=1)}
    for report in candidate_reports:
        report["rank"] = rank_by_name.get(str(report["name"]))
    selected = str(valid_reports[0]["name"])
    return {
        "format": "exo2world-inference-quality-v1",
        "selected_candidate": selected,
        "camera_names": list(camera_names),
        "quality_config": asdict(config),
        "reference_assisted_selection": reference_videos is not None,
        "candidates": candidate_reports,
    }


def write_quality_report(path: Path, report: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def promote_selected_videos(
    selected_videos: Mapping[str, Path],
    output_dir: Path,
    camera_names: Sequence[str],
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    promoted: dict[str, Path] = {}
    for camera in camera_names:
        source = selected_videos[camera]
        destination = output_dir / f"{camera}.mp4"
        if source.resolve() != destination.resolve():
            shutil.copy2(source, destination)
        promoted[camera] = destination
    return promoted


def _smooth_series(values: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0 or len(values) <= 1:
        return values.copy()
    radius = min(radius, len(values) - 1)
    padded = np.pad(values, ((radius, radius), (0, 0)), mode="reflect")
    kernel = np.full(2 * radius + 1, 1.0 / (2 * radius + 1), dtype=np.float32)
    return np.stack(
        [np.convolve(padded[:, channel], kernel, mode="valid") for channel in range(values.shape[1])],
        axis=1,
    )


def stabilize_video(
    source: Path,
    destination: Path,
    strength: float = 0.65,
    smoothing_radius: int = 3,
    sharpen: float = 0.08,
) -> dict[str, Any]:
    """Apply conservative global color deflicker and mild unsharp masking."""

    if not 0.0 <= strength <= 1.0:
        raise ValueError(f"strength must be in [0, 1], got {strength}")
    if smoothing_radius < 0:
        raise ValueError(f"smoothing_radius must be non-negative, got {smoothing_radius}")
    if not 0.0 <= sharpen <= 0.5:
        raise ValueError(f"sharpen must be in [0, 0.5], got {sharpen}")

    capture = _open_capture(source)
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    means: list[np.ndarray] = []
    standard_deviations: list[np.ndarray] = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            pixels = frame.reshape(-1, 3).astype(np.float32)
            means.append(pixels.mean(axis=0))
            standard_deviations.append(pixels.std(axis=0))
    finally:
        capture.release()
    if not means:
        raise ValueError(f"Decoded zero frames: {source}")

    frame_means = np.stack(means)
    frame_stds = np.stack(standard_deviations)
    target_means = _smooth_series(frame_means, smoothing_radius)
    target_stds = _smooth_series(frame_stds, smoothing_radius)
    destination.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(destination),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Cannot create postprocessed video: {destination}")

    capture = _open_capture(source)
    written = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            source_mean = frame_means[written]
            source_std = np.maximum(frame_stds[written], 1.0)
            gain = np.clip(target_stds[written] / source_std, 0.90, 1.10)
            applied_gain = 1.0 + strength * (gain - 1.0)
            applied_bias = strength * (target_means[written] - gain * source_mean)
            corrected = frame.astype(np.float32) * applied_gain + applied_bias
            corrected = np.clip(corrected, 0, 255).astype(np.uint8)
            if sharpen > 0.0:
                blurred = cv2.GaussianBlur(corrected, (0, 0), 1.0)
                corrected = cv2.addWeighted(corrected, 1.0 + sharpen, blurred, -sharpen, 0)
            writer.write(corrected)
            written += 1
    finally:
        capture.release()
        writer.release()
    if written != len(means):
        raise ValueError(f"Postprocessing wrote {written} frames, expected {len(means)}: {source}")
    return {
        "source": str(source),
        "destination": str(destination),
        "frames": written,
        "fps": fps,
        "width": width,
        "height": height,
        "strength": strength,
        "smoothing_radius": smoothing_radius,
        "sharpen": sharpen,
    }


def postprocess_selected_videos(
    selected_videos: Mapping[str, Path],
    output_dir: Path,
    camera_names: Sequence[str],
) -> tuple[dict[str, Path], dict[str, Any]]:
    outputs: dict[str, Path] = {}
    receipts: dict[str, Any] = {}
    for camera in camera_names:
        destination = output_dir / f"{camera}.mp4"
        receipts[camera] = stabilize_video(selected_videos[camera], destination)
        outputs[camera] = destination
    return outputs, receipts


def write_surround_video(
    camera_videos: Mapping[str, Path],
    camera_names: Sequence[str],
    destination: Path,
    columns: int = 4,
) -> dict[str, Any]:
    if columns <= 0:
        raise ValueError(f"columns must be positive, got {columns}")
    if not camera_names:
        raise ValueError("camera_names must not be empty")
    captures = {camera: _open_capture(camera_videos[camera]) for camera in camera_names}
    first = captures[camera_names[0]]
    fps = float(first.get(cv2.CAP_PROP_FPS))
    width = int(first.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(first.get(cv2.CAP_PROP_FRAME_HEIGHT))
    rows = math.ceil(len(camera_names) / columns)
    destination.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(destination),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width * columns, height * rows),
    )
    if not writer.isOpened():
        for capture in captures.values():
            capture.release()
        raise RuntimeError(f"Cannot create surround video: {destination}")
    frame_count = 0
    try:
        while True:
            frames: list[np.ndarray] = []
            ended = 0
            for camera in camera_names:
                ok, frame = captures[camera].read()
                if not ok:
                    ended += 1
                    continue
                if frame.shape[:2] != (height, width):
                    raise ValueError(f"Camera videos have mismatched dimensions: {camera_videos[camera]}")
                frames.append(frame)
            if ended == len(camera_names):
                break
            if ended:
                raise ValueError("Camera videos have mismatched frame counts")
            while len(frames) < rows * columns:
                frames.append(np.zeros_like(frames[0]))
            grid_rows = [
                np.concatenate(frames[index : index + columns], axis=1)
                for index in range(0, len(frames), columns)
            ]
            writer.write(np.concatenate(grid_rows, axis=0))
            frame_count += 1
    finally:
        writer.release()
        for capture in captures.values():
            capture.release()
    return {
        "destination": str(destination),
        "frames": frame_count,
        "fps": fps,
        "columns": columns,
        "rows": rows,
    }
