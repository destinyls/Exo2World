#!/usr/bin/env python3
"""Measure the reconstruction ceiling of the Wan2.2 video VAE."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import subprocess
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from decord import VideoReader, cpu
from omegaconf import OmegaConf
from skimage.metrics import structural_similarity

from videox_fun.models import AutoencoderKLWan3_8

LOGGER = logging.getLogger("wan22_vae_audit")


@dataclass(frozen=True)
class AuditConfig:
    base_model_path: Path
    config_path: Path
    data_root: Path
    meta_path: Path
    output_dir: Path
    sample_indices: tuple[int, ...]
    video_length: int
    video_stride: int
    height: int
    width: int
    fps: int
    dtype: str
    modes: tuple[str, ...]
    seed: int
    save_visuals: bool


def parse_args() -> AuditConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base_model_path", type=Path, required=True)
    parser.add_argument("--config_path", type=Path, required=True)
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--meta_path", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--sample_indices", type=int, nargs="+", required=True)
    parser.add_argument("--video_length", type=int, default=37)
    parser.add_argument("--video_stride", type=int, default=2)
    parser.add_argument("--height", type=int, default=704)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--modes", nargs="+", choices=("mode", "sample"), default=("mode", "sample"))
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--skip_visuals", action="store_true")
    args = parser.parse_args()
    return AuditConfig(
        base_model_path=args.base_model_path,
        config_path=args.config_path,
        data_root=args.data_root,
        meta_path=args.meta_path,
        output_dir=args.output_dir,
        sample_indices=tuple(args.sample_indices),
        video_length=args.video_length,
        video_stride=args.video_stride,
        height=args.height,
        width=args.width,
        fps=args.fps,
        dtype=args.dtype,
        modes=tuple(args.modes),
        seed=args.seed,
        save_visuals=not args.skip_visuals,
    )


def load_metadata(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    if not isinstance(metadata, list):
        raise ValueError(f"Expected metadata list, got {type(metadata).__name__}: {path}")
    return metadata


def frame_indices(total_frames: int, length: int, stride: int) -> np.ndarray:
    available = min(length, total_frames // stride)
    if available < 1:
        raise ValueError(f"Video has too few frames: total={total_frames}, stride={stride}")
    clip_length = min(total_frames, (available - 1) * stride + 1)
    return np.linspace(0, clip_length - 1, available, dtype=np.int64)


def read_training_clip(path: Path, config: AuditConfig) -> tuple[torch.Tensor, np.ndarray]:
    reader = VideoReader(str(path), ctx=cpu(0), num_threads=2)
    indices = frame_indices(len(reader), config.video_length, config.video_stride)
    frames = reader.get_batch(indices).asnumpy()
    tensor = torch.from_numpy(frames).permute(0, 3, 1, 2).float().div_(255.0)
    if tuple(tensor.shape[-2:]) != (config.height, config.width):
        tensor = F.interpolate(
            tensor,
            size=(config.height, config.width),
            mode="bilinear",
            align_corners=False,
        )
    tensor = tensor.mul_(2.0).sub_(1.0)
    return tensor, indices


def tensor_to_rgb8(tensor: torch.Tensor) -> np.ndarray:
    frames = tensor.detach().float().cpu().clamp(-1.0, 1.0)
    frames = frames.add(1.0).mul(127.5).round().byte()
    return frames.permute(0, 2, 3, 1).contiguous().numpy()


def reconstruct(
    vae: AutoencoderKLWan3_8,
    clip: torch.Tensor,
    mode: str,
    device: torch.device,
    dtype: torch.dtype,
    seed: int,
) -> torch.Tensor:
    video = clip.permute(1, 0, 2, 3).unsqueeze(0).to(device=device, dtype=dtype)
    with torch.inference_mode():
        posterior = vae.encode(video).latent_dist
        if mode == "mode":
            latents = posterior.mode()
        else:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            latents = posterior.sample()
        decoded = vae.decode(latents).sample
    return decoded[0].permute(1, 0, 2, 3).cpu()


def gradient_magnitude(gray: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy)


def safe_correlation(left: np.ndarray, right: np.ndarray) -> float:
    left_flat = left.reshape(-1).astype(np.float64)
    right_flat = right.reshape(-1).astype(np.float64)
    if left_flat.std() < 1e-8 or right_flat.std() < 1e-8:
        return float("nan")
    return float(np.corrcoef(left_flat, right_flat)[0, 1])


def edge_f1(reference: np.ndarray, reconstruction: np.ndarray) -> float:
    ref_edges = cv2.Canny(reference, 100, 200) > 0
    rec_edges = cv2.Canny(reconstruction, 100, 200) > 0
    tolerance = np.ones((3, 3), dtype=np.uint8)
    ref_dilated = cv2.dilate(ref_edges.astype(np.uint8), tolerance) > 0
    rec_dilated = cv2.dilate(rec_edges.astype(np.uint8), tolerance) > 0
    precision = float((rec_edges & ref_dilated).sum()) / max(float(rec_edges.sum()), 1.0)
    recall = float((ref_edges & rec_dilated).sum()) / max(float(ref_edges.sum()), 1.0)
    return 2.0 * precision * recall / max(precision + recall, 1e-8)


def frame_metrics(reference: np.ndarray, reconstruction: np.ndarray) -> dict[str, float]:
    ref = reference.astype(np.float32) / 255.0
    rec = reconstruction.astype(np.float32) / 255.0
    error = ref - rec
    mse = float(np.mean(error * error))
    ref_gray = cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY)
    rec_gray = cv2.cvtColor(reconstruction, cv2.COLOR_RGB2GRAY)
    ref_grad = gradient_magnitude(ref_gray)
    rec_grad = gradient_magnitude(rec_gray)
    ref_lap = cv2.Laplacian(ref_gray, cv2.CV_32F)
    rec_lap = cv2.Laplacian(rec_gray, cv2.CV_32F)
    return {
        "mae": float(np.mean(np.abs(error))),
        "mse": mse,
        "psnr": float(-10.0 * math.log10(max(mse, 1e-12))),
        "ssim": float(structural_similarity(reference, reconstruction, channel_axis=2, data_range=255)),
        "gradient_energy_ratio": float(np.mean(rec_grad) / max(float(np.mean(ref_grad)), 1e-8)),
        "gradient_correlation": safe_correlation(ref_grad, rec_grad),
        "laplacian_energy_ratio": float(np.mean(np.abs(rec_lap)) / max(float(np.mean(np.abs(ref_lap))), 1e-8)),
        "laplacian_correlation": safe_correlation(ref_lap, rec_lap),
        "edge_f1": edge_f1(ref_gray, rec_gray),
    }


def temporal_delta_mae(reference: np.ndarray, reconstruction: np.ndarray) -> np.ndarray:
    values = np.full(len(reference), np.nan, dtype=np.float64)
    if len(reference) < 2:
        return values
    ref_delta = np.diff(reference.astype(np.float32) / 255.0, axis=0)
    rec_delta = np.diff(reconstruction.astype(np.float32) / 255.0, axis=0)
    values[1:] = np.mean(np.abs(ref_delta - rec_delta), axis=(1, 2, 3))
    return values


def add_label(frame: np.ndarray, text: str) -> np.ndarray:
    output = frame.copy()
    cv2.rectangle(output, (0, 0), (min(output.shape[1], 520), 42), (0, 0, 0), -1)
    cv2.putText(output, text, (12, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2)
    return output


def error_heatmap(reference: np.ndarray, reconstruction: np.ndarray) -> np.ndarray:
    error = np.mean(np.abs(reference.astype(np.float32) - reconstruction.astype(np.float32)), axis=2)
    error = np.clip(error * 4.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.applyColorMap(error, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)


def write_mp4(path: Path, frames: Iterable[np.ndarray], fps: int, width: int, height: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
        "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264", "-preset", "medium",
        "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert process.stdin is not None
    for frame in frames:
        process.stdin.write(np.ascontiguousarray(frame).tobytes())
    process.stdin.close()
    stderr = process.stderr.read().decode("utf-8", errors="replace") if process.stderr else ""
    return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(f"ffmpeg failed for {path}: {stderr}")


def compose_surround(output_dir: Path, cameras: tuple[str, ...], mode: str, fps: int) -> None:
    original_paths = [output_dir / f"original_{camera}.mp4" for camera in cameras]
    reconstruction_paths = [output_dir / f"reconstruction_{mode}_{camera}.mp4" for camera in cameras]
    inputs = [argument for path in original_paths + reconstruction_paths for argument in ("-i", str(path))]
    view_width, view_height = 480, 264
    filters = []
    for index in range(len(cameras)):
        filters.append(f"[{index}:v]scale={view_width}:{view_height}[gt{index}]")
        filters.append(f"[{index + len(cameras)}:v]scale={view_width}:{view_height}[rec{index}]")
    gt_inputs = "".join(f"[gt{index}]" for index in range(len(cameras)))
    rec_inputs = "".join(f"[rec{index}]" for index in range(len(cameras)))
    filters.extend(
        [
            f"{gt_inputs}hstack=inputs={len(cameras)}[gt]",
            f"{rec_inputs}hstack=inputs={len(cameras)}[rec]",
            "[gt][rec]vstack=inputs=2[out]",
        ]
    )
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *inputs,
        "-filter_complex", ";".join(filters), "-map", "[out]", "-r", str(fps),
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(output_dir / f"surround_gt_vs_vae_{mode}.mp4"),
    ]
    subprocess.run(command, check=True)


def save_view_outputs(
    output_dir: Path,
    camera: str,
    mode: str,
    reference: np.ndarray,
    reconstruction: np.ndarray,
    fps: int,
) -> None:
    height, width = reference.shape[1:3]
    original_path = output_dir / f"original_{camera}.mp4"
    if not original_path.exists():
        write_mp4(original_path, (add_label(frame, f"GT RGB | {camera}") for frame in reference), fps, width, height)
    write_mp4(
        output_dir / f"reconstruction_{mode}_{camera}.mp4",
        (add_label(frame, f"VAE {mode} | {camera}") for frame in reconstruction),
        fps,
        width,
        height,
    )
    comparisons = (
        np.concatenate(
            [
                add_label(ref, f"GT RGB | {camera}"),
                add_label(rec, f"VAE {mode} | {camera}"),
                add_label(error_heatmap(ref, rec), "ABS ERROR x4"),
            ],
            axis=1,
        )
        for ref, rec in zip(reference, reconstruction)
    )
    write_mp4(output_dir / f"comparison_{mode}_{camera}.mp4", comparisons, fps, width * 3, height)
    middle = len(reference) // 2
    preview = np.concatenate(
        [
            add_label(reference[middle], f"GT RGB | {camera}"),
            add_label(reconstruction[middle], f"VAE {mode} | {camera}"),
            add_label(error_heatmap(reference[middle], reconstruction[middle]), "ABS ERROR x4"),
        ],
        axis=1,
    )
    cv2.imwrite(str(output_dir / f"preview_{mode}_{camera}.png"), cv2.cvtColor(preview, cv2.COLOR_RGB2BGR))
    crop_h, crop_w = height // 2, width // 2
    top, left = (height - crop_h) // 2, (width - crop_w) // 2
    detail = np.concatenate(
        [reference[middle, top : top + crop_h, left : left + crop_w],
         reconstruction[middle, top : top + crop_h, left : left + crop_w]],
        axis=1,
    )
    cv2.imwrite(str(output_dir / f"detail_1to1_{mode}_{camera}.png"), cv2.cvtColor(detail, cv2.COLOR_RGB2BGR))


def summarize(rows: list[dict[str, Any]], config: AuditConfig) -> dict[str, Any]:
    metric_names = [
        "mae", "mse", "psnr", "ssim", "gradient_energy_ratio", "gradient_correlation",
        "laplacian_energy_ratio", "laplacian_correlation", "edge_f1", "temporal_delta_mae",
    ]
    summary: dict[str, Any] = {"config": {**asdict(config), "base_model_path": str(config.base_model_path),
                                           "config_path": str(config.config_path), "data_root": str(config.data_root),
                                           "meta_path": str(config.meta_path), "output_dir": str(config.output_dir)}}
    summary["metrics"] = {}
    for mode in config.modes:
        selected = [row for row in rows if row["mode"] == mode]
        summary["metrics"][mode] = {
            name: float(np.nanmean([float(row[name]) for row in selected])) for name in metric_names
        }
        summary["metrics"][mode]["frame_count"] = len(selected)
    summary["notes"] = [
        "mode is the deterministic posterior-mean reconstruction ceiling.",
        "sample mirrors the stochastic posterior sampling used by the training latent path.",
        "LPIPS and DISTS are unavailable in the current geniedrive environment.",
    ]
    return summary


def run(config: AuditConfig) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    config.output_dir.mkdir(parents=True, exist_ok=True)
    metadata = load_metadata(config.meta_path)
    model_config = OmegaConf.load(config.config_path)
    vae_path = config.base_model_path / model_config["vae_kwargs"].get("vae_subpath", "vae")
    dtype = torch.bfloat16 if config.dtype == "bf16" else torch.float32
    device = torch.device("cuda")
    LOGGER.info("Loading VAE from %s with dtype=%s", vae_path, config.dtype)
    vae = AutoencoderKLWan3_8.from_pretrained(
        str(vae_path), additional_kwargs=OmegaConf.to_container(model_config["vae_kwargs"])
    ).eval().requires_grad_(False).to(device=device, dtype=dtype)
    rows: list[dict[str, Any]] = []
    for sample_idx in config.sample_indices:
        if sample_idx >= len(metadata):
            raise IndexError(f"sample_idx={sample_idx} outside metadata length={len(metadata)}")
        item = metadata[sample_idx]
        cameras = tuple(item.get("camera_names", ("CAM_FRONT", "CAM_RIGHT", "CAM_BACK", "CAM_LEFT")))
        sample_dir = config.output_dir / f"sample_{sample_idx:06d}"
        sample_dir.mkdir(parents=True, exist_ok=True)
        for camera_idx, camera in enumerate(cameras):
            video_path = config.data_root / item[f"file_path_{camera}"]
            LOGGER.info("Auditing sample=%06d camera=%s source=%s", sample_idx, camera, video_path)
            clip, indices = read_training_clip(video_path, config)
            reference = tensor_to_rgb8(clip)
            for mode_idx, mode in enumerate(config.modes):
                sample_seed = config.seed + sample_idx * 100 + camera_idx * 10 + mode_idx
                reconstruction = tensor_to_rgb8(
                    reconstruct(vae, clip, mode, device, dtype, sample_seed)
                )
                if len(reconstruction) != len(reference):
                    raise RuntimeError(
                        "Temporal mismatch: "
                        f"reference={len(reference)}, reconstruction={len(reconstruction)}"
                    )
                temporal_errors = temporal_delta_mae(reference, reconstruction)
                for frame_idx, (ref_frame, rec_frame) in enumerate(zip(reference, reconstruction)):
                    rows.append({
                        "sample_idx": sample_idx, "camera": camera, "mode": mode, "frame_idx": frame_idx,
                        "source_frame_idx": int(indices[frame_idx]),
                        **frame_metrics(ref_frame, rec_frame),
                        "temporal_delta_mae": float(temporal_errors[frame_idx]),
                    })
                if config.save_visuals:
                    save_view_outputs(sample_dir, camera, mode, reference, reconstruction, config.fps)
                del reconstruction
                torch.cuda.empty_cache()
            del clip, reference
            torch.cuda.empty_cache()
        if config.save_visuals:
            for mode in config.modes:
                compose_surround(sample_dir, cameras, mode, config.fps)
    metrics_path = config.output_dir / "frame_metrics.csv"
    with metrics_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with (config.output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summarize(rows, config), handle, indent=2, ensure_ascii=False)
    LOGGER.info("Audit complete: %s", config.output_dir)


if __name__ == "__main__":
    run(parse_args())
