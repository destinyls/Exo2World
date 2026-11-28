"""Save model RGB frames before preview compression with explicit token mapping."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

CAMERAS = ("CAM_FRONT", "CAM_RIGHT", "CAM_BACK", "CAM_LEFT")


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def validate_frame_map(mapping: dict) -> None:
    tokens = mapping["sample_tokens"]
    if not tokens or len(tokens) != len(set(tokens)):
        raise ValueError("Frame map requires unique ordered sample tokens")
    if tuple(mapping["camera_names"]) != CAMERAS or set(mapping["sample_data_tokens"]) != set(CAMERAS):
        raise ValueError("Frame map must declare the four cameras in production order")
    all_data = []
    for camera in CAMERAS:
        values = mapping["sample_data_tokens"][camera]
        if len(values) != len(tokens):
            raise ValueError("Camera frame-map length differs from sample chain")
        all_data.extend(values)
    for token in [mapping["scene_token"], *tokens, *all_data]:
        if not isinstance(token, str) or not token or token in (".", "..") or any(c in token for c in "/\\"):
            raise ValueError("Tokens must be safe single path components")
    if len(all_data) != len(set(all_data)):
        raise ValueError("Duplicate camera sample_data token")


def save_camera_frames(root: Path, mapping: dict, camera: str, frames: Iterable[np.ndarray]) -> dict:
    validate_frame_map(mapping)
    if camera not in CAMERAS:
        raise ValueError("Unexpected camera")
    directory = root / camera
    directory.mkdir(parents=True, exist_ok=False)
    paths, hashes = [], []
    tokens = mapping["sample_data_tokens"][camera]
    for index, frame in enumerate(frames):
        if index >= len(tokens):
            raise ValueError("Too many generated frames")
        frame = np.asarray(frame)
        if frame.shape != (mapping["height"], mapping["width"], 3):
            raise ValueError(f"Unexpected RGB frame shape: {frame.shape}")
        if frame.dtype != np.uint8:
            if not np.isfinite(frame).all() or float(frame.min()) < 0 or float(frame.max()) > 1:
                raise ValueError("Model RGB floats must be finite and within [0, 1]")
            frame = (frame * 255).astype(np.uint8)
        path = directory / f"{tokens[index]}.jpg"
        Image.fromarray(frame).save(path, format="JPEG", quality=95, subsampling=0)
        paths.append(str(path.resolve()))
        hashes.append(sha256(path))
    if len(paths) != len(tokens):
        raise ValueError("Too few generated frames")
    record = {"camera": camera, "frames": paths, "frames_sha256": hashes,
              "frame_tokens": mapping["sample_tokens"], "sample_data_tokens": tokens,
              "width": mapping["width"], "height": mapping["height"], "fps": mapping["fps"]}
    write_json(root / "receipts" / f"{camera}.json", record)
    return record


def finish_manifest(root: Path, mapping: dict, frame_map_path: Path) -> dict:
    validate_frame_map(mapping)
    frames, hashes = {}, {}
    for camera in CAMERAS:
        record = json.loads((root / "receipts" / f"{camera}.json").read_text())
        if record["frame_tokens"] != mapping["sample_tokens"] or record["sample_data_tokens"] != mapping["sample_data_tokens"][camera]:
            raise ValueError("Saved RGB receipt disagrees with frame mapping")
        if len(record["frames"]) != len(mapping["sample_tokens"]) or len(record["frames_sha256"]) != len(record["frames"]):
            raise ValueError("Saved RGB receipt has incomplete frame coverage")
        for path, expected in zip(record["frames"], record["frames_sha256"], strict=True):
            if sha256(Path(path)) != expected:
                raise ValueError("Saved RGB checksum mismatch")
        frames[camera], hashes[camera] = record["frames"], record["frames_sha256"]
    result = {"scene_token": mapping["scene_token"], "scene_name": mapping["scene_name"],
              "rgb_storage": "native_frames", "frames": frames, "frames_sha256": hashes,
              "frame_tokens": mapping["sample_tokens"], "sample_data_tokens": mapping["sample_data_tokens"],
              "width": mapping["width"], "height": mapping["height"], "fps": mapping["fps"],
              "jpeg_quality": 95, "jpeg_subsampling": 0, "frame_map_sha256": sha256(frame_map_path)}
    write_json(root / "generation_receipt.json", result)
    return result
