#!/usr/bin/env python3
import hashlib
import json
import logging
import zipfile
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

try:
    from occ005_constants import SURROUND_CAMERA_ORDER
except ImportError:
    from .occ005_constants import SURROUND_CAMERA_ORDER


CAM_NAMES = SURROUND_CAMERA_ORDER

LOGGER = logging.getLogger(__name__)


def stable_json(payload: Dict) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def config_hash(payload: Dict) -> str:
    return hashlib.sha256(stable_json(payload).encode("utf-8")).hexdigest()


def output_config_path(output_dir: Path, scene_index: int) -> Path:
    return output_dir / f"OCC005_CONFIG_{scene_index:06d}.json"


def output_config_matches(output_dir: Path, scene_index: int, expected_config: Optional[Dict]) -> bool:
    if expected_config is None:
        return True
    path = output_config_path(output_dir, scene_index)
    if not path.exists():
        return False
    try:
        with path.open("r", encoding="utf-8") as handle:
            record = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return False
    return record.get("config_hash") == config_hash(expected_config)


def video_ready(path: Path) -> bool:
    if not path.exists() or path.stat().st_size <= 0:
        return False
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return False
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        ok, frame = cap.read()
        return bool(ok and frame is not None and frame_count > 0 and width > 0 and height > 0)
    finally:
        cap.release()


def read_npy_header(npz_file: zipfile.ZipFile, key: str) -> Optional[Tuple[Tuple[int, ...], str]]:
    name = f"{key}.npy"
    if name not in npz_file.namelist():
        return None
    try:
        with npz_file.open(name, "r") as handle:
            version = np.lib.format.read_magic(handle)
            if version == (1, 0):
                shape, _fortran_order, dtype = np.lib.format.read_array_header_1_0(handle)
            elif version == (2, 0):
                shape, _fortran_order, dtype = np.lib.format.read_array_header_2_0(handle)
            else:
                return None
    except (OSError, ValueError, zipfile.BadZipFile):
        return None
    return tuple(int(value) for value in shape), str(dtype)


def depth_npz_ready(path: Path) -> bool:
    if not path.exists() or path.stat().st_size <= 0:
        return False
    try:
        with zipfile.ZipFile(path, "r") as npz_file:
            depth_header = read_npy_header(npz_file, "depth")
            valid_header = read_npy_header(npz_file, "valid_mask")
        if depth_header is None or valid_header is None:
            return False
        depth_shape, _depth_dtype = depth_header
        valid_shape, _valid_dtype = valid_header
        return bool(len(depth_shape) == 3 and depth_shape[0] > 0 and valid_shape == depth_shape)
    except (OSError, ValueError, zipfile.BadZipFile):
        return False


def expected_box_gaussian(expected_config: Optional[Dict]) -> bool:
    return bool(expected_config and expected_config.get("render_box_gaussian", False))


def expected_box_gaussian_prefix(expected_config: Optional[Dict]) -> str:
    if expected_config is None:
        return "BOX_GAUSSIAN_OCC005"
    return str(expected_config.get("training_box_gaussian_prefix", "BOX_GAUSSIAN_OCC005"))


def expected_depth_raw(expected_config: Optional[Dict]) -> bool:
    if expected_config is None:
        return True
    return bool(expected_config.get("export_depth_raw", True))


def scene_condition_ready(output_dir: Path, scene_index: int, expected_config: Optional[Dict] = None) -> bool:
    if not output_config_matches(output_dir, scene_index, expected_config):
        return False
    require_depth_raw = expected_depth_raw(expected_config)
    require_box_gaussian = expected_box_gaussian(expected_config)
    box_gaussian_prefix = expected_box_gaussian_prefix(expected_config)
    for cam_name in CAM_NAMES:
        semantic = output_dir / f"SEMANTIC_OCC005_{scene_index:06d}_{cam_name}.mp4"
        depth = output_dir / f"DEPTH_RAW_OCC005_{scene_index:06d}_{cam_name}.npz"
        rgb = output_dir / f"RGB_{scene_index:06d}_{cam_name}.mp4"
        if not video_ready(semantic) or not video_ready(rgb):
            return False
        if require_depth_raw and not depth_npz_ready(depth):
            return False
        if require_box_gaussian:
            box_gaussian = output_dir / f"{box_gaussian_prefix}_{scene_index:06d}_{cam_name}.mp4"
            if not video_ready(box_gaussian):
                return False
    return True


def scene_meta_item(scene_index: int, expected_config: Optional[Dict] = None) -> Dict[str, str]:
    item: Dict[str, str] = {"text": "", "type": "video"}
    include_depth_raw = expected_depth_raw(expected_config)
    include_box_gaussian = expected_box_gaussian(expected_config)
    box_gaussian_prefix = expected_box_gaussian_prefix(expected_config)
    for cam_name in CAM_NAMES:
        item[f"file_path_{cam_name}"] = f"RGB_{scene_index:06d}_{cam_name}.mp4"
        item[f"control_file_path_{cam_name}"] = f"SEMANTIC_OCC005_{scene_index:06d}_{cam_name}.mp4"
        if include_depth_raw:
            item[f"depth_raw_file_path_{cam_name}"] = f"DEPTH_RAW_OCC005_{scene_index:06d}_{cam_name}.npz"
        if include_box_gaussian:
            box_filename = f"{box_gaussian_prefix}_{scene_index:06d}_{cam_name}.mp4"
            item[f"box_gaussian_file_path_{cam_name}"] = box_filename
            item[f"box_control_file_path_{cam_name}"] = box_filename
    return item


def write_meta(
    output_dir: Path,
    scene_indices: Sequence[int],
    strict: bool,
    expected_configs: Optional[Mapping[int, Dict]] = None,
) -> None:
    completed = []
    missing = []
    for scene_index in scene_indices:
        expected_config = expected_configs.get(scene_index) if expected_configs is not None else None
        if scene_condition_ready(output_dir, scene_index, expected_config):
            completed.append(scene_meta_item(scene_index, expected_config))
        else:
            missing.append(scene_index)
    if strict and missing:
        raise RuntimeError(f"Cannot write strict meta; missing {len(missing)} scenes, first={missing[:10]}")
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("meta.json", "meta_occ005.json"):
        path = output_dir / name
        with path.open("w", encoding="utf-8") as handle:
            json.dump(completed, handle, indent=2)
        LOGGER.info("Wrote %s with %d scenes; missing=%d", path, len(completed), len(missing))
