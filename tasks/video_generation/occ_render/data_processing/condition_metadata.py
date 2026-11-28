"""Metadata writer for four-camera conditions with an explicit render profile."""

from __future__ import annotations

import json
from pathlib import Path

from driving_prompt_utils import build_scene_prompt
from nuscenes_api_index import parse_camera_names
from refine_occ005.exo2world_geometry import image_preprocess_metadata


def validate_video_size(path: Path, width: int, height: int) -> None:
    """Reject old-resolution outputs before a skip-existing path reuses them."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        actual = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        if not cap.isOpened() or actual != (width, height):
            raise ValueError(
                f"Existing condition video {path} has size {actual}, expected {(width, height)}. "
                "Use a new output directory or explicitly overwrite it."
            )
    finally:
        cap.release()


def save_meta_json(
    save_folder,
    scene_tokens,
    dataset_path,
    occ_render_folder,
    eval_mode,
    semantic_repeat,
    prompt_mode="semantic",
    prompt_prefix="",
    prompt_suffix="",
    prompt_max_semantic_frames=4,
    prompt_min_class_pixels=200,
    info_by_token=None,
    camera_names=None,
    image_width=None,
    image_height=None,
    condition_profile="native",
):
    """Preserve the model-facing schema without importing legacy processors."""
    meta = []
    selected_cameras = parse_camera_names(camera_names)
    for index, tokens in enumerate(scene_tokens):
        prompt = build_scene_prompt(
            scene_tokens=tokens,
            dataset_path=dataset_path,
            occ_render_folder=occ_render_folder,
            eval_mode=eval_mode,
            prompt_mode=prompt_mode,
            semantic_repeat=semantic_repeat,
            max_semantic_frames=prompt_max_semantic_frames,
            min_class_pixels=prompt_min_class_pixels,
            prompt_prefix=prompt_prefix,
            prompt_suffix=prompt_suffix,
            info_by_token=info_by_token,
        )
        row = {
            "text": prompt,
            "type": "video",
            "camera_names": list(selected_cameras),
            "view_count": len(selected_cameras),
            "split_mode": eval_mode,
            "condition_profile": condition_profile,
            "condition_rendering": "target_intrinsics_direct" if condition_profile == "training_1280" else "native",
            "frame_tokens": list(tokens)[::max(int(semantic_repeat), 1)],
        }
        if condition_profile == "training_1280":
            row["image_preprocess"] = image_preprocess_metadata()
        if info_by_token is not None and tokens:
            first = info_by_token[tokens[0]]
            row["scene_name"] = str(first.get("scene_name", ""))
            row["scene_token"] = str(first.get("scene_token", ""))
        if image_width is not None and image_height is not None:
            row.update(width=int(image_width), height=int(image_height))
        for camera in selected_cameras:
            row[f"file_path_{camera}"] = f"RGB_{index:06d}_{camera}.mp4"
            row[f"control_file_path_{camera}"] = f"SEMANTIC_{index:06d}_{camera}.mp4"
        meta.append(row)

    with (Path(save_folder) / "meta.json").open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
