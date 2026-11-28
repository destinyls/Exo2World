#!/usr/bin/env python3
"""Wrap the verified HCU inference entrypoint without altering model forward."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "occ_render/data_processing"))
from native_rgb_frames import CAMERAS, finish_manifest, save_camera_frames, validate_frame_map  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deployment-entrypoint", type=Path, required=True)
    parser.add_argument("--frame-map", type=Path, required=True)
    parser.add_argument("--frames-output", type=Path, required=True)
    parser.add_argument("--video-output", type=Path, required=True)
    args, inference_args = parser.parse_known_args()
    if inference_args[:1] == ["--"]:
        inference_args = inference_args[1:]
    mapping = json.loads(args.frame_map.read_text())
    validate_frame_map(mapping)
    if args.frames_output.exists():
        raise FileExistsError("Refusing to overwrite an existing native-frame attempt")
    spec = importlib.util.spec_from_file_location("exo2world_hcu_deployment", args.deployment_entrypoint)
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load the configured deployment wrapper")
    deployment = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = deployment
    spec.loader.exec_module(deployment)
    preview_writer = deployment.save_videos_grid
    expected_parent = (args.video_output / "sample_000000").resolve()

    def save(videos, path: str, *positional, **kwargs) -> None:
        target = Path(path)
        if target.parent.resolve() == expected_parent and target.stem in CAMERAS and target.suffix == ".mp4":
            if kwargs.get("rescale") or kwargs.get("color_transfer_post_process"):
                raise ValueError("Native RGB export requires unmodified model output")
            if tuple(videos.shape) != (1, 3, len(mapping["sample_tokens"]), mapping["height"], mapping["width"]):
                raise ValueError(f"Unexpected generated camera tensor: {tuple(videos.shape)}")
            frames = (videos[0, :, index].detach().float().cpu().permute(1, 2, 0).numpy()
                      for index in range(videos.shape[2]))
            save_camera_frames(args.frames_output, mapping, target.stem, frames)
        preview_writer(videos, path, *positional, **kwargs)

    deployment.save_videos_grid = save
    sys.argv = [str(args.deployment_entrypoint), *inference_args]
    deployment.main()
    finish_manifest(args.frames_output, mapping, args.frame_map)


if __name__ == "__main__":
    main()
