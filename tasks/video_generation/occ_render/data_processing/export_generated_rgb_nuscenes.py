#!/usr/bin/env python3
"""CLI for publishing Exo2World generated videos as a nuScenes dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from generated_rgb_nuscenes import CAMERA_NAMES, ExportConfig, export_generated_rgb_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--version", default="v1.0-trainval")
    parser.add_argument("--metadata-archive", type=Path)
    parser.add_argument("--non-camera-archive", type=Path)
    parser.add_argument("--camera-names", default=",".join(CAMERA_NAMES))
    parser.add_argument("--expected-frames", type=int, default=81)
    parser.add_argument("--expected-fps", type=float, default=10.0)
    parser.add_argument("--fps-tolerance", type=float, default=0.25)
    parser.add_argument("--target-width", type=int, default=1280)
    parser.add_argument("--target-height", type=int, default=704)
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--copy-occ-data", action="store_true")
    parser.add_argument("--rebuild-infos", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--skip-non-camera-data",
        action="store_true",
        help="Publish RGB-only metadata without copying referenced LiDAR files.",
    )
    parser.add_argument(
        "--skip-devkit-check",
        action="store_true",
        help="Skip final NuScenes(...) load validation.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cameras = tuple(item.strip() for item in args.camera_names.split(",") if item.strip())
    config = ExportConfig(
        source_root=args.source_root,
        manifest_path=args.manifest,
        output_root=args.output_root,
        version=args.version,
        metadata_archive=args.metadata_archive,
        non_camera_archive=args.non_camera_archive,
        camera_names=cameras,
        expected_frames=args.expected_frames,
        expected_fps=args.expected_fps,
        fps_tolerance=args.fps_tolerance,
        target_width=args.target_width,
        target_height=args.target_height,
        jpeg_quality=args.jpeg_quality,
        copy_non_camera_data=not args.skip_non_camera_data,
        devkit_check=not args.skip_devkit_check,
        copy_occ_data=args.copy_occ_data,
        rebuild_infos=args.rebuild_infos,
        resume=args.resume,
    )
    receipt = export_generated_rgb_dataset(config)
    print(json.dumps(receipt, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
