#!/usr/bin/env python3
"""Validate an exported Exo2World generated-RGB nuScenes dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from generated_rgb_nuscenes import CAMERA_NAMES, validate_generated_rgb_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--version", default="v1.0-trainval")
    parser.add_argument("--camera-names", default=",".join(CAMERA_NAMES))
    parser.add_argument("--expected-frames", type=int, default=81)
    parser.add_argument("--target-width", type=int, default=1280)
    parser.add_argument("--target-height", type=int, default=704)
    parser.add_argument("--allow-missing-non-camera-data", action="store_true")
    parser.add_argument("--skip-devkit-check", action="store_true")
    parser.add_argument("--receipt", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cameras = tuple(item.strip() for item in args.camera_names.split(",") if item.strip())
    receipt = validate_generated_rgb_dataset(
        args.dataset_root.resolve(),
        version=args.version,
        camera_names=cameras,
        expected_frames=args.expected_frames,
        target_width=args.target_width,
        target_height=args.target_height,
        require_non_camera_data=not args.allow_missing_non_camera_data,
        devkit_check=not args.skip_devkit_check,
    )
    if args.receipt:
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        with args.receipt.open("w", encoding="utf-8") as handle:
            json.dump(receipt, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
    print(json.dumps(receipt, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
