#!/usr/bin/env python3
"""Resize native GT into an independent four-camera 1280x704 nuScenes dataset."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2

ROOT = Path(__file__).resolve().parents[1] / "occ_render"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data_processing"))
from data_processing.gt_rgb_nuscenes import GtExportConfig, export_gt_rgb_dataset, validate_gt_rgb_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--scene-name", action="append", default=[])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--skip-devkit-check", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.validate_only:
        result = validate_gt_rgb_dataset(args.output_root, devkit_check=not args.skip_devkit_check)
    else:
        if args.source_root is None:
            parser.error("--source-root is required for export")
        result = export_gt_rgb_dataset(GtExportConfig(
            source_root=args.source_root, output_root=args.output_root, scene_names=tuple(args.scene_name),
            workers=args.workers, jpeg_quality=args.jpeg_quality, resume=args.resume,
            devkit_check=not args.skip_devkit_check,
        ))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
