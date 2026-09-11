#!/usr/bin/env python3
"""Unified condition dataset preparation entrypoint.

Two production modes are supported:

1. single_frame: direct per-frame OCC condition rendering, the default.
2. refine_occ005: multi-frame accumulated OCC005 rendering.

Both modes require Box Gaussian videos and keep Semantic OCC and Box Gaussian
as separate model-facing condition streams.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from nuscenes_api_index import build_nuscenes_api_cfg, parse_camera_names
from refine_occ005.exo2world_geometry import (
    OCC_COARSE_ORIGIN,
    OCC_COARSE_RES,
    TARGET_IMAGE_HEIGHT,
    TARGET_IMAGE_WIDTH,
)
from refine_occ005.occ005_constants import SURROUND_CAMERA_ORDER

LOGGER = logging.getLogger("prepare_condition_dataset")
SCRIPT_DIR = Path(__file__).resolve().parent
REFINE_DIR = SCRIPT_DIR / "refine_occ005"

SINGLE_FRAME_BOX_PREFIX = "BOX_GAUSSIAN_NUSC_FRONTNESS"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare Exo2World condition datasets in single-frame or refine_occ005 mode.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        choices=("single_frame", "refine_occ005"),
        default="single_frame",
        help="Condition generation mode. Defaults to direct single-frame OCC rendering.",
    )
    parser.add_argument("--dataset_path", type=Path, default=Path("data"))
    parser.add_argument("--eval_mode", type=str, default="train")
    parser.add_argument(
        "--index_source",
        choices=("nuscenes",),
        default="nuscenes",
        help="Frame index backend for single_frame mode. Only official nuScenes API indexing is supported.",
    )
    parser.add_argument("--occ_render_folder", type=str, default="gt_occ_conditions")
    parser.add_argument(
        "--occ_base_path",
        type=Path,
        default=None,
        help="Raw OCC volume root for single_frame mode. Defaults to <dataset_path>/gts.",
    )
    parser.add_argument(
        "--raw_output_name",
        type=str,
        default=None,
        help="Deprecated alias for --final_output_name. Output is now written directly at model resolution.",
    )
    parser.add_argument("--source_videos_dir", type=Path, default=None)
    parser.add_argument("--final_output_name", type=str, default=None)
    parser.add_argument("--final_meta_name", type=str, default=None)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--semantic_repeat", type=int, default=1)
    parser.add_argument("--num_scenes", type=int, default=None)
    parser.add_argument("--scene_start", type=int, default=0)
    parser.add_argument("--width", type=int, default=TARGET_IMAGE_WIDTH)
    parser.add_argument("--height", type=int, default=TARGET_IMAGE_HEIGHT)
    parser.add_argument(
        "--skip_resize",
        action="store_true",
        help="Deprecated no-op. Both modes write directly at the requested model resolution.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry_run", action="store_true")

    parser.add_argument("--prompt_mode", choices=("empty", "generic", "semantic"), default="semantic")
    parser.add_argument("--prompt_prefix", type=str, default="")
    parser.add_argument("--prompt_suffix", type=str, default="")
    parser.add_argument("--prompt_max_semantic_frames", type=int, default=4)
    parser.add_argument("--prompt_min_class_pixels", type=int, default=200)

    parser.add_argument("--occ_key", type=str, default="semantics")
    parser.add_argument("--mask_key", type=str, default=None)
    parser.add_argument("--occ_frame", choices=("ego", "lidar"), default="ego")
    parser.add_argument("--coarse_origin", nargs=3, type=float, default=OCC_COARSE_ORIGIN)
    parser.add_argument("--coarse_res", nargs=3, type=float, default=OCC_COARSE_RES)
    parser.add_argument("--static_classes", type=str, default="")
    parser.add_argument("--ignore_classes", type=str, default="0,17,255")
    parser.add_argument("--rasterizer_path", type=Path, default=Path("occ_rasterizer"))
    parser.add_argument("--gaussian_opacity", type=float, default=0.95)
    parser.add_argument("--gaussian_scale", type=float, default=None)
    parser.add_argument("--alpha_threshold", type=float, default=0.10)
    parser.add_argument("--max_points", type=int, default=0)
    parser.add_argument("--num_classes", type=int, default=20)
    parser.add_argument("--semantic_condition_color_order", choices=("rgb", "legacy_opencv"), default="rgb")

    parser.add_argument("--box_source", choices=("nuscenes",), default="nuscenes")
    parser.add_argument("--nuscenes_version", type=str, default="v1.0-trainval")
    parser.add_argument("--camera_names", type=str, default="CAM_FRONT,CAM_RIGHT,CAM_BACK,CAM_LEFT")
    parser.add_argument("--ego_pose_channel", type=str, default="LIDAR_TOP")
    parser.add_argument("--allow_missing_cameras", action="store_true")
    parser.add_argument("--gpu_ids", type=str, default="0,1,2,3,4,5,6,7")
    parser.add_argument("--threads_per_worker", type=int, default=2)
    parser.add_argument("--refine_launcher_mode", choices=("smoke", "full"), default="full")
    parser.add_argument("--refine_static_root", type=Path, default=None)
    parser.add_argument("--refine_tracks_root", type=Path, default=None)
    parser.add_argument("--refine_dynamic_root", type=Path, default=None)
    parser.add_argument("--refine_render_root", type=Path, default=None)
    parser.add_argument("--refine_logs_root", type=Path, default=None)
    return parser.parse_args()


def default_occ_base_path(dataset_path: Path) -> Path:
    return dataset_path / "gts"


def default_final_name(mode: str, eval_mode: str, width: int, height: int) -> str:
    if mode == "single_frame":
        return f"videos_{eval_mode}_single_frame_occ_box_{width}x{height}"
    return f"videos_{eval_mode}_occ005_{width}x{height}"


def default_final_meta_name(mode: str) -> str:
    if mode == "single_frame":
        return "meta_single_frame_occ_box_prompt.json"
    return "meta_occ005_box_prompt.json"


def run_command(command: list[str], env: dict[str, str] | None = None, dry_run: bool = False) -> None:
    LOGGER.info("RUN %s", " ".join(command))
    if dry_run:
        return
    subprocess.run(command, check=True, env=env)


def load_meta(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        meta = json.load(handle)
    if not isinstance(meta, list):
        raise ValueError(f"Expected list metadata in {path}, got {type(meta).__name__}")
    return meta


def resolve_box_path(root: Path, row: dict[str, Any], cam_name: str) -> Path:
    value = row.get(f"box_control_file_path_{cam_name}") or row.get(f"box_gaussian_file_path_{cam_name}")
    if not value:
        raise KeyError(f"Missing Box Gaussian path for {cam_name}")
    path = Path(str(value))
    return path if path.is_absolute() else root / path


def validate_box_gaussian(data_root: Path, meta_path: Path) -> None:
    rows = load_meta(meta_path)
    if not rows:
        raise ValueError(f"No metadata rows in {meta_path}")
    missing: list[str] = []
    for row_index, row in enumerate(rows):
        camera_names = row.get("camera_names")
        if not camera_names:
            raise KeyError(f"Row {row_index} is missing camera_names")
        for cam_name in camera_names:
            box_path = resolve_box_path(data_root, row, str(cam_name))
            if not box_path.exists() or box_path.stat().st_size <= 0:
                missing.append(str(box_path))
                if len(missing) >= 10:
                    break
        if len(missing) >= 10:
            break
    if missing:
        raise FileNotFoundError(f"Missing Box Gaussian videos, first={missing}")


def prepare_single_frame(args: argparse.Namespace, output_dir: Path, meta_out: Path) -> Path:
    occ_base_path = args.occ_base_path or default_occ_base_path(args.dataset_path)
    process_cmd = [
        sys.executable,
        str(SCRIPT_DIR / "render_single_frame_occ_gaussian.py"),
        "--dataset_path",
        str(args.dataset_path),
        "--eval_mode",
        args.eval_mode,
        "--index_source",
        args.index_source,
        "--nuscenes_version",
        args.nuscenes_version,
        "--camera_names",
        args.camera_names,
        "--ego_pose_channel",
        args.ego_pose_channel,
        "--occ_base_path",
        str(occ_base_path),
        "--occ_render_folder",
        args.occ_render_folder,
        "--save_folder",
        str(output_dir),
        "--max_workers",
        str(args.workers),
        "--semantic_repeat",
        str(args.semantic_repeat),
        "--fps",
        str(int(args.fps)),
        "--scene_start",
        str(args.scene_start),
        "--image_width",
        str(args.width),
        "--image_height",
        str(args.height),
        "--prompt_mode",
        args.prompt_mode,
        "--prompt_prefix",
        args.prompt_prefix,
        "--prompt_suffix",
        args.prompt_suffix,
        "--prompt_max_semantic_frames",
        str(args.prompt_max_semantic_frames),
        "--prompt_min_class_pixels",
        str(args.prompt_min_class_pixels),
        "--occ_key",
        args.occ_key,
        "--occ_frame",
        args.occ_frame,
        "--coarse_origin",
        *[str(value) for value in args.coarse_origin],
        "--coarse_res",
        *[str(value) for value in args.coarse_res],
        "--static_classes",
        args.static_classes,
        "--ignore_classes",
        args.ignore_classes,
        "--rasterizer_path",
        str(args.rasterizer_path),
        "--gaussian_opacity",
        str(args.gaussian_opacity),
        "--alpha_threshold",
        str(args.alpha_threshold),
        "--max_points",
        str(args.max_points),
        "--num_classes",
        str(args.num_classes),
        "--semantic_condition_color_order",
        args.semantic_condition_color_order,
    ]
    if args.allow_missing_cameras:
        process_cmd.append("--allow_missing_cameras")
    if args.mask_key is not None:
        process_cmd += ["--mask_key", args.mask_key]
    if args.gaussian_scale is not None:
        process_cmd += ["--gaussian_scale", str(args.gaussian_scale)]
    if args.num_scenes is not None:
        process_cmd += ["--num_scenes", str(args.num_scenes)]
    if not args.overwrite:
        process_cmd.append("--skip_existing")
    run_command(process_cmd, dry_run=args.dry_run)

    meta_in = output_dir / "meta.json"
    box_cmd = [
        sys.executable,
        str(SCRIPT_DIR / "render_single_frame_box_gaussian.py"),
        "--dataset_path",
        str(args.dataset_path),
        "--eval_mode",
        args.eval_mode,
        "--index_source",
        args.index_source,
        "--camera_names",
        args.camera_names,
        "--ego_pose_channel",
        args.ego_pose_channel,
        "--save_folder",
        str(output_dir),
        "--meta_in",
        str(meta_in),
        "--meta_out",
        str(meta_out),
        "--scene_start",
        str(args.scene_start),
        "--semantic_repeat",
        str(args.semantic_repeat),
        "--fps",
        str(args.fps),
        "--box_prefix",
        SINGLE_FRAME_BOX_PREFIX,
        "--box_source",
        args.box_source,
        "--nuscenes_version",
        args.nuscenes_version,
    ]
    if args.allow_missing_cameras:
        box_cmd.append("--allow_missing_cameras")
    if args.num_scenes is not None:
        box_cmd += ["--num_scenes", str(args.num_scenes)]
    if args.overwrite:
        box_cmd.append("--overwrite")
    if args.dry_run:
        box_cmd.append("--dry_run")
    run_command(box_cmd, dry_run=args.dry_run)
    return meta_out


def prepare_refine_info_cache(args: argparse.Namespace, output_dir: Path) -> Path:
    cameras = parse_camera_names(args.camera_names)
    if cameras != tuple(SURROUND_CAMERA_ORDER):
        raise ValueError(
            "refine_occ005 is the legacy six-view accumulation route and currently requires "
            f"camera_names={','.join(SURROUND_CAMERA_ORDER)}; got {','.join(cameras)}. "
            "Use mode=single_frame for the production four-view Exo2World path."
        )
    cache_path = output_dir / ".index_cache" / f"exo2world_infos_{args.eval_mode}.pkl"
    if args.dry_run:
        LOGGER.info("DRY RUN official API index -> %s", cache_path)
        return cache_path

    if cache_path.exists() and not args.overwrite:
        with cache_path.open("rb") as handle:
            cached = pickle.load(handle)
        metadata = cached.get("metadata", {}) if isinstance(cached, dict) else {}
        expected = {
            "version": args.nuscenes_version,
            "camera_names": list(cameras),
            "eval_mode": args.eval_mode,
            "index_source": "nuscenes",
        }
        mismatches = {key: (metadata.get(key), value) for key, value in expected.items() if metadata.get(key) != value}
        if mismatches:
            raise ValueError(f"Existing refine index cache does not match requested configuration: {mismatches}")
        LOGGER.info("Reusing official API index cache: %s", cache_path)
        return cache_path

    cfg = build_nuscenes_api_cfg(
        dataset_path=args.dataset_path,
        version=args.nuscenes_version,
        camera_names=cameras,
        ego_pose_channel=args.ego_pose_channel,
        allow_missing_cameras=args.allow_missing_cameras,
        eval_mode=args.eval_mode,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as handle:
        pickle.dump(cfg, handle, protocol=pickle.HIGHEST_PROTOCOL)
    LOGGER.info("Wrote official API index cache: %s", cache_path)
    return cache_path


def prepare_refine_occ005(args: argparse.Namespace, output_dir: Path) -> Path:
    info_file = prepare_refine_info_cache(args, output_dir)
    env = dict(os.environ)
    env.update(
        {
            "DATA_ROOT": str(args.dataset_path),
            "OUTPUT_DIR": str(output_dir),
            "EVAL_MODE": args.eval_mode,
            "INFO_FILE": str(info_file),
            "GPU_IDS": args.gpu_ids,
            "NUM_WORKERS": str(args.workers),
            "THREADS_PER_WORKER": str(args.threads_per_worker),
            "FRAME_STRIDE": str(args.semantic_repeat),
        }
    )
    optional_env = {
        "SOURCE_VIDEOS_DIR": args.source_videos_dir,
        "STATIC_ROOT": args.refine_static_root,
        "TRACKS_ROOT": args.refine_tracks_root,
        "DYNAMIC_ROOT": args.refine_dynamic_root,
        "RENDER_ROOT": args.refine_render_root,
        "LOGS_ROOT": args.refine_logs_root,
    }
    for key, value in optional_env.items():
        if value is not None:
            env[key] = str(value)
    if args.num_scenes is not None:
        env["NUM_SCENES"] = str(args.num_scenes)
    env["SCENE_START"] = str(args.scene_start)
    launcher = REFINE_DIR / "launch_occ005_stage2_render.sh"
    run_command(["bash", str(launcher), args.refine_launcher_mode], env=env, dry_run=args.dry_run)
    return output_dir / "meta_occ005.json"


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    args.dataset_path = args.dataset_path.resolve()
    if args.skip_resize:
        LOGGER.warning("--skip_resize is deprecated; preprocessing already writes model-resolution outputs.")
    final_meta_name = args.final_meta_name or default_final_meta_name(args.mode)

    output_name = args.final_output_name or args.raw_output_name or default_final_name(
        args.mode,
        args.eval_mode,
        args.width,
        args.height,
    )
    output_dir = args.dataset_path / output_name
    final_meta = output_dir / final_meta_name

    if args.mode == "single_frame":
        box_meta = prepare_single_frame(args, output_dir=output_dir, meta_out=final_meta)
        if not args.dry_run:
            validate_box_gaussian(output_dir, box_meta)
        LOGGER.info("Condition dataset preparation complete.")
        LOGGER.info("Output condition dir: %s", output_dir)
        LOGGER.info("Output meta: %s", box_meta)
        return

    if (args.width, args.height) != (TARGET_IMAGE_WIDTH, TARGET_IMAGE_HEIGHT):
        raise ValueError(
            "refine_occ005 currently renders directly at "
            f"{TARGET_IMAGE_WIDTH}x{TARGET_IMAGE_HEIGHT}; got {args.width}x{args.height}."
        )
    box_meta = prepare_refine_occ005(args, output_dir=output_dir)
    if not args.dry_run:
        validate_box_gaussian(output_dir, box_meta)
        if box_meta != final_meta:
            if final_meta.exists() and not args.overwrite:
                raise FileExistsError(f"Refusing to overwrite {final_meta}; pass --overwrite.")
            shutil.copy2(box_meta, final_meta)

    LOGGER.info("Condition dataset preparation complete.")
    LOGGER.info("Output condition dir: %s", output_dir)
    LOGGER.info("Output meta: %s", final_meta if not args.dry_run else box_meta)


if __name__ == "__main__":
    main()
