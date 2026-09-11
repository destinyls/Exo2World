#!/usr/bin/env python3
"""Run the GT occupancy to video pipeline.

This orchestrates the released GenieDrive workflow:

    gt_occ -> occ_rasterizer -> occ_render
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


LOGGER = logging.getLogger("gt_occ_to_video")


@dataclass(frozen=True)
class CommandStep:
    name: str
    cwd: Path
    command: list[str]


@dataclass(frozen=True)
class PipelinePaths:
    repo_root: Path
    data_path: Path
    occ_base_path: Path
    render_path: Path
    condition_path: Path
    ckpt_path: Path
    save_path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run gt_occ -> occ_rasterizer -> occ_render.",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=Path("occ_render/data"),
        help="Dataset root containing gts, metadata pkl files, images, and sweeps.",
    )
    parser.add_argument("--eval-split", default="val", choices=["train", "val"])
    parser.add_argument("--occ-base-path", type=Path, default=None)
    parser.add_argument("--occ-render-folder", default="gt_occ_conditions")
    parser.add_argument("--condition-folder", type=Path, default=Path("eval_videos"))
    parser.add_argument("--ckpt-path", type=Path, default=Path("occ_render/ckpts"))
    parser.add_argument("--save-path", type=Path, default=Path("occ_render/samples/evaluation"))
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--num-semantic-frames", type=int, default=14)
    parser.add_argument("--write-depth-condition", action="store_true")
    parser.add_argument("--write-depth-raw-condition", action="store_true")
    parser.add_argument("--depth-min", type=float, default=0.1)
    parser.add_argument("--depth-max", type=float, default=40.0)
    parser.add_argument("--depth-raw-prefix", default="DEPTH_RAW")
    parser.add_argument("--depth-prefix", default="DEPTH_RGB_LINEAR")
    parser.add_argument(
        "--depth-raw-dtype",
        choices=["float16", "float32"],
        default="float16",
        help="Storage dtype for generated DEPTH_RAW npz files.",
    )
    parser.add_argument(
        "--condition-mode",
        choices=["control_ref", "control_occ_only", "control_occ_depth_branch"],
        default="control_ref",
        help="Condition mode passed to the video generation pipeline.",
    )
    parser.add_argument("--condition-workers", type=int, default=16)
    parser.add_argument("--rasterizer-nproc", type=int, default=1)
    parser.add_argument("--video-nproc", type=int, default=1)
    parser.add_argument("--video-length", type=int, default=81)
    parser.add_argument("--selected-scene-index", type=int, default=None)
    parser.add_argument("--num-eval-samples", type=int, default=150)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--torchrun", default="torchrun")
    parser.add_argument("--skip-rasterize", action="store_true")
    parser.add_argument("--skip-condition", action="store_true")
    parser.add_argument("--skip-video", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--vis", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--check-env", action="store_true")
    parser.add_argument("--check-outputs", action="store_true")
    return parser.parse_args()


def resolve_repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def resolve_path(path: Path, repo_root: Path) -> Path:
    return path if path.is_absolute() else (repo_root / path).resolve()


def build_paths(args: argparse.Namespace, repo_root: Path) -> PipelinePaths:
    data_path = resolve_path(args.data_path, repo_root)
    occ_base_path = resolve_path(args.occ_base_path, repo_root) if args.occ_base_path else data_path / "gts"
    render_path = data_path / args.occ_render_folder
    condition_path = args.condition_folder if args.condition_folder.is_absolute() else data_path / args.condition_folder
    ckpt_path = resolve_path(args.ckpt_path, repo_root)
    save_path = resolve_path(args.save_path, repo_root)
    if args.run_name is not None:
        save_path = repo_root / "occ_render" / "samples" / args.run_name
    return PipelinePaths(
        repo_root=repo_root,
        data_path=data_path,
        occ_base_path=occ_base_path,
        render_path=render_path,
        condition_path=condition_path,
        ckpt_path=ckpt_path,
        save_path=save_path,
    )


def require_path(path: Path, description: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing {description}: {path}")


def validate_inputs(args: argparse.Namespace, paths: PipelinePaths) -> None:
    require_path(paths.data_path, "dataset root")

    if not args.skip_rasterize:
        require_path(paths.occ_base_path, "occupancy labels folder")
        require_path(
            paths.data_path / f"nuscenes_infos_{args.eval_split}_temporal_v3_scene.pkl",
            "rasterizer metadata pkl",
        )

    if not args.skip_condition:
        require_path(
            paths.data_path / f"nuscenes_interp_12Hz_infos_{args.eval_split}.pkl",
            "12Hz video metadata pkl",
        )
        if args.skip_rasterize:
            require_path(
                paths.render_path / args.eval_split,
                "pre-rendered semantic condition folder",
            )

    if not args.skip_video:
        require_path(paths.ckpt_path, "GenieDrive video checkpoint folder")
        require_path(
            paths.repo_root / "occ_render/models/Diffusion_Transformer/Wan2.1-Fun-V1.1-1.3B-Control",
            "Wan2.1-Fun base model folder",
        )
        if args.skip_condition:
            require_path(paths.condition_path, "prepared video condition folder")


def build_steps(args: argparse.Namespace, paths: PipelinePaths) -> list[CommandStep]:
    steps: list[CommandStep] = []

    if not args.skip_rasterize:
        raster_cmd = [
            args.torchrun,
            f"--nproc_per_node={args.rasterizer_nproc}",
            "render_eval_condition_gt.py",
            "--dataset_path",
            str(paths.data_path),
            "--occ_base_path",
            str(paths.occ_base_path),
            "--render_path",
            str(paths.render_path),
            "--eval_split",
            args.eval_split,
        ]
        if args.vis:
            raster_cmd.append("--vis")
        if args.skip_existing:
            raster_cmd.append("--skip_existing")
        steps.append(
            CommandStep(
                name="rasterize_gt_occupancy",
                cwd=paths.repo_root / "occ_rasterizer",
                command=raster_cmd,
            )
        )

    if not args.skip_condition:
        condition_folder = (
            str(paths.condition_path)
            if paths.condition_path.is_absolute()
            else str(args.condition_folder)
        )
        condition_cmd = [
            args.python,
            "data_processing/process_eval_cond.py",
            "--occ_render_folder",
            args.occ_render_folder,
            "--save_folder",
            condition_folder,
            "--dataset_path",
            str(paths.data_path),
            "--eval_mode",
            args.eval_split,
            "--num_semantic_frames",
            str(args.num_semantic_frames),
            "--max_workers",
            str(args.condition_workers),
        ]
        if args.selected_scene_index is not None:
            condition_cmd.extend(["--selected_scene_index", str(args.selected_scene_index)])
        if args.write_depth_condition:
            condition_cmd.append("--write_depth")
        if args.write_depth_raw_condition:
            condition_cmd.extend(
                [
                    "--write_depth_raw",
                    "--depth_raw_prefix",
                    args.depth_raw_prefix,
                    "--depth_raw_dtype",
                    args.depth_raw_dtype,
                ]
            )
        if (
            args.write_depth_condition
            or args.write_depth_raw_condition
        ):
            condition_cmd.extend(
                [
                    "--depth_min",
                    str(args.depth_min),
                    "--depth_max",
                    str(args.depth_max),
                ]
            )
        steps.append(
            CommandStep(
                name="prepare_video_conditions",
                cwd=paths.repo_root / "occ_render",
                command=condition_cmd,
            )
        )

    if not args.skip_video:
        video_cmd = [
            args.torchrun,
            f"--nproc_per_node={args.video_nproc}",
            "examples/wan2.1_fun/predict_v2v_control.py",
            "--ckpt_path",
            str(paths.ckpt_path),
            "--cond_path",
            str(paths.condition_path),
            "--save_path",
            str(paths.save_path),
            "--video_length",
            str(args.video_length),
            "--condition_mode",
            args.condition_mode,
        ]
        if args.condition_mode == "control_occ_depth_branch":
            video_cmd.extend(["--depth_prefix", args.depth_prefix])
        if args.selected_scene_index is not None:
            video_cmd.extend(["--eval_indices", str(args.selected_scene_index)])
        else:
            video_cmd.extend(["--num_eval_samples", str(args.num_eval_samples)])
        steps.append(
            CommandStep(
                name="generate_videos",
                cwd=paths.repo_root / "occ_render",
                command=video_cmd,
            )
        )

    return steps


def run_step(step: CommandStep, dry_run: bool) -> None:
    command_text = " ".join(step.command)
    LOGGER.info("[%s] cwd=%s", step.name, step.cwd)
    LOGGER.info("[%s] %s", step.name, command_text)
    if dry_run:
        return
    subprocess.run(step.command, cwd=step.cwd, check=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    repo_root = resolve_repo_root()
    paths = build_paths(args, repo_root)

    if args.check_env:
        command = [
            args.python,
            str(repo_root / "scripts" / "check_reproduction_env.py"),
            "--mode",
            "gt-occ",
            "--data-path",
            str(paths.data_path),
            "--occ-base-path",
            str(paths.occ_base_path),
            "--ckpt-path",
            str(paths.ckpt_path),
        ]
        subprocess.run(command, cwd=repo_root, check=True)
        return

    validate_inputs(args, paths)
    steps = build_steps(args, paths)
    if not steps:
        raise ValueError("No pipeline stages selected.")

    LOGGER.info("Dataset root: %s", paths.data_path)
    LOGGER.info("Occupancy labels: %s", paths.occ_base_path)
    LOGGER.info("Rendered conditions: %s", paths.render_path)
    LOGGER.info("Prepared video conditions: %s", paths.condition_path)
    LOGGER.info("Video outputs: %s", paths.save_path)

    for step in steps:
        run_step(step, dry_run=args.dry_run)

    if args.check_outputs and not args.skip_video and not args.dry_run:
        command = [
            args.python,
            str(repo_root / "scripts" / "check_outputs.py"),
            "--output-dir",
            str(paths.save_path),
        ]
        if args.selected_scene_index is not None:
            command.extend(["--sample-ids", str(args.selected_scene_index)])
        else:
            command.extend(["--num-samples", str(args.num_eval_samples)])
        subprocess.run(command, cwd=repo_root, check=True)


if __name__ == "__main__":
    main()
