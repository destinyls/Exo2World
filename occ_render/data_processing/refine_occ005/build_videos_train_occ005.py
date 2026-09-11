#!/usr/bin/env python3
import argparse
import json
import logging
import pickle
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

try:
    from pipeline_state import (
        DYNAMIC_OCC_CACHE_SCHEMA_VERSION,
        REQUIRED_DYNAMIC_TILE_FIELDS,
        SceneInputs,
        config_hash,
        config_record,
        dynamic_stage_ready,
        dynamic_stage_uses_dynamic,
        metadata_has_tiles,
        remove_path,
        run_command,
        stage_config_matches,
        track_stage_ready,
        write_stage_config,
    )
    from training_occ005_manifest import CAM_NAMES, scene_condition_ready, write_meta
except ImportError:
    from .pipeline_state import (
        DYNAMIC_OCC_CACHE_SCHEMA_VERSION,
        REQUIRED_DYNAMIC_TILE_FIELDS,
        SceneInputs,
        config_hash,
        config_record,
        dynamic_stage_ready,
        dynamic_stage_uses_dynamic,
        metadata_has_tiles,
        remove_path,
        run_command,
        stage_config_matches,
        track_stage_ready,
        write_stage_config,
    )
    from .training_occ005_manifest import CAM_NAMES, scene_condition_ready, write_meta

DEFAULT_RENDER_RATIO_SPEC = (
    "1:0.35,8:0.35,11:0.35,12:0.35,13:0.30,14:0.30,15:0.30,16:0.30,"
    "2:0.30,3:0.30,4:0.30,5:0.30,6:0.30,7:0.30,9:0.30,10:0.30"
)
DEFAULT_STATIC_COUNT_SPEC = (
    "1:22,8:22,11:22,12:22,13:20,14:20,15:20,16:20"
)
PRODUCTION_DYNAMIC_LABEL_GATE = "any_dynamic"
PRODUCTION_DYNAMIC_PRIORITY_DEPTH_MARGIN = -1.0
PRODUCTION_DEPTH_MIN = 0.51
PRODUCTION_DEPTH_MAX = 120.0
PRODUCTION_IMAGE_WIDTH = 1280
PRODUCTION_IMAGE_HEIGHT = 704
PRODUCTION_TRAINING_REPEAT = 6
PRODUCTION_TRAINING_FPS = 12
PRODUCTION_TRAINING_VIDEO_BACKEND = "opencv"
PRODUCTION_SEMANTIC_COLOR_ORDER = "rgb"
PRODUCTION_STREAM_TRAINING_VIDEOS = True
PRODUCTION_EXPORT_DEPTH_RAW = False
PRODUCTION_BOX_GAUSSIAN_INDEPENDENT_RENDER = True
PRODUCTION_BOX_GAUSSIAN_COLOR_MODE = "semantic_frontness_strong_light"
PRODUCTION_BOX_SOURCE = "nuscenes"
PRODUCTION_NUSCENES_VERSION = "v1.0-trainval"
PRODUCTION_BOX_GAUSSIAN_PREFIX = "BOX_GAUSSIAN_NUSC_FRONTNESS_OCC005"
PRODUCTION_BOX_GAUSSIAN_RENDER_MODE = "analytic"
PRODUCTION_BOX_GAUSSIAN_GRID_RESOLUTION = 9
PRODUCTION_BOX_GAUSSIAN_POINT_RADIUS = 2
PRODUCTION_BOX_GAUSSIAN_ALPHA_SCALE = 0.72
PRODUCTION_BOX_GAUSSIAN_BOX_FRAME = "lidar"
PRODUCTION_BOX_GAUSSIAN_BOX_SIZE_ORDER = "wlh"
PRODUCTION_BOX_GAUSSIAN_YAW_OFFSET_DEG = 90.0
PRODUCTION_BOX_GAUSSIAN_FRONT_AXIS_SIGN = 1
PRODUCTION_BOX_GAUSSIAN_DRAW_BOXES = False
PRODUCTION_BOX_GAUSSIAN_DRAW_HEADING = False
RGB_LINK_MODE = "symlink"


LOGGER = logging.getLogger(__name__)
SCRIPT_DIR = Path(__file__).resolve().parent
PIPELINE_CONFIG_VERSION = 9


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build full GenieDrive videos_train_occ005 from multi-frame accumulated OCC renders."
    )
    parser.add_argument("--dataset_path", type=Path, default=Path("occ_render/data"))
    parser.add_argument("--eval_mode", type=str, default="train")
    parser.add_argument("--info_file", type=Path, default=None)
    parser.add_argument("--source_videos_dir", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--static_root", type=Path, default=None)
    parser.add_argument("--tracks_root", type=Path, default=None)
    parser.add_argument("--dynamic_root", type=Path, default=None)
    parser.add_argument("--render_root", type=Path, default=None)
    parser.add_argument("--logs_root", type=Path, default=None)

    parser.add_argument("--scene_start", type=int, default=0)
    parser.add_argument("--num_scenes", type=int, default=None)
    parser.add_argument("--worker_id", type=int, default=0)
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--write_meta_only", action="store_true")
    parser.add_argument("--strict_meta", action="store_true")

    parser.add_argument("--fine_res", type=float, default=0.05)
    parser.add_argument("--frame_stride", type=int, default=6)
    parser.add_argument("--max_keyframes", type=int, default=40)
    parser.add_argument("--sequence_roi_half_extent_xy", type=float, default=40.0)
    parser.add_argument("--sequence_roi_z_bounds", nargs=2, type=float, default=(-2.4, 6.4))
    parser.add_argument("--static_min_valid_vote_ratio", type=float, default=0.18)
    parser.add_argument("--static_min_valid_votes", type=int, default=1)
    parser.add_argument("--static_frame_chunk", type=int, default=8)
    parser.add_argument("--tile_size", nargs=3, type=float, default=(10.0, 10.0, 4.0))
    parser.add_argument("--max_cells_per_batch", type=int, default=500_000)
    parser.add_argument(
        "--dynamic_min_valid_vote_ratio",
        type=float,
        default=0.40,
        help=(
            "Dynamic voxel valid-vote ratio. Negative values are not supported; dynamic count-only filtering is disabled."
        ),
    )
    parser.add_argument("--render_class_min_vote_ratios", type=str, default=DEFAULT_RENDER_RATIO_SPEC)
    parser.add_argument("--render_class_min_valid_votes", type=str, default=DEFAULT_STATIC_COUNT_SPEC)
    parser.add_argument(
        "--rasterizer_path",
        type=Path,
        default=Path("occ_rasterizer"),
        help="Path to the Gaussian rasterizer package that provides gaussian_renderer.",
    )
    parser.add_argument("--skip_existing", dest="skip_existing", action="store_true", default=True)
    parser.add_argument("--no_skip_existing", dest="skip_existing", action="store_false")
    parser.add_argument(
        "--force_rebuild",
        action="store_true",
        help="Delete per-scene OCC005 intermediates and outputs before rebuilding.",
    )
    parser.add_argument(
        "--reuse_existing_stages",
        action="store_true",
        help=(
            "Reuse ready static/track/dynamic stage caches even when their saved build_config hash differs. "
            "This is intended for render-only condition regeneration after changing visualization settings."
        ),
    )
    parser.add_argument(
        "--depth_only_update",
        action="store_true",
        help=(
            "Supplement DEPTH_RAW_OCC005 outputs for an existing videos_train_occ005 directory. "
            "Existing RGB/SEMANTIC_OCC005/BOX_GAUSSIAN videos are preserved."
        ),
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.dynamic_min_valid_vote_ratio is None or float(args.dynamic_min_valid_vote_ratio) < 0:
        raise ValueError("Dynamic OCC accumulation is ratio-only; --dynamic_min_valid_vote_ratio must be non-negative.")


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")


def default_info_file(dataset_path: Path, eval_mode: str) -> Path:
    return dataset_path / f"nuscenes_interp_12Hz_infos_{eval_mode}.pkl"


def resolved_paths(args: argparse.Namespace) -> Dict[str, Path]:
    dataset_path = args.dataset_path
    return {
        "info_file": args.info_file or default_info_file(dataset_path, args.eval_mode),
        "source_videos_dir": args.source_videos_dir or dataset_path / f"videos_{args.eval_mode}",
        "output_dir": args.output_dir or dataset_path / f"videos_{args.eval_mode}_occ005",
        "static_root": args.static_root or dataset_path / f"refined_static_occ005_{args.eval_mode}_roi40_ratio018",
        "tracks_root": args.tracks_root or dataset_path / f"nuscenes_keyframe_tracks_occ005_{args.eval_mode}",
        "dynamic_root": args.dynamic_root or dataset_path / f"refined_dynamic_occ005_{args.eval_mode}_roi40_ratio040_v2",
        "render_root": args.render_root or dataset_path / f"render_cache_occ005_{args.eval_mode}",
        "logs_root": args.logs_root or dataset_path / f"videos_{args.eval_mode}_occ005_logs",
    }


def load_scene_tokens(info_file: Path) -> List[Sequence[str]]:
    with info_file.open("rb") as handle:
        cfg = pickle.load(handle)
    if "scene_tokens" not in cfg:
        raise KeyError(f"{info_file} does not contain scene_tokens.")
    return list(cfg["scene_tokens"])


def selected_scene_indices(args: argparse.Namespace, scene_count: int) -> List[int]:
    end = scene_count if args.num_scenes is None else min(scene_count, args.scene_start + args.num_scenes)
    indices = list(range(args.scene_start, end))
    if args.num_workers <= 1:
        return indices
    return [index for index in indices if index % args.num_workers == args.worker_id]


def scene_keyframes(tokens: Sequence[str], stride: int, max_keyframes: int) -> Tuple[str, ...]:
    selected = tuple(tokens[:: max(1, stride)])
    if max_keyframes > 0:
        return selected[:max_keyframes]
    return selected


def make_scene_inputs(args: argparse.Namespace, paths: Dict[str, Path], scene_index: int, tokens: Sequence[str]) -> SceneInputs:
    scene_name = f"scene_{scene_index:06d}"
    return SceneInputs(
        scene_index=scene_index,
        keyframe_tokens=scene_keyframes(tokens, args.frame_stride, args.max_keyframes),
        static_dir=paths["static_root"] / scene_name,
        track_dir=paths["tracks_root"] / scene_name,
        dynamic_dir=paths["dynamic_root"] / scene_name,
        render_dir=paths["render_root"] / scene_name,
    )


def expected_render_config_from_stages(
    args: argparse.Namespace,
    paths: Dict[str, Path],
    scene: SceneInputs,
    allow_existing_stage_configs: bool = False,
) -> Optional[Dict]:
    static_config = static_stage_config(args, paths, scene)
    if not metadata_has_tiles(scene.static_dir / "metadata.json"):
        return None
    if not allow_existing_stage_configs and not stage_config_matches(scene.static_dir, static_config):
        return None
    if not allow_existing_stage_configs:
        track_config = track_stage_config(args, paths, scene)
        track_json = scene.track_dir / f"nuscenes_keyframe_tracks_scene{scene.scene_index}.json"
        if not track_stage_ready(track_json) or not stage_config_matches(scene.track_dir, track_config):
            return None
    dynamic_config = dynamic_stage_config(args, paths, scene, static_config)
    if not dynamic_stage_ready(scene):
        return None
    if not allow_existing_stage_configs and not stage_config_matches(scene.dynamic_dir, dynamic_config):
        return None
    use_dynamic = dynamic_stage_uses_dynamic(scene)
    if use_dynamic is None:
        return None
    return render_stage_config(args, paths, scene, static_config, dynamic_config, use_dynamic)


def scene_generated_output_paths(output_dir: Path, scene_index: int) -> List[Path]:
    paths = [output_dir / f"OCC005_CONFIG_{scene_index:06d}.json"]
    for cam_name in CAM_NAMES:
        paths.append(output_dir / f"SEMANTIC_OCC005_{scene_index:06d}_{cam_name}.mp4")
        paths.append(output_dir / f"DEPTH_RAW_OCC005_{scene_index:06d}_{cam_name}.npz")
        paths.append(output_dir / f"{PRODUCTION_BOX_GAUSSIAN_PREFIX}_{scene_index:06d}_{cam_name}.mp4")
    return paths


def clear_scene_generated_outputs(output_dir: Path, scene_index: int) -> None:
    for path in scene_generated_output_paths(output_dir, scene_index):
        if path.exists() or path.is_symlink():
            remove_path(path)


def training_output_config_path(output_dir: Path, scene_index: int) -> Path:
    return output_dir / f"OCC005_CONFIG_{scene_index:06d}.json"


def write_training_output_config(output_dir: Path, scene_index: int, payload: Dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with training_output_config_path(output_dir, scene_index).open("w", encoding="utf-8") as handle:
        json.dump(config_record(payload), handle, indent=2, sort_keys=True)


def scene_output_ready(output_dir: Path, scene_index: int, payload: Dict) -> bool:
    return scene_condition_ready(output_dir, scene_index, payload)


def common_scene_config(args: argparse.Namespace, paths: Dict[str, Path], scene: SceneInputs) -> Dict:
    return {
        "pipeline_config_version": PIPELINE_CONFIG_VERSION,
        "scene_index": scene.scene_index,
        "target_tokens": list(scene.keyframe_tokens),
        "eval_mode": args.eval_mode,
        "info_file": str(paths["info_file"]),
        "fine_res": float(args.fine_res),
        "frame_stride": int(args.frame_stride),
        "max_keyframes": int(args.max_keyframes),
        "sequence_roi_half_extent_xy": float(args.sequence_roi_half_extent_xy),
        "sequence_roi_z_bounds": [float(value) for value in args.sequence_roi_z_bounds],
        "tile_size": [float(value) for value in args.tile_size],
    }


def static_stage_config(args: argparse.Namespace, paths: Dict[str, Path], scene: SceneInputs) -> Dict:
    payload = common_scene_config(args, paths, scene)
    payload.update(
        {
            "stage": "static",
            "static_min_valid_vote_ratio": float(args.static_min_valid_vote_ratio),
            "static_min_valid_votes": int(args.static_min_valid_votes),
            "static_frame_chunk": int(args.static_frame_chunk),
            "max_cells_per_batch": int(args.max_cells_per_batch),
        }
    )
    return payload


def track_stage_config(args: argparse.Namespace, paths: Dict[str, Path], scene: SceneInputs) -> Dict:
    payload = common_scene_config(args, paths, scene)
    payload.update({"stage": "tracks"})
    return payload


def dynamic_stage_config(args: argparse.Namespace, paths: Dict[str, Path], scene: SceneInputs, static_config: Dict) -> Dict:
    payload = common_scene_config(args, paths, scene)
    payload.update(
        {
            "stage": "dynamic",
            "dynamic_cache_schema_version": DYNAMIC_OCC_CACHE_SCHEMA_VERSION,
            "dynamic_min_valid_votes": 0,
            "dynamic_min_valid_vote_ratio": float(args.dynamic_min_valid_vote_ratio),
            "dynamic_label_gate": PRODUCTION_DYNAMIC_LABEL_GATE,
            "static_config_hash": config_hash(static_config),
        }
    )
    return payload


def render_stage_config(
    args: argparse.Namespace,
    paths: Dict[str, Path],
    scene: SceneInputs,
    static_config: Dict,
    dynamic_config: Dict,
    use_dynamic: bool,
) -> Dict:
    payload = common_scene_config(args, paths, scene)
    payload.update(
        {
            "stage": "render_training_outputs",
            "static_config_hash": config_hash(static_config),
            "dynamic_config_hash": config_hash(dynamic_config) if use_dynamic else "",
            "use_dynamic": bool(use_dynamic),
            "render_class_min_vote_ratios": args.render_class_min_vote_ratios,
            "render_class_min_valid_votes": args.render_class_min_valid_votes,
            "dynamic_priority": True,
            "dynamic_priority_depth_margin": PRODUCTION_DYNAMIC_PRIORITY_DEPTH_MARGIN,
            "depth_min": PRODUCTION_DEPTH_MIN,
            "depth_max": PRODUCTION_DEPTH_MAX,
            "image_width": PRODUCTION_IMAGE_WIDTH,
            "image_height": PRODUCTION_IMAGE_HEIGHT,
            "training_repeat": PRODUCTION_TRAINING_REPEAT,
            "training_fps": PRODUCTION_TRAINING_FPS,
            "training_video_backend": PRODUCTION_TRAINING_VIDEO_BACKEND,
            "semantic_condition_color_order": PRODUCTION_SEMANTIC_COLOR_ORDER,
            "stream_training_videos": PRODUCTION_STREAM_TRAINING_VIDEOS,
            "export_depth_raw": PRODUCTION_EXPORT_DEPTH_RAW,
            "render_box_gaussian": True,
            "box_gaussian_independent_render": PRODUCTION_BOX_GAUSSIAN_INDEPENDENT_RENDER,
            "box_source": PRODUCTION_BOX_SOURCE,
            "nuscenes_version": PRODUCTION_NUSCENES_VERSION,
            "training_box_gaussian_prefix": PRODUCTION_BOX_GAUSSIAN_PREFIX,
            "box_gaussian_color_mode": PRODUCTION_BOX_GAUSSIAN_COLOR_MODE,
            "box_gaussian_render_mode": PRODUCTION_BOX_GAUSSIAN_RENDER_MODE,
            "box_gaussian_grid_resolution": PRODUCTION_BOX_GAUSSIAN_GRID_RESOLUTION,
            "box_gaussian_point_radius": PRODUCTION_BOX_GAUSSIAN_POINT_RADIUS,
            "box_gaussian_alpha_scale": PRODUCTION_BOX_GAUSSIAN_ALPHA_SCALE,
            "box_gaussian_box_frame": PRODUCTION_BOX_GAUSSIAN_BOX_FRAME,
            "box_gaussian_box_size_order": PRODUCTION_BOX_GAUSSIAN_BOX_SIZE_ORDER,
            "box_gaussian_yaw_offset_deg": PRODUCTION_BOX_GAUSSIAN_YAW_OFFSET_DEG,
            "box_gaussian_front_axis_sign": PRODUCTION_BOX_GAUSSIAN_FRONT_AXIS_SIGN,
            "box_gaussian_draw_boxes": PRODUCTION_BOX_GAUSSIAN_DRAW_BOXES,
            "box_gaussian_draw_heading": PRODUCTION_BOX_GAUSSIAN_DRAW_HEADING,
            "box_gaussian_background_color": "255,255,255",
        }
    )
    return payload


def ensure_reusable_stage(
    stage_dir: Path,
    expected_config: Dict,
    content_ready: bool,
    stage_name: str,
    force_rebuild: bool,
    reuse_existing_stages: bool = False,
) -> bool:
    if force_rebuild and stage_dir.exists():
        LOGGER.info("Force rebuild: removing %s stage dir %s", stage_name, stage_dir)
        shutil.rmtree(stage_dir)
        return False
    if not content_ready:
        if stage_dir.exists():
            LOGGER.warning("Removing incomplete %s stage dir: %s", stage_name, stage_dir)
            shutil.rmtree(stage_dir)
        return False
    if reuse_existing_stages:
        LOGGER.info("Reusing existing %s stage despite config hash mismatch checks: %s", stage_name, stage_dir)
        return True
    if stage_config_matches(stage_dir, expected_config):
        return True
    LOGGER.warning("Removing %s stage dir with mismatched/missing config: %s", stage_name, stage_dir)
    shutil.rmtree(stage_dir)
    return False


def ensure_rgb_inputs(scene_index: int, source_dir: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for cam_name in CAM_NAMES:
        name = f"RGB_{scene_index:06d}_{cam_name}.mp4"
        source = source_dir / name
        target = output_dir / name
        if not source.exists():
            raise FileNotFoundError(f"Missing source RGB video: {source}")
        if target.exists() or target.is_symlink():
            stale_symlink = target.is_symlink() and not target.exists()
            empty_file = target.is_file() and not target.is_symlink() and target.stat().st_size <= 0
            if not stale_symlink and not empty_file:
                continue
            remove_path(target)
        if RGB_LINK_MODE == "symlink":
            target.symlink_to(source)
        else:
            raise ValueError(f"Unsupported RGB link mode: {RGB_LINK_MODE}")


def existing_depth_only_dynamic_usage(scene: SceneInputs) -> bool:
    if not metadata_has_tiles(scene.static_dir / "metadata.json"):
        raise RuntimeError(
            f"Depth-only update requires existing static OCC tiles: {scene.static_dir}"
        )
    if not dynamic_stage_ready(scene):
        raise RuntimeError(
            f"Depth-only update requires existing dynamic OCC cache: {scene.dynamic_dir}"
        )
    use_dynamic = dynamic_stage_uses_dynamic(scene)
    if use_dynamic is None:
        raise RuntimeError(
            f"Depth-only update cannot determine dynamic usage: {scene.dynamic_dir}"
        )
    return bool(use_dynamic)


def static_command(args: argparse.Namespace, paths: Dict[str, Path], scene: SceneInputs) -> List[str]:
    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "static_occ_backward_fusion.py"),
        "--dataset_path",
        str(args.dataset_path),
        "--info_file",
        str(paths["info_file"]),
        "--eval_mode",
        args.eval_mode,
        "--occ_base_path",
        str(args.dataset_path / "gts"),
        "--save_dir",
        str(scene.static_dir),
        "--scene_index",
        str(scene.scene_index),
        "--frame_stride",
        str(args.frame_stride),
        "--max_frames",
        str(args.max_keyframes),
        "--fine_res",
        f"{args.fine_res:g}",
        "--tile_size",
        *(f"{value:g}" for value in args.tile_size),
        "--frame_chunk",
        str(args.static_frame_chunk),
        "--max_cells_per_batch",
        str(args.max_cells_per_batch),
        "--min_valid_votes",
        str(args.static_min_valid_votes),
        "--min_valid_vote_ratio",
        f"{args.static_min_valid_vote_ratio:g}",
        "--sequence_roi_half_extent_xy",
        f"{args.sequence_roi_half_extent_xy:g}",
        "--sequence_roi_z_bounds",
        *(f"{value:g}" for value in args.sequence_roi_z_bounds),
        "--save_semantic_votes",
        "--skip_missing_occ",
    ]
    if args.skip_existing:
        cmd.append("--skip_existing")
    return cmd


def track_command(args: argparse.Namespace, paths: Dict[str, Path], scene: SceneInputs) -> List[str]:
    return [
        sys.executable,
        str(SCRIPT_DIR / "nuscenes_keyframe_tracks.py"),
        "--dataroot",
        str(args.dataset_path),
        "--info_file",
        str(paths["info_file"]),
        "--save_dir",
        str(scene.track_dir),
        "--scene_index",
        str(scene.scene_index),
        "--max_keyframes",
        str(args.max_keyframes),
        "--target_tokens",
        ",".join(scene.keyframe_tokens),
    ]


def dynamic_command(args: argparse.Namespace, paths: Dict[str, Path], scene: SceneInputs, track_json: Path) -> List[str]:
    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "dynamic_occ_track_fusion.py"),
        "--keyframe_tracks_json",
        str(track_json),
        "--occ_base_path",
        str(args.dataset_path / "gts"),
        "--save_dir",
        str(scene.dynamic_dir),
        "--reference_occ_dir",
        str(scene.static_dir),
        "--eval_mode",
        args.eval_mode,
        "--fine_res",
        f"{args.fine_res:g}",
        "--tile_size",
        *(f"{value:g}" for value in args.tile_size),
        "--target_tokens",
        ",".join(scene.keyframe_tokens),
        "--allow_missing_target_tokens",
        "--resume",
    ]
    if args.dynamic_min_valid_vote_ratio is None or float(args.dynamic_min_valid_vote_ratio) < 0:
        raise ValueError("Dynamic OCC accumulation is ratio-only; --dynamic_min_valid_vote_ratio must be non-negative.")
    ratio = float(args.dynamic_min_valid_vote_ratio)
    cmd.extend(["--min_valid_vote_ratio", f"{ratio:g}"])
    cmd.extend(["--dynamic_label_gate", PRODUCTION_DYNAMIC_LABEL_GATE])
    return cmd


def render_command(
    args: argparse.Namespace,
    paths: Dict[str, Path],
    scene: SceneInputs,
    use_dynamic: bool,
    depth_only: bool = False,
) -> List[str]:
    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "render_scene_occ_sequence_gaussian.py"),
        "--static_occ_dir",
        str(scene.static_dir),
        "--info_file",
        str(paths["info_file"]),
        "--dataset_path",
        str(args.dataset_path),
        "--save_dir",
        str(scene.render_dir),
        "--target_tokens",
        ",".join(scene.keyframe_tokens),
        "--training_condition_dir",
        str(paths["output_dir"]),
        "--training_scene_id",
        str(scene.scene_index),
        "--class_min_vote_ratios",
        args.render_class_min_vote_ratios,
        "--class_min_valid_votes",
        args.render_class_min_valid_votes,
        "--min_depth",
        f"{PRODUCTION_DEPTH_MIN:g}",
        "--max_depth",
        f"{PRODUCTION_DEPTH_MAX:g}",
        "--image_width",
        str(PRODUCTION_IMAGE_WIDTH),
        "--image_height",
        str(PRODUCTION_IMAGE_HEIGHT),
        "--training_repeat",
        str(PRODUCTION_TRAINING_REPEAT),
        "--training_fps",
        str(PRODUCTION_TRAINING_FPS),
        "--training_video_backend",
        PRODUCTION_TRAINING_VIDEO_BACKEND,
        "--semantic_condition_color_order",
        PRODUCTION_SEMANTIC_COLOR_ORDER,
        "--dynamic_priority_depth_margin",
        f"{PRODUCTION_DYNAMIC_PRIORITY_DEPTH_MARGIN:g}",
        "--rasterizer_path",
        str(args.rasterizer_path),
        "--require_ego_margin_xy",
        f"{args.sequence_roi_half_extent_xy:g}",
        "--export_training_conditions",
        "--skip_surround_outputs",
        "--skip_training_meta",
        "--dynamic_priority",
    ]
    if PRODUCTION_STREAM_TRAINING_VIDEOS:
        cmd.append("--stream_training_videos")
    if depth_only:
        cmd.extend(["--skip_training_semantic_video", "--skip_training_box_videos"])
    elif not PRODUCTION_BOX_GAUSSIAN_INDEPENDENT_RENDER:
        cmd.extend(
            [
                "--render_box_gaussian",
                "--box_source",
                PRODUCTION_BOX_SOURCE,
                "--nuscenes_dataroot",
                str(args.dataset_path),
                "--nuscenes_version",
                PRODUCTION_NUSCENES_VERSION,
                "--training_box_gaussian_prefix",
                PRODUCTION_BOX_GAUSSIAN_PREFIX,
                "--box_gaussian_color_mode",
                PRODUCTION_BOX_GAUSSIAN_COLOR_MODE,
                "--box_gaussian_render_mode",
                PRODUCTION_BOX_GAUSSIAN_RENDER_MODE,
                "--box_gaussian_grid_resolution",
                str(PRODUCTION_BOX_GAUSSIAN_GRID_RESOLUTION),
                "--box_gaussian_point_radius",
                str(PRODUCTION_BOX_GAUSSIAN_POINT_RADIUS),
                "--box_gaussian_alpha_scale",
                f"{PRODUCTION_BOX_GAUSSIAN_ALPHA_SCALE:g}",
                "--box_gaussian_box_frame",
                PRODUCTION_BOX_GAUSSIAN_BOX_FRAME,
                "--box_gaussian_box_size_order",
                PRODUCTION_BOX_GAUSSIAN_BOX_SIZE_ORDER,
                "--box_gaussian_yaw_offset_deg",
                f"{PRODUCTION_BOX_GAUSSIAN_YAW_OFFSET_DEG:g}",
                "--box_gaussian_front_axis_sign",
                str(PRODUCTION_BOX_GAUSSIAN_FRONT_AXIS_SIGN),
            ]
        )
    if not PRODUCTION_EXPORT_DEPTH_RAW:
        cmd.append("--skip_training_depth_raw")
    if PRODUCTION_BOX_GAUSSIAN_DRAW_BOXES and not depth_only:
        cmd.append("--box_gaussian_draw_boxes")
    if PRODUCTION_BOX_GAUSSIAN_DRAW_HEADING and not depth_only:
        cmd.append("--box_gaussian_draw_heading")
    if use_dynamic:
        cmd.extend(["--dynamic_occ_dir", str(scene.dynamic_dir)])
    return cmd


def box_command(args: argparse.Namespace, paths: Dict[str, Path], scene: SceneInputs) -> List[str]:
    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "regenerate_box_gaussian_conditions.py"),
        "--dataset_dir",
        str(paths["output_dir"]),
        "--output_dir",
        str(paths["output_dir"]),
        "--info_file",
        str(paths["info_file"]),
        "--output_prefix",
        PRODUCTION_BOX_GAUSSIAN_PREFIX,
        "--box_source",
        PRODUCTION_BOX_SOURCE,
        "--nuscenes_dataroot",
        str(args.dataset_path),
        "--nuscenes_version",
        PRODUCTION_NUSCENES_VERSION,
        "--scene_start",
        str(scene.scene_index),
        "--num_scenes",
        "1",
        "--worker_id",
        "0",
        "--num_workers",
        "1",
        "--frame_stride",
        str(args.frame_stride),
        "--max_keyframes",
        str(args.max_keyframes),
        "--repeat",
        str(PRODUCTION_TRAINING_REPEAT),
        "--fps",
        str(PRODUCTION_TRAINING_FPS),
        "--height",
        str(PRODUCTION_IMAGE_HEIGHT),
        "--width",
        str(PRODUCTION_IMAGE_WIDTH),
        "--min_depth",
        f"{PRODUCTION_DEPTH_MIN:g}",
        "--max_depth",
        f"{PRODUCTION_DEPTH_MAX:g}",
        "--alpha_scale",
        f"{PRODUCTION_BOX_GAUSSIAN_ALPHA_SCALE:g}",
        "--grid_resolution",
        str(PRODUCTION_BOX_GAUSSIAN_GRID_RESOLUTION),
        "--point_radius",
        str(PRODUCTION_BOX_GAUSSIAN_POINT_RADIUS),
        "--box_frame",
        PRODUCTION_BOX_GAUSSIAN_BOX_FRAME,
        "--box_size_order",
        PRODUCTION_BOX_GAUSSIAN_BOX_SIZE_ORDER,
        "--yaw_offset_deg",
        f"{PRODUCTION_BOX_GAUSSIAN_YAW_OFFSET_DEG:g}",
        "--front_axis_sign",
        str(PRODUCTION_BOX_GAUSSIAN_FRONT_AXIS_SIGN),
        "--box_gaussian_color_mode",
        PRODUCTION_BOX_GAUSSIAN_COLOR_MODE,
        "--skip_meta",
    ]
    if PRODUCTION_BOX_GAUSSIAN_DRAW_HEADING:
        cmd.append("--draw_box_heading")
    else:
        cmd.append("--disable_box_heading")
    return cmd


def write_empty_dynamic_metadata(scene: SceneInputs) -> None:
    scene.dynamic_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "method": "dynamic_occ_track_fusion",
        "cache_schema": {
            "name": "dynamic_occ_track_fusion",
            "version": DYNAMIC_OCC_CACHE_SCHEMA_VERSION,
            "required_tile_fields": list(REQUIRED_DYNAMIC_TILE_FIELDS),
        },
        "empty_dynamic_tracks": True,
        "target_tokens": list(scene.keyframe_tokens),
        "fusion": {
            "fine_res": None,
            "min_valid_votes": 0,
            "min_valid_vote_ratio": None,
            "num_classes": 20,
            "dynamic_label_gate": PRODUCTION_DYNAMIC_LABEL_GATE,
            "strict_class_gate": False,
        },
    }
    with (scene.dynamic_dir / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)


def write_build_meta(
    args: argparse.Namespace,
    paths: Dict[str, Path],
    scene_tokens: Sequence[Sequence[str]],
    scene_indices: Sequence[int],
) -> None:
    expected_configs = {}
    missing_config = []
    for scene_index in scene_indices:
        scene = make_scene_inputs(args, paths, scene_index, scene_tokens[scene_index])
        expected_config = expected_render_config_from_stages(
            args,
            paths,
            scene,
            allow_existing_stage_configs=args.depth_only_update or args.reuse_existing_stages,
        )
        if expected_config is None:
            missing_config.append(scene_index)
            expected_configs[scene_index] = {"missing_stage_config": True, "scene_index": scene_index}
            continue
        expected_configs[scene_index] = expected_config
    if args.strict_meta and missing_config:
        raise RuntimeError(
            f"Cannot write strict meta; missing stage configs for {len(missing_config)} scenes, "
            f"first={missing_config[:10]}"
        )
    write_meta(paths["output_dir"], scene_indices, args.strict_meta, expected_configs=expected_configs)


def maybe_run_dynamic(
    args: argparse.Namespace,
    paths: Dict[str, Path],
    scene: SceneInputs,
    log_dir: Path,
    expected_config: Dict,
) -> bool:
    metadata_path = scene.dynamic_dir / "metadata.json"
    dynamic_ready = dynamic_stage_ready(scene)
    config_matches = stage_config_matches(scene.dynamic_dir, expected_config)
    if args.force_rebuild and scene.dynamic_dir.exists():
        LOGGER.info("Force rebuild: removing dynamic stage dir %s", scene.dynamic_dir)
        shutil.rmtree(scene.dynamic_dir)
    elif dynamic_ready:
        if args.reuse_existing_stages or config_matches:
            if args.reuse_existing_stages and not config_matches:
                LOGGER.info("Reusing existing dynamic stage despite config hash mismatch checks: %s", scene.dynamic_dir)
            return not json.loads(metadata_path.read_text(encoding="utf-8")).get("empty_dynamic_tracks", False)
        LOGGER.warning("Removing dynamic stage dir with mismatched/missing config: %s", scene.dynamic_dir)
        shutil.rmtree(scene.dynamic_dir)
    elif scene.dynamic_dir.exists() and not config_matches:
        LOGGER.warning("Removing incomplete dynamic stage dir with mismatched/missing config: %s", scene.dynamic_dir)
        shutil.rmtree(scene.dynamic_dir)
    elif scene.dynamic_dir.exists():
        LOGGER.info("Resuming config-matched incomplete dynamic stage: %s", scene.dynamic_dir)

    track_json = scene.track_dir / f"nuscenes_keyframe_tracks_scene{scene.scene_index}.json"
    # Preserve the stage identity before expensive fusion so a failed run is safely resumable.
    write_stage_config(scene.dynamic_dir, expected_config)
    code = run_command(dynamic_command(args, paths, scene, track_json), log_dir / "dynamic.log")
    if code == 0:
        write_stage_config(scene.dynamic_dir, expected_config)
        return True

    log_text = (log_dir / "dynamic.log").read_text(encoding="utf-8", errors="replace")
    if "No dynamic tracks selected" in log_text:
        write_empty_dynamic_metadata(scene)
        write_stage_config(scene.dynamic_dir, expected_config)
        LOGGER.info("Scene %06d has no selected dynamic tracks.", scene.scene_index)
        return False
    raise RuntimeError(f"Dynamic fusion failed for scene {scene.scene_index:06d}; see {log_dir / 'dynamic.log'}")


def process_scene(args: argparse.Namespace, paths: Dict[str, Path], scene: SceneInputs) -> None:
    log_dir = paths["logs_root"] / f"worker_{args.worker_id}" / f"scene_{scene.scene_index:06d}"
    static_config = static_stage_config(args, paths, scene)
    track_config = track_stage_config(args, paths, scene)
    dynamic_config = dynamic_stage_config(args, paths, scene, static_config)
    ensure_rgb_inputs(scene.scene_index, paths["source_videos_dir"], paths["output_dir"])
    if args.force_rebuild and not args.depth_only_update:
        clear_scene_generated_outputs(paths["output_dir"], scene.scene_index)
    render_config_with_dynamic = render_stage_config(
        args, paths, scene, static_config, dynamic_config, use_dynamic=True
    )
    render_config_without_dynamic = render_stage_config(
        args, paths, scene, static_config, dynamic_config, use_dynamic=False
    )
    if args.depth_only_update:
        use_dynamic = existing_depth_only_dynamic_usage(scene)
        render_config = render_stage_config(args, paths, scene, static_config, dynamic_config, use_dynamic)
        if args.skip_existing and scene_output_ready(paths["output_dir"], scene.scene_index, render_config):
            LOGGER.info("Scene %06d already has complete OCC005 training outputs.", scene.scene_index)
            return
        render_log_name = "render_depth_only.log"
        code = run_command(
            render_command(args, paths, scene, use_dynamic, depth_only=True),
            log_dir / render_log_name,
        )
        if code != 0:
            raise RuntimeError(f"Render/export failed for scene {scene.scene_index:06d}; see {log_dir / render_log_name}")
        write_training_output_config(paths["output_dir"], scene.scene_index, render_config)
        return
    if args.skip_existing and (
        scene_output_ready(paths["output_dir"], scene.scene_index, render_config_with_dynamic)
        or scene_output_ready(paths["output_dir"], scene.scene_index, render_config_without_dynamic)
    ):
        LOGGER.info("Scene %06d already has complete OCC005 training outputs.", scene.scene_index)
        return
    if not args.depth_only_update and scene_condition_ready(paths["output_dir"], scene.scene_index):
        LOGGER.warning("Clearing stale OCC005 training outputs for scene %06d.", scene.scene_index)
        clear_scene_generated_outputs(paths["output_dir"], scene.scene_index)

    track_json = scene.track_dir / f"nuscenes_keyframe_tracks_scene{scene.scene_index}.json"
    if not ensure_reusable_stage(
        scene.static_dir,
        static_config,
        metadata_has_tiles(scene.static_dir / "metadata.json"),
        "static",
        args.force_rebuild,
        args.reuse_existing_stages,
    ):
        code = run_command(static_command(args, paths, scene), log_dir / "static.log")
        if code != 0:
            raise RuntimeError(f"Static fusion failed for scene {scene.scene_index:06d}; see {log_dir / 'static.log'}")
        write_stage_config(scene.static_dir, static_config)

    if not ensure_reusable_stage(
        scene.track_dir,
        track_config,
        track_stage_ready(track_json),
        "tracks",
        args.force_rebuild,
        args.reuse_existing_stages,
    ):
        code = run_command(track_command(args, paths, scene), log_dir / "tracks.log")
        if code != 0:
            raise RuntimeError(f"Track export failed for scene {scene.scene_index:06d}; see {log_dir / 'tracks.log'}")
        write_stage_config(scene.track_dir, track_config)

    use_dynamic = maybe_run_dynamic(args, paths, scene, log_dir, dynamic_config)

    render_config = render_stage_config(args, paths, scene, static_config, dynamic_config, use_dynamic)
    if args.skip_existing and scene_output_ready(paths["output_dir"], scene.scene_index, render_config):
        LOGGER.info("Scene %06d already has complete OCC005 training outputs.", scene.scene_index)
        return
    if not args.depth_only_update:
        clear_scene_generated_outputs(paths["output_dir"], scene.scene_index)
    if args.force_rebuild and not args.depth_only_update and scene.render_dir.exists():
        shutil.rmtree(scene.render_dir)
    render_log_name = "render_depth_only.log" if args.depth_only_update else "render.log"
    code = run_command(
        render_command(args, paths, scene, use_dynamic, depth_only=args.depth_only_update),
        log_dir / render_log_name,
    )
    if code != 0:
        raise RuntimeError(f"Render/export failed for scene {scene.scene_index:06d}; see {log_dir / render_log_name}")
    if not args.depth_only_update and PRODUCTION_BOX_GAUSSIAN_INDEPENDENT_RENDER:
        box_log_name = "box_gaussian.log"
        code = run_command(box_command(args, paths, scene), log_dir / box_log_name)
        if code != 0:
            raise RuntimeError(
                f"Box Gaussian export failed for scene {scene.scene_index:06d}; see {log_dir / box_log_name}"
            )
    write_training_output_config(paths["output_dir"], scene.scene_index, render_config)


def main() -> None:
    configure_logging()
    args = parse_args()
    validate_args(args)
    paths = resolved_paths(args)
    scene_tokens = load_scene_tokens(paths["info_file"])
    indices = selected_scene_indices(args, len(scene_tokens))
    LOGGER.info("Worker %d/%d selected %d scenes.", args.worker_id, args.num_workers, len(indices))
    LOGGER.info("Output dir: %s", paths["output_dir"])

    if args.write_meta_only:
        meta_end = len(scene_tokens) if args.num_scenes is None else min(len(scene_tokens), args.scene_start + args.num_scenes)
        write_build_meta(args, paths, scene_tokens, range(args.scene_start, meta_end))
        return

    for scene_index in indices:
        scene = make_scene_inputs(args, paths, scene_index, scene_tokens[scene_index])
        if not scene.keyframe_tokens:
            raise ValueError(f"Scene {scene_index:06d} has no selected keyframe tokens.")
        LOGGER.info("Processing scene %06d with %d keyframes.", scene_index, len(scene.keyframe_tokens))
        process_scene(args, paths, scene)
    if args.num_workers <= 1:
        meta_end = len(scene_tokens) if args.num_scenes is None else min(len(scene_tokens), args.scene_start + args.num_scenes)
        write_build_meta(args, paths, scene_tokens, range(args.scene_start, meta_end))
    elif args.num_workers > 1:
        LOGGER.info("Multi-worker run: generate final meta after all workers finish with --write_meta_only --strict_meta.")


if __name__ == "__main__":
    main()
