import argparse
import glob
import logging
import os
import pickle
import shutil
import subprocess
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from tqdm import tqdm

try:
    from occ_label_mapping import DYNAMIC_CLASS_IDS, IGNORE_LABEL, STATIC_CLASS_IDS, UNKNOWN_LABEL, labels_to_csv
    from static_occ_visualization import export_bev_png
    from static_occ_fusion_utils import (
        FusionConfig,
        FrameRecord,
        OccGeometry,
        audit_ego_xy_margins,
        build_frame_batches,
        build_frame_record,
        compute_sequence_ego_bounds,
        compute_world_bounds,
        enumerate_tiles,
        export_sparse_ply,
        fuse_tile_with_batches,
        load_npz_array,
        make_global_grid,
        run_synthetic_checks,
        save_sparse_tile,
        write_metadata,
    )
except ImportError:
    from .occ_label_mapping import DYNAMIC_CLASS_IDS, IGNORE_LABEL, STATIC_CLASS_IDS, UNKNOWN_LABEL, labels_to_csv
    from .static_occ_visualization import export_bev_png
    from .static_occ_fusion_utils import (
        FusionConfig,
        FrameRecord,
        OccGeometry,
        audit_ego_xy_margins,
        build_frame_batches,
        build_frame_record,
        compute_sequence_ego_bounds,
        compute_world_bounds,
        enumerate_tiles,
        export_sparse_ply,
        fuse_tile_with_batches,
        load_npz_array,
        make_global_grid,
        run_synthetic_checks,
        save_sparse_tile,
        write_metadata,
    )


LOGGER = logging.getLogger(__name__)

DEFAULT_STATIC_CLASSES = labels_to_csv(STATIC_CLASS_IDS)
DEFAULT_IGNORE_CLASSES = labels_to_csv((UNKNOWN_LABEL, *DYNAMIC_CLASS_IDS, IGNORE_LABEL))


def parse_int_list(value: str) -> Tuple[int, ...]:
    if value.strip() == "":
        return tuple()
    return tuple(int(item.strip()) for item in value.split(",") if item.strip())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fuse multi-frame static OCC into a finer world-grid sparse occupancy map."
    )
    parser.add_argument("--dataset_path", type=str, default="occ_render/data")
    parser.add_argument("--info_file", type=str, default=None)
    parser.add_argument("--eval_mode", type=str, default="train")
    parser.add_argument("--occ_base_path", type=str, default=None)
    parser.add_argument("--occ_npz_name", type=str, default="labels.npz")
    parser.add_argument("--occ_key", type=str, default="semantics")
    parser.add_argument("--mask_key", type=str, default=None)
    parser.add_argument("--save_dir", type=str, required=False, default="occ_render/data/refined_static_occ_debug")

    parser.add_argument("--scene_index", type=int, default=None)
    parser.add_argument("--num_scenes", type=int, default=1)
    parser.add_argument("--scene_start", type=int, default=0)
    parser.add_argument("--frame_stride", type=int, default=6)
    parser.add_argument("--max_frames", type=int, default=None)
    parser.add_argument("--skip_missing_occ", action="store_true")
    parser.add_argument("--skip_existing", action="store_true")

    parser.add_argument("--occ_frame", choices=("ego", "lidar"), default="ego")
    parser.add_argument("--coarse_shape", nargs=3, type=int, default=(200, 200, 16))
    parser.add_argument("--coarse_origin", nargs=3, type=float, default=(-40.0, -40.0, -1.0))
    parser.add_argument("--coarse_res", nargs=3, type=float, default=(0.4, 0.4, 0.4))
    parser.add_argument("--world_bounds", nargs=6, type=float, default=None)
    parser.add_argument(
        "--sequence_roi_half_extent_xy",
        type=float,
        default=None,
        help="If set, build bounds from the union of ego-local +/- value meters for every selected frame.",
    )
    parser.add_argument(
        "--sequence_roi_z_bounds",
        nargs=2,
        type=float,
        default=None,
        help="Z min/max in ego coordinates for --sequence_roi_half_extent_xy. Defaults to the OCC geometry z range.",
    )

    parser.add_argument("--fine_res", type=float, default=0.2)
    parser.add_argument("--tile_size", nargs=3, type=float, default=(20.0, 20.0, 8.0))
    parser.add_argument("--frame_chunk", type=int, default=4)
    parser.add_argument("--max_cells_per_batch", type=int, default=500_000)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")

    parser.add_argument("--min_valid_votes", type=int, default=3)
    parser.add_argument(
        "--min_valid_vote_ratio",
        type=float,
        default=None,
        help=(
            "If set, replace the absolute --min_valid_votes gate with "
            "valid_votes / coverage_votes >= ratio. coverage_votes counts source "
            "frames whose OCC grid covers the world cell."
        ),
    )
    parser.add_argument("--occ_threshold", type=float, default=0.5)
    parser.add_argument("--static_classes", type=str, default=DEFAULT_STATIC_CLASSES)
    parser.add_argument("--ignore_classes", type=str, default=DEFAULT_IGNORE_CLASSES)
    parser.add_argument("--unknown_label", type=int, default=255)
    parser.add_argument("--free_label", type=int, default=17)
    parser.add_argument("--use_free_votes", action="store_true")
    parser.add_argument("--num_classes", type=int, default=20)
    parser.add_argument("--save_semantic_votes", action="store_true")

    parser.add_argument("--audit_only", action="store_true")
    parser.add_argument("--export_ply", action="store_true")
    parser.add_argument("--export_bev", action="store_true")
    parser.add_argument("--bev_pixel_size", type=float, default=None)
    parser.add_argument("--run_synthetic_tests", action="store_true")
    return parser.parse_args()


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def resolve_device(value: str) -> str:
    if value == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if value == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested --device cuda but CUDA is not available.")
    return value


def default_info_file(dataset_path: str, eval_mode: str) -> str:
    candidates = [
        os.path.join(dataset_path, f"nuscenes_interp_12Hz_infos_{eval_mode}.pkl"),
        os.path.join(dataset_path, f"world-nuscenes_infos_{eval_mode}.pkl"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return candidates[0]


def load_cfg(info_file: str) -> Dict:
    if not os.path.exists(info_file):
        raise FileNotFoundError(f"Info file does not exist: {info_file}")
    LOGGER.info("Loading info file: %s", info_file)
    with open(info_file, "rb") as f:
        return pickle.load(f)


def get_scene_tokens(cfg: Dict) -> List[Sequence[str]]:
    if "scene_tokens" in cfg:
        return cfg["scene_tokens"]
    infos = cfg.get("infos", [])
    if len(infos) == 0:
        raise ValueError("Info file contains no 'scene_tokens' and no 'infos'.")
    return [[item["token"] for item in infos if "token" in item]]


def select_scene_indices(args: argparse.Namespace, scene_count: int) -> List[int]:
    if args.scene_index is not None:
        if args.scene_index < 0 or args.scene_index >= scene_count:
            raise IndexError(f"scene_index={args.scene_index} out of range 0..{scene_count - 1}")
        return [args.scene_index]
    end = min(args.scene_start + args.num_scenes, scene_count)
    return list(range(args.scene_start, end))


def resolve_occ_base_path(args: argparse.Namespace) -> str:
    if args.occ_base_path is not None:
        return args.occ_base_path
    return os.path.join(args.dataset_path, "gts", args.eval_mode)


def resolve_occ_path(occ_base_path: str, eval_mode: str, token: str, npz_name: str) -> Optional[str]:
    candidates = [
        os.path.join(occ_base_path, token, npz_name),
        os.path.join(occ_base_path, eval_mode, token, npz_name),
        os.path.join(occ_base_path, token, "labels.npz"),
        os.path.join(occ_base_path, eval_mode, token, "labels.npz"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    nested = sorted(glob.glob(os.path.join(occ_base_path, "*", token, npz_name)))
    if nested:
        return nested[0]
    nested_labels = sorted(glob.glob(os.path.join(occ_base_path, "*", token, "labels.npz")))
    if nested_labels:
        return nested_labels[0]
    return None


def build_scene_frames(
    scene_index: int,
    tokens: Sequence[str],
    info_by_token: Dict[str, Dict],
    args: argparse.Namespace,
    occ_base_path: str,
) -> List[FrameRecord]:
    selected_tokens = [token for token in tokens[:: args.frame_stride] if token in info_by_token]
    if args.max_frames is not None:
        selected_tokens = selected_tokens[: args.max_frames]

    frames: List[FrameRecord] = []
    missing_paths: List[str] = []
    for token in selected_tokens:
        occ_path = resolve_occ_path(occ_base_path, args.eval_mode, token, args.occ_npz_name)
        if occ_path is None:
            missing_paths.append(token)
            continue
        frames.append(
            build_frame_record(
                scene_index=scene_index,
                token=token,
                item=info_by_token[token],
                occ_path=occ_path,
                occ_frame=args.occ_frame,
            )
        )

    if missing_paths and not args.skip_missing_occ:
        preview = ", ".join(missing_paths[:5])
        raise FileNotFoundError(f"Missing OCC files for {len(missing_paths)} tokens, first tokens: {preview}")
    if len(frames) == 0:
        raise ValueError(f"No valid frames found for scene {scene_index}")
    return frames


def audit_first_frame(frame: FrameRecord, occ_key: str, mask_key: Optional[str]) -> Dict:
    with np.load(frame.occ_path) as data:
        keys = list(data.keys())
    occ = load_npz_array(frame.occ_path, occ_key)
    audit = {
        "first_token": frame.token,
        "first_occ_path": frame.occ_path,
        "npz_keys": keys,
        "occ_shape": list(occ.shape),
        "occ_dtype": str(occ.dtype),
        "occ_min": int(np.min(occ)),
        "occ_max": int(np.max(occ)),
    }
    if mask_key is not None:
        mask = load_npz_array(frame.occ_path, mask_key)
        audit["mask_key"] = mask_key
        audit["mask_shape"] = list(mask.shape)
        audit["mask_dtype"] = str(mask.dtype)
        audit["mask_true_ratio"] = float(np.mean(mask.astype(bool)))
    return audit


def current_git_commit() -> Optional[str]:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def build_metadata(
    args: argparse.Namespace,
    scene_index: int,
    frames: Sequence[FrameRecord],
    geometry: OccGeometry,
    config: FusionConfig,
    global_origin: np.ndarray,
    global_shape: Tuple[int, int, int],
    world_bounds: Tuple[np.ndarray, np.ndarray],
    audit: Dict,
) -> Dict:
    return {
        "method": "world_grid_backward_occ_fusion",
        "created_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "git_commit": current_git_commit(),
        "scene_index": scene_index,
        "frame_count": len(frames),
        "first_token": frames[0].token,
        "last_token": frames[-1].token,
        "occ_key": args.occ_key,
        "mask_key": args.mask_key,
        "occ_geometry": {
            "shape": list(geometry.shape),
            "origin": list(geometry.origin),
            "resolution": list(geometry.resolution),
            "frame": geometry.frame,
        },
        "fusion": {
            "fine_res": config.fine_res,
            "tile_size": list(config.tile_size),
            "frame_chunk": config.frame_chunk,
            "max_cells_per_batch": config.max_cells_per_batch,
            "min_valid_votes": config.min_valid_votes,
            "min_valid_vote_ratio": config.min_valid_vote_ratio,
            "occ_threshold": config.occ_threshold,
            "static_classes": list(config.static_classes),
            "ignore_classes": list(config.ignore_classes),
            "unknown_label": config.unknown_label,
            "free_label": config.free_label,
            "use_free_votes": config.use_free_votes,
            "device": config.device,
        },
        "roi": {
            "mode": (
                "manual_world_bounds"
                if args.world_bounds is not None
                else "sequence_ego_union"
                if args.sequence_roi_half_extent_xy is not None
                else "occ_frame_union"
            ),
            "sequence_roi_half_extent_xy": args.sequence_roi_half_extent_xy,
            "sequence_roi_z_bounds": args.sequence_roi_z_bounds,
        },
        "world_grid": {
            "origin": global_origin.tolist(),
            "shape": list(global_shape),
            "bounds_min": world_bounds[0].tolist(),
            "bounds_max": world_bounds[1].tolist(),
        },
        "audit": audit,
    }


def scene_output_dir(save_dir: str, scene_index: int, single_scene: bool) -> str:
    if single_scene:
        return save_dir
    return os.path.join(save_dir, f"scene_{scene_index:06d}")


def process_scene(
    scene_index: int,
    tokens: Sequence[str],
    info_by_token: Dict[str, Dict],
    args: argparse.Namespace,
    geometry: OccGeometry,
    config: FusionConfig,
    occ_base_path: str,
    single_scene: bool,
) -> None:
    frames = build_scene_frames(scene_index, tokens, info_by_token, args, occ_base_path)
    audit = audit_first_frame(frames[0], args.occ_key, args.mask_key)
    LOGGER.info("Scene %06d uses %d frames. First OCC: %s", scene_index, len(frames), frames[0].occ_path)
    LOGGER.info("First OCC shape=%s dtype=%s min=%s max=%s", audit["occ_shape"], audit["occ_dtype"], audit["occ_min"], audit["occ_max"])

    if args.world_bounds is not None and args.sequence_roi_half_extent_xy is not None:
        raise ValueError("--world_bounds and --sequence_roi_half_extent_xy are mutually exclusive.")
    if args.world_bounds is None and args.sequence_roi_half_extent_xy is None:
        bounds = compute_world_bounds(frames, geometry)
    elif args.sequence_roi_half_extent_xy is not None:
        if args.sequence_roi_z_bounds is None:
            z_min = float(geometry.origin[2])
            z_max = z_min + float(geometry.shape[2]) * float(geometry.resolution[2])
            z_bounds = (z_min, z_max)
        else:
            z_bounds = tuple(float(value) for value in args.sequence_roi_z_bounds)
        bounds = compute_sequence_ego_bounds(frames, float(args.sequence_roi_half_extent_xy), z_bounds)
    else:
        values = np.asarray(args.world_bounds, dtype=np.float64)
        bounds = values[:3], values[3:]
    global_origin, global_shape = make_global_grid(bounds[0], bounds[1], config.fine_res)

    output_dir = scene_output_dir(args.save_dir, scene_index, single_scene)
    tiles_dir = os.path.join(output_dir, "tiles")
    metadata = build_metadata(args, scene_index, frames, geometry, config, global_origin, global_shape, bounds, audit)
    metadata["world_grid"]["ego_margin_audit"] = audit_ego_xy_margins(frames, bounds)
    write_metadata(os.path.join(output_dir, "metadata.json"), metadata)

    if args.audit_only:
        LOGGER.info("Audit-only mode wrote metadata to %s", output_dir)
        return

    tile_paths: List[str] = []
    total_kept = 0
    tiles = list(enumerate_tiles(global_origin, global_shape, config.fine_res, config.tile_size))
    frame_batches = build_frame_batches(frames, geometry, config, args.occ_key, args.mask_key)
    if not args.skip_existing:
        shutil.rmtree(tiles_dir, ignore_errors=True)
    for tile in tqdm(tiles, desc=f"Scene {scene_index:06d} tiles", dynamic_ncols=True):
        tile_path = os.path.join(tiles_dir, f"{tile.name}.npz")
        if args.skip_existing and os.path.exists(tile_path):
            tile_paths.append(tile_path)
            with np.load(tile_path) as data:
                total_kept += int(data["grid_xyz"].shape[0])
            continue
        sparse_tile = fuse_tile_with_batches(tile, frame_batches, geometry, config)
        save_sparse_tile(tile_path, sparse_tile)
        total_kept += int(sparse_tile["grid_xyz"].shape[0])
        tile_paths.append(tile_path)

    metadata["tile_count"] = len(tile_paths)
    metadata["kept_voxel_count"] = total_kept
    if args.export_ply:
        ply_path = os.path.join(output_dir, "refined_static_points.ply")
        metadata["ply_point_count"] = export_sparse_ply(tile_paths, ply_path, global_origin, config.fine_res)
        metadata["ply_path"] = ply_path
    if args.export_bev:
        bev_path = os.path.join(output_dir, f"refined_static_bev_{config.fine_res:g}m.png")
        bev_pixel_size = args.bev_pixel_size or max(config.fine_res, 0.1)
        metadata["bev_point_count"] = export_bev_png(
            tile_paths=tile_paths,
            output_path=bev_path,
            global_origin=global_origin,
            global_shape=global_shape,
            fine_res=config.fine_res,
            pixel_size=bev_pixel_size,
        )
        metadata["bev_path"] = bev_path
        metadata["bev_pixel_size"] = bev_pixel_size
    write_metadata(os.path.join(output_dir, "metadata.json"), metadata)
    LOGGER.info("Scene %06d done: kept_voxel_count=%d output=%s", scene_index, total_kept, output_dir)


def main() -> None:
    configure_logging()
    args = parse_args()
    if args.run_synthetic_tests:
        run_synthetic_checks()
        LOGGER.info("Synthetic checks passed.")
        return

    device = resolve_device(args.device)
    geometry = OccGeometry(
        shape=tuple(args.coarse_shape),
        origin=tuple(args.coarse_origin),
        resolution=tuple(args.coarse_res),
        frame=args.occ_frame,
    )
    config = FusionConfig(
        fine_res=args.fine_res,
        tile_size=tuple(args.tile_size),
        frame_chunk=args.frame_chunk,
        max_cells_per_batch=args.max_cells_per_batch,
        min_valid_votes=args.min_valid_votes,
        min_valid_vote_ratio=args.min_valid_vote_ratio,
        occ_threshold=args.occ_threshold,
        static_classes=parse_int_list(args.static_classes),
        ignore_classes=parse_int_list(args.ignore_classes),
        unknown_label=args.unknown_label,
        free_label=args.free_label,
        use_free_votes=args.use_free_votes,
        num_classes=args.num_classes,
        device=device,
        save_semantic_votes=args.save_semantic_votes,
    )

    info_file = args.info_file or default_info_file(args.dataset_path, args.eval_mode)
    cfg = load_cfg(info_file)
    scene_tokens = get_scene_tokens(cfg)
    info_by_token = {item["token"]: item for item in cfg.get("infos", []) if "token" in item}
    if not info_by_token:
        raise ValueError("Info file does not contain token-indexed 'infos'.")
    scene_indices = select_scene_indices(args, len(scene_tokens))
    occ_base_path = resolve_occ_base_path(args)
    LOGGER.info("OCC base path: %s", occ_base_path)
    LOGGER.info("Selected scenes: %s", scene_indices)

    single_scene = len(scene_indices) == 1
    for scene_index in scene_indices:
        process_scene(
            scene_index=scene_index,
            tokens=scene_tokens[scene_index],
            info_by_token=info_by_token,
            args=args,
            geometry=geometry,
            config=config,
            occ_base_path=occ_base_path,
            single_scene=single_scene,
        )


if __name__ == "__main__":
    main()
