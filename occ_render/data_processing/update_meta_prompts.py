"""Update existing GenieDrive metadata with non-empty driving prompts."""

from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil

from driving_prompt_utils import build_info_lookup, build_scene_prompt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Update meta.json text prompts from semantic OCC statistics.")
    parser.add_argument("--dataset_path", type=str, default="data")
    parser.add_argument("--eval_mode", type=str, default="train")
    parser.add_argument("--occ_render_folder", type=str, default="gt_occ_conditions")
    parser.add_argument("--meta_path", type=str, required=True)
    parser.add_argument("--output_meta", type=str, default=None)
    parser.add_argument("--prompt_mode", type=str, default="semantic", choices=["empty", "generic", "semantic"])
    parser.add_argument("--prompt_prefix", type=str, default="")
    parser.add_argument("--prompt_suffix", type=str, default="")
    parser.add_argument("--prompt_max_semantic_frames", type=int, default=4)
    parser.add_argument("--prompt_min_class_pixels", type=int, default=200)
    parser.add_argument("--semantic_repeat", type=int, default=6)
    parser.add_argument("--num_scenes", type=int, default=None)
    parser.add_argument("--no_backup", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_meta = args.output_meta or args.meta_path

    cfg_path = os.path.join(args.dataset_path, f"nuscenes_interp_12Hz_infos_{args.eval_mode}.pkl")
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"Cannot find cfg file: {cfg_path}")
    if not os.path.exists(args.meta_path):
        raise FileNotFoundError(f"Cannot find meta file: {args.meta_path}")

    with open(cfg_path, "rb") as f:
        cfg = pickle.load(f)
    with open(args.meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    scene_tokens = cfg["scene_tokens"]
    info_by_token = build_info_lookup(cfg.get("infos"))
    limit = min(len(meta), len(scene_tokens))
    if args.num_scenes is not None:
        limit = min(limit, args.num_scenes)

    updated = []
    for idx, item in enumerate(meta):
        item = dict(item)
        if idx < limit:
            camera_names = item.get("camera_names")
            camera_count = len(camera_names) if isinstance(camera_names, list) and camera_names else None
            item["text"] = build_scene_prompt(
                scene_tokens=scene_tokens[idx],
                dataset_path=args.dataset_path,
                occ_render_folder=args.occ_render_folder,
                eval_mode=args.eval_mode,
                prompt_mode=args.prompt_mode,
                semantic_repeat=args.semantic_repeat,
                max_semantic_frames=args.prompt_max_semantic_frames,
                min_class_pixels=args.prompt_min_class_pixels,
                prompt_prefix=args.prompt_prefix,
                prompt_suffix=args.prompt_suffix,
                info_by_token=info_by_token,
                camera_count=camera_count,
            )
        updated.append(item)

    if os.path.abspath(output_meta) == os.path.abspath(args.meta_path) and not args.no_backup:
        backup_path = args.meta_path + ".before_prompt"
        shutil.copy2(args.meta_path, backup_path)
        print(f"Backed up original meta to {backup_path}")

    os.makedirs(os.path.dirname(output_meta) or ".", exist_ok=True)
    with open(output_meta, "w", encoding="utf-8") as f:
        json.dump(updated, f, indent=2)

    non_empty = sum(1 for item in updated if item.get("text", "").strip())
    print(f"Saved prompted metadata to {output_meta}")
    print(f"Prompt mode: {args.prompt_mode}; updated scenes: {limit}; non-empty prompts: {non_empty}/{len(updated)}")
    if updated:
        print(f"Example prompt: {updated[0].get('text', '<missing>')}")


if __name__ == "__main__":
    main()
