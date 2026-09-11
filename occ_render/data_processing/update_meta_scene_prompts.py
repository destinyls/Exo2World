"""Create scene-focused prompt metadata without overwriting existing meta files."""

from __future__ import annotations

import argparse
import json
import os
import pickle
import re
from pathlib import Path

from driving_prompt_utils import (
    OCC_CLASS_NAMES,
    STATIC_LAYOUT_CLASS_IDS,
    SceneDriveSummary,
    ScenePromptSummary,
    build_info_lookup,
    summarize_scene_drive_metadata,
    summarize_scene_semantics,
)


DYNAMIC_FRAGMENT_PATTERNS = (
    r"\bped(?:s)?\b",
    r"\bpedestrian(?:s)?\b",
    r"\bperson\b|\bpeople\b|\bworker(?:s)?\b|\bjaywalker(?:s)?\b",
    r"\bcar(?:s)?\b|\btaxi(?:s)?\b|\bvan(?:s)?\b|\bvehicle(?:s)?\b",
    r"\btruck(?:s)?\b|\bbus(?:es)?\b|\btrailer(?:s)?\b",
    r"\bmotorcycle(?:s)?\b|\bbicycle(?:s)?\b|\bbike(?:s)?\b|\bscooter(?:s)?\b",
    r"\bdog(?:s)?\b|\bpet(?:s)?\b",
    r"\bovertak\w*\b|\bparked\b|\bwaiting vehicle\b|\bmoving\b",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Write a new meta file with scene/time/weather prompts."
    )
    parser.add_argument("--dataset_path", type=str, default="data")
    parser.add_argument("--eval_mode", type=str, default="train")
    parser.add_argument("--occ_render_folder", type=str, default="gt_occ_conditions")
    parser.add_argument("--meta_path", type=str, required=True)
    parser.add_argument("--output_meta", type=str, default=None)
    parser.add_argument("--prompt_prefix", type=str, default="")
    parser.add_argument("--prompt_suffix", type=str, default="")
    parser.add_argument("--prompt_max_semantic_frames", type=int, default=4)
    parser.add_argument("--prompt_min_class_pixels", type=int, default=200)
    parser.add_argument("--semantic_repeat", type=int, default=6)
    parser.add_argument("--max_layout_items", type=int, default=5)
    parser.add_argument("--num_scenes", type=int, default=None)
    parser.add_argument("--allow_overwrite", action="store_true")
    parser.add_argument(
        "--include_lighting",
        action="store_true",
        help="Include an explicit lighting phrase in the opening sentence.",
    )
    return parser.parse_args()


def _default_output_meta(meta_path: str) -> str:
    path = Path(meta_path)
    return str(path.with_name(f"{path.stem}_scene_prompt{path.suffix}"))


def _join_phrases(items: list[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def _infer_lighting(drive_summary: SceneDriveSummary | None) -> str:
    if drive_summary is None:
        return "natural daylight"
    text = (drive_summary.description or "").lower()
    weather = (drive_summary.weather or "").lower()
    if drive_summary.time_of_day == "nighttime" or "night" in text:
        return "nighttime artificial street lighting"
    if "low-visibility" in weather:
        return "muted low-visibility lighting"
    if "rainy" in weather or "wet road" in weather:
        return "wet reflective daylight"
    if "overcast" in weather or any(word in text for word in ("overcast", "cloudy")):
        return "soft diffuse daylight"
    if "clear" in weather or any(word in text for word in ("sunny", "clear sky", "clear weather")):
        return "clear natural daylight"
    return "natural daylight"


def _intro_sentence(drive_summary: SceneDriveSummary | None, include_lighting: bool) -> str:
    time_text = drive_summary.time_of_day if drive_summary and drive_summary.time_of_day else "daytime"
    weather_clause = (
        f" {drive_summary.weather}"
        if drive_summary and drive_summary.weather
        else " under natural outdoor conditions"
    )
    prompt = f"A realistic six-camera surround-view driving video during {time_text}{weather_clause}"
    if include_lighting:
        prompt += f", with {_infer_lighting(drive_summary)}"
    return prompt + "."


def _is_dynamic_fragment(fragment: str) -> bool:
    text = fragment.lower()
    if any(term in text for term in ("pedestrian crossing", "ped crossing", "crosswalk")):
        return False
    return any(re.search(pattern, text) for pattern in DYNAMIC_FRAGMENT_PATTERNS)


def _static_context_from_fragment(fragment: str) -> str:
    text = fragment.lower()
    if any(term in text for term in ("intersection", "junction", "cross intersection")):
        return "an intersection"
    if any(term in text for term in ("pedestrian crossing", "ped crossing", "crosswalk")):
        return "a pedestrian crossing"
    if "parking lot" in text:
        return "a parking lot area"
    if "construction" in text or "roadwork" in text:
        return "a construction zone"
    if "dead end" in text:
        return "a dead-end street"
    if "bridge" in text:
        return "a bridge area"
    if "tunnel" in text:
        return "a tunnel area"
    return ""


def _normalize_static_fragment(fragment: str) -> str:
    text = fragment.strip(" .")
    if not text:
        return ""
    lower = text.lower()
    if lower in {
        "rainy",
        "wet road",
        "wet roads",
        "overcast",
        "cloudy",
        "night",
        "daytime",
        "avoidance maneuver",
        "overtake",
    }:
        return ""
    if "traffic density" in lower:
        return ""
    if "lighting" in lower or "light" in lower or "dark" in lower:
        return ""
    if lower.startswith("maneuver ") or lower.startswith("overtake "):
        return ""
    if lower in {"random scene"}:
        return "an urban road scene"
    context = _static_context_from_fragment(text)
    if context:
        return context
    if lower in {"turn left", "turn right"}:
        return "a road turn"
    if lower.startswith("stop for ped crossing"):
        return "a pedestrian crossing"
    return text[:1].lower() + text[1:]


def _scene_context_sentence(description: str | None, max_fragments: int = 4) -> str | None:
    if not description:
        return None
    fragments: list[str] = []
    for raw_fragment in re.split(r"[,;]", description):
        fragment = (
            _static_context_from_fragment(raw_fragment)
            if _is_dynamic_fragment(raw_fragment)
            else _normalize_static_fragment(raw_fragment)
        )
        if fragment:
            fragments.append(fragment)
    fragments = list(dict.fromkeys(fragments))
    if not fragments:
        return None
    return f"The scene context includes {_join_phrases(fragments[:max_fragments])}."


def _ego_sentence(drive_summary: SceneDriveSummary | None) -> str | None:
    if drive_summary is None:
        return None
    clauses: list[str] = []
    if drive_summary.ego_state:
        clauses.append(drive_summary.ego_state)
    if drive_summary.turn_action:
        clauses.append(drive_summary.turn_action)
    if not clauses:
        return None
    motion = clauses[0]
    if len(clauses) > 1:
        motion = clauses[0] + " while " + " and ".join(clauses[1:])
    context = f" {drive_summary.road_context}" if drive_summary.road_context else ""
    return f"The ego vehicle is {motion}{context}."


def _static_layout_names(
    summary: ScenePromptSummary | None,
    min_class_pixels: int,
    max_items: int,
) -> list[str]:
    if summary is None:
        return []
    selected = [
        (class_id, count)
        for class_id, count in summary.class_counts.items()
        if class_id in STATIC_LAYOUT_CLASS_IDS and count >= min_class_pixels
    ]
    selected.sort(key=lambda item: item[1], reverse=True)
    return [OCC_CLASS_NAMES[class_id] for class_id, _ in selected[:max_items]]


def build_scene_only_prompt(
    semantic_summary: ScenePromptSummary | None,
    drive_summary: SceneDriveSummary | None,
    min_class_pixels: int,
    max_layout_items: int,
    prompt_prefix: str = "",
    prompt_suffix: str = "",
    include_lighting: bool = False,
) -> str:
    parts = [_intro_sentence(drive_summary, include_lighting=include_lighting)]
    context_sentence = _scene_context_sentence(drive_summary.description if drive_summary else None)
    if context_sentence:
        parts.append(context_sentence)
    ego_sentence = _ego_sentence(drive_summary)
    if ego_sentence:
        parts.append(ego_sentence)
    layout_names = _static_layout_names(
        semantic_summary,
        min_class_pixels=min_class_pixels,
        max_items=max_layout_items,
    )
    if layout_names:
        parts.append(f"The static road layout includes {_join_phrases(layout_names)}.")
    parts.append(
        "The video should preserve coherent road geometry, realistic pavement and "
        "background texture, and no text overlays."
    )
    prompt = " ".join(parts)
    prompt = " ".join(item.strip() for item in [prompt_prefix, prompt, prompt_suffix] if item.strip())
    return " ".join(prompt.split())


def _load_inputs(args: argparse.Namespace) -> tuple[dict, list[dict]]:
    cfg_path = os.path.join(args.dataset_path, f"nuscenes_interp_12Hz_infos_{args.eval_mode}.pkl")
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"Cannot find cfg file: {cfg_path}")
    if not os.path.exists(args.meta_path):
        raise FileNotFoundError(f"Cannot find meta file: {args.meta_path}")
    with open(cfg_path, "rb") as file:
        cfg = pickle.load(file)
    with open(args.meta_path, "r", encoding="utf-8") as file:
        meta = json.load(file)
    return cfg, meta


def main() -> None:
    args = parse_args()
    output_meta = args.output_meta or _default_output_meta(args.meta_path)
    if os.path.abspath(output_meta) == os.path.abspath(args.meta_path) and not args.allow_overwrite:
        raise ValueError("Refusing to overwrite meta_path. Use --output_meta with a new path.")

    cfg, meta = _load_inputs(args)
    info_by_token = build_info_lookup(cfg.get("infos"))
    limit = min(len(meta), len(cfg["scene_tokens"]))
    if args.num_scenes is not None:
        limit = min(limit, args.num_scenes)

    updated = []
    for idx, item in enumerate(meta):
        item = dict(item)
        if idx < limit:
            scene_tokens = cfg["scene_tokens"][idx]
            semantic_summary = summarize_scene_semantics(
                scene_tokens=scene_tokens,
                dataset_path=args.dataset_path,
                occ_render_folder=args.occ_render_folder,
                eval_mode=args.eval_mode,
                semantic_repeat=args.semantic_repeat,
                max_semantic_frames=args.prompt_max_semantic_frames,
            )
            drive_summary = summarize_scene_drive_metadata(
                scene_tokens=scene_tokens,
                info_by_token=info_by_token,
            )
            item["text"] = build_scene_only_prompt(
                semantic_summary=semantic_summary,
                drive_summary=drive_summary,
                min_class_pixels=args.prompt_min_class_pixels,
                max_layout_items=args.max_layout_items,
                prompt_prefix=args.prompt_prefix,
                prompt_suffix=args.prompt_suffix,
                include_lighting=args.include_lighting,
            )
        updated.append(item)

    os.makedirs(os.path.dirname(output_meta) or ".", exist_ok=True)
    with open(output_meta, "w", encoding="utf-8") as file:
        json.dump(updated, file, indent=2)

    non_empty = sum(1 for item in updated if item.get("text", "").strip())
    print(f"Loaded source metadata from {args.meta_path}")
    print(f"Saved scene-prompt metadata to {output_meta}")
    print(f"Updated scenes: {limit}; non-empty prompts: {non_empty}/{len(updated)}")
    if updated:
        print(f"Example prompt: {updated[0].get('text', '<missing>')}")


if __name__ == "__main__":
    main()
