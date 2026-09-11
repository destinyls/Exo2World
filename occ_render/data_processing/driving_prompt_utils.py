"""Prompt helpers for nuScenes driving-video training metadata."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from math import atan2, pi, sqrt
from typing import Iterable

import numpy as np


OCC_CLASS_NAMES: dict[int, str] = {
    1: "barriers",
    2: "bicycles",
    3: "buses",
    4: "cars",
    5: "construction vehicles",
    6: "motorcycles",
    7: "pedestrians",
    8: "traffic cones",
    9: "trailers",
    10: "trucks",
    11: "drivable road surface",
    12: "flat road area",
    13: "sidewalks",
    14: "terrain",
    15: "buildings and manmade structures",
    16: "vegetation",
}

DYNAMIC_CLASS_IDS = {2, 3, 4, 5, 6, 7, 9, 10}
STATIC_LAYOUT_CLASS_IDS = {1, 8, 11, 12, 13, 14, 15, 16}

GENERIC_DRIVING_PROMPT = (
    "A realistic multi-view driving video captured by surround cameras during "
    "daytime. The ego vehicle moves smoothly at a moderate speed. The video has "
    "temporally consistent camera views, realistic road texture, and no text overlays."
)


@dataclass(frozen=True)
class ScenePromptSummary:
    """Compact class summary used to build a scene-level prompt."""

    class_counts: dict[int, int]
    source_tokens: int


@dataclass(frozen=True)
class SceneDriveSummary:
    """Scene-level metadata inferred from nuScenes info records."""

    time_of_day: str | None = None
    weather: str | None = None
    description: str | None = None
    ego_state: str | None = None
    turn_action: str | None = None
    road_context: str | None = None


def _join_phrases(items: list[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def _load_semantic_counts(semantic_path: str) -> dict[int, int]:
    semantic = np.load(semantic_path)["arr_0"]
    labels = semantic.reshape(-1)
    labels = labels[(labels > 0) & (labels < 20)]
    if labels.size == 0:
        return {}

    counts = np.bincount(labels.astype(np.int64), minlength=20)
    return {class_id: int(count) for class_id, count in enumerate(counts) if count > 0}


def build_info_lookup(infos: Iterable[dict] | None) -> dict[str, dict]:
    """Build a sample-token lookup from nuScenes-style info records."""

    if infos is None:
        return {}
    lookup: dict[str, dict] = {}
    for info in infos:
        token = info.get("token")
        if isinstance(token, str):
            lookup[token] = info
    return lookup


def _resolve_info(token: str, info_by_token: dict[str, dict]) -> dict | None:
    if token in info_by_token:
        return info_by_token[token]

    # Interpolated tokens are sometimes stored as `<32-hex-token><suffix>`.
    if len(token) > 32 and token[:32] in info_by_token:
        return info_by_token[token[:32]]
    return None


def _scene_infos(scene_tokens: Iterable[str], info_by_token: dict[str, dict] | None) -> list[dict]:
    if not info_by_token:
        return []
    infos: list[dict] = []
    for token in scene_tokens:
        info = _resolve_info(str(token), info_by_token)
        if info is not None:
            infos.append(info)
    return infos


def _parse_time_record(info: dict | None) -> datetime | None:
    if not info:
        return None

    time_text = info.get("timeofday")
    if isinstance(time_text, str):
        for fmt in ("%Y-%m-%d-%H-%M-%S%z", "%Y-%m-%d %H:%M:%S%z"):
            try:
                return datetime.strptime(time_text, fmt)
            except ValueError:
                continue

    timestamp = info.get("timestamp")
    if isinstance(timestamp, (int, float)):
        return datetime.fromtimestamp(float(timestamp) / 1e6, tz=timezone.utc)
    return None


def _classify_time_of_day(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    return "daytime" if 6 <= dt.hour < 18 else "nighttime"


def _clean_description(description: object, max_chars: int = 160) -> str | None:
    if not isinstance(description, str):
        return None
    text = " ".join(description.replace("\n", " ").split())
    if not text:
        return None
    text = text[:max_chars].rstrip(" ,.;")
    return text


def _yaw_from_quaternion(rotation: object) -> float | None:
    if not isinstance(rotation, (list, tuple)) or len(rotation) != 4:
        return None
    w, x, y, z = [float(item) for item in rotation]
    return atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _wrap_angle(angle: float) -> float:
    while angle > pi:
        angle -= 2.0 * pi
    while angle < -pi:
        angle += 2.0 * pi
    return angle


def _speed_stats(infos: list[dict]) -> tuple[float | None, float | None]:
    speeds: list[float] = []
    for prev, cur in zip(infos[:-1], infos[1:]):
        prev_xyz = prev.get("ego2global_translation")
        cur_xyz = cur.get("ego2global_translation")
        prev_ts = prev.get("timestamp")
        cur_ts = cur.get("timestamp")
        if not (
            isinstance(prev_xyz, (list, tuple))
            and isinstance(cur_xyz, (list, tuple))
            and len(prev_xyz) >= 2
            and len(cur_xyz) >= 2
            and isinstance(prev_ts, (int, float))
            and isinstance(cur_ts, (int, float))
        ):
            continue
        dt = (float(cur_ts) - float(prev_ts)) / 1e6
        if dt <= 1e-3:
            continue
        dx = float(cur_xyz[0]) - float(prev_xyz[0])
        dy = float(cur_xyz[1]) - float(prev_xyz[1])
        speeds.append(sqrt(dx * dx + dy * dy) / dt)

    if not speeds:
        return None, None
    return float(np.mean(speeds)), float(np.median(speeds))


def _classify_speed(mean_speed: float | None) -> tuple[str | None, str | None]:
    if mean_speed is None:
        return None, None
    if mean_speed < 0.2:
        return "stationary", None
    if mean_speed < 2.0:
        return "moving slowly", None
    if mean_speed < 6.0:
        return "driving at a moderate speed", None
    return "driving at a relatively high speed", None


def _description_turn_action(description: str | None) -> str | None:
    if not description:
        return None
    text = description.lower()
    left = bool(re.search(r"\bturn(?:ing)? left\b|\bleft turn\b", text))
    right = bool(re.search(r"\bturn(?:ing)? right\b|\bright turn\b", text))
    if left and right:
        return "making multiple turns"
    if left:
        return "turning left"
    if right:
        return "turning right"
    if "overtake" in text:
        return "overtaking"
    return None


def _pose_turn_action(infos: list[dict]) -> str | None:
    yaws = [
        yaw
        for yaw in (_yaw_from_quaternion(info.get("ego2global_rotation")) for info in infos)
        if yaw is not None
    ]
    if len(yaws) < 2:
        return None
    delta = _wrap_angle(yaws[-1] - yaws[0])
    if delta > 0.25:
        return "turning left"
    if delta < -0.25:
        return "turning right"
    return "going straight"


def _infer_road_context(description: str | None) -> str | None:
    if not description:
        return None
    text = description.lower()
    if any(word in text for word in ("intersection", "junction", "cross intersection")):
        return "at an intersection"
    if any(word in text for word in ("ped crossing", "crosswalk", "pedestrian crossing")):
        return "near a pedestrian crossing"
    if "turn left" in text or "turn right" in text:
        return "near a turn"
    return "on a regular road segment"


def _infer_weather(description: str | None) -> str | None:
    if not description:
        return None
    text = description.lower()
    if any(word in text for word in ("rain", "rainy", "drizzle", "wet road", "wet roads")):
        return "with rainy weather or wet road conditions"
    if any(word in text for word in ("overcast", "cloudy")):
        return "with overcast weather"
    if any(word in text for word in ("fog", "foggy", "haze", "hazy")):
        return "with low-visibility weather"
    if any(word in text for word in ("sunny", "clear weather", "clear sky")):
        return "with clear weather"
    return None


def _normalize_description_fragment(fragment: str) -> str:
    text = fragment.strip(" .")
    if not text:
        return ""
    lower = text.lower()
    replacements = {
        "intersection": "an intersection",
        "ped crossing": "a pedestrian crossing",
        "peds crossing": "pedestrians crossing",
        "rainy": "",
        "wet road": "",
        "wet roads": "",
        "overcast": "",
        "cloudy": "",
        "turn left": "a left turn",
        "turn right": "a right turn",
        "overtake": "overtaking",
    }
    for src, dst in replacements.items():
        if lower == src:
            return dst
    if lower.startswith("maneuver "):
        return "maneuvering " + text[len("maneuver ") :]
    if lower.startswith("overtake "):
        return "overtaking " + text[len("overtake ") :]
    if lower.startswith("stop for ped crossing"):
        return "stopping for a pedestrian crossing"
    return text[:1].lower() + text[1:]


def _scene_description_sentence(description: str | None, max_fragments: int = 4) -> str | None:
    if not description:
        return None
    fragments = [
        _normalize_description_fragment(fragment)
        for fragment in re.split(r"[,;]", description)
    ]
    fragments = [fragment for fragment in fragments if fragment]
    if not fragments:
        return None
    return f"The scene involves {_join_phrases(fragments[:max_fragments])}."


def _intro_sentence(
    drive_summary: SceneDriveSummary | None,
    camera_count: int | None = None,
) -> str:
    time_text = drive_summary.time_of_day if drive_summary and drive_summary.time_of_day else "daytime"
    weather_clause = (
        f" {drive_summary.weather}"
        if drive_summary and drive_summary.weather
        else " under natural outdoor conditions"
    )
    if camera_count is None:
        view_text = "multi-view"
    else:
        if camera_count <= 0:
            raise ValueError(f"camera_count must be positive, got {camera_count}")
        count_words = {1: "single", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}
        view_text = f"{count_words.get(camera_count, str(camera_count))}-camera surround-view"
    return f"A realistic {view_text} driving video during {time_text}{weather_clause}."


def _ego_motion_sentence(drive_summary: SceneDriveSummary | None) -> str | None:
    if not drive_summary:
        return None

    clauses: list[str] = []
    if drive_summary.ego_state:
        clauses.append(drive_summary.ego_state)

    turn_action = drive_summary.turn_action
    if turn_action:
        if turn_action == "going straight":
            if drive_summary.ego_state and drive_summary.ego_state != "stationary":
                clauses.append("going straight")
        else:
            clauses.append(turn_action)

    if not clauses:
        return None

    motion = clauses[0]
    if len(clauses) > 1:
        motion = clauses[0] + " while " + " and ".join(clauses[1:])

    context = f" {drive_summary.road_context}" if drive_summary.road_context else ""
    return f"The ego vehicle is {motion}{context}."


def summarize_scene_drive_metadata(
    scene_tokens: Iterable[str],
    info_by_token: dict[str, dict] | None = None,
) -> SceneDriveSummary:
    """Infer prompt-relevant scene metadata without using location."""

    infos = _scene_infos(scene_tokens, info_by_token)
    first_info = infos[0] if infos else None
    description = _clean_description(first_info.get("description") if first_info else None)
    mean_speed, _ = _speed_stats(infos)
    ego_state, _ = _classify_speed(mean_speed)

    return SceneDriveSummary(
        time_of_day=_classify_time_of_day(_parse_time_record(first_info)),
        weather=_infer_weather(description),
        description=description,
        ego_state=ego_state,
        turn_action=_description_turn_action(description) or _pose_turn_action(infos),
        road_context=_infer_road_context(description),
    )


def summarize_scene_semantics(
    scene_tokens: Iterable[str],
    dataset_path: str,
    occ_render_folder: str,
    eval_mode: str,
    semantic_repeat: int = 6,
    max_semantic_frames: int = 4,
) -> ScenePromptSummary:
    """Summarize projected semantic OCC classes for one scene."""

    class_counts: dict[int, int] = {}
    source_tokens = 0
    sampled_tokens = list(scene_tokens)[:: max(semantic_repeat, 1)]

    for token in sampled_tokens[:max(max_semantic_frames, 1)]:
        semantic_path = os.path.join(
            dataset_path,
            occ_render_folder,
            eval_mode,
            token,
            "semantic.npz",
        )
        if not os.path.exists(semantic_path):
            continue

        for class_id, count in _load_semantic_counts(semantic_path).items():
            class_counts[class_id] = class_counts.get(class_id, 0) + count
        source_tokens += 1

    return ScenePromptSummary(class_counts=class_counts, source_tokens=source_tokens)


def _select_class_names(
    class_counts: dict[int, int],
    allowed_class_ids: set[int],
    min_class_pixels: int,
    max_items: int,
) -> list[str]:
    selected = [
        (class_id, count)
        for class_id, count in class_counts.items()
        if class_id in allowed_class_ids and count >= min_class_pixels
    ]
    selected.sort(key=lambda item: item[1], reverse=True)
    return [OCC_CLASS_NAMES[class_id] for class_id, _ in selected[:max_items]]


def _traffic_density(dynamic_pixel_count: int) -> str:
    if dynamic_pixel_count <= 0:
        return "sparse"
    if dynamic_pixel_count < 100_000:
        return "light"
    if dynamic_pixel_count < 400_000:
        return "moderate"
    return "busy"


def build_driving_prompt(
    summary: ScenePromptSummary | None,
    drive_summary: SceneDriveSummary | None = None,
    mode: str = "semantic",
    min_class_pixels: int = 200,
    prompt_prefix: str = "",
    prompt_suffix: str = "",
    camera_count: int | None = None,
) -> str:
    """Build a training prompt from semantic OCC statistics."""

    if mode == "empty":
        prompt = ""
    elif mode == "generic" or summary is None or summary.source_tokens == 0:
        parts = [_intro_sentence(drive_summary, camera_count=camera_count)]
        description_sentence = _scene_description_sentence(drive_summary.description if drive_summary else None)
        if description_sentence:
            parts.append(description_sentence)
        ego_sentence = _ego_motion_sentence(drive_summary)
        if ego_sentence:
            parts.append(ego_sentence)
        parts.append(
            "The video has smooth ego motion, temporally consistent camera views, "
            "realistic road texture, and no text overlays."
        )
        prompt = " ".join(parts)
    elif mode == "semantic":
        dynamic_names = _select_class_names(
            summary.class_counts,
            DYNAMIC_CLASS_IDS,
            min_class_pixels=min_class_pixels,
            max_items=4,
        )
        layout_names = _select_class_names(
            summary.class_counts,
            STATIC_LAYOUT_CLASS_IDS,
            min_class_pixels=min_class_pixels,
            max_items=3,
        )
        dynamic_count = sum(
            count
            for class_id, count in summary.class_counts.items()
            if class_id in DYNAMIC_CLASS_IDS
        )

        parts = [_intro_sentence(drive_summary, camera_count=camera_count)]
        description_sentence = _scene_description_sentence(drive_summary.description if drive_summary else None)
        if description_sentence:
            parts.append(description_sentence)
        ego_sentence = _ego_motion_sentence(drive_summary)
        if ego_sentence:
            parts.append(ego_sentence)
        scene_items = layout_names + dynamic_names
        if scene_items:
            parts.append(f"The road scene contains {_join_phrases(scene_items)}.")
        parts.append(f"Traffic density is {_traffic_density(dynamic_count)}.")
        parts.append(
            "The video has smooth ego motion, temporally consistent camera views, "
            "realistic road texture, and no text overlays."
        )
        prompt = " ".join(parts)
    else:
        raise ValueError(f"Unsupported prompt mode: {mode}")

    prompt = " ".join(item.strip() for item in [prompt_prefix, prompt, prompt_suffix] if item.strip())
    return " ".join(prompt.split())


def build_scene_prompt(
    scene_tokens: Iterable[str],
    dataset_path: str,
    occ_render_folder: str,
    eval_mode: str,
    prompt_mode: str = "semantic",
    semantic_repeat: int = 6,
    max_semantic_frames: int = 4,
    min_class_pixels: int = 200,
    prompt_prefix: str = "",
    prompt_suffix: str = "",
    info_by_token: dict[str, dict] | None = None,
    camera_count: int | None = None,
) -> str:
    """Build one prompt for a nuScenes scene."""

    summary = None
    drive_summary = summarize_scene_drive_metadata(
        scene_tokens=scene_tokens,
        info_by_token=info_by_token,
    )
    if prompt_mode == "semantic":
        summary = summarize_scene_semantics(
            scene_tokens=scene_tokens,
            dataset_path=dataset_path,
            occ_render_folder=occ_render_folder,
            eval_mode=eval_mode,
            semantic_repeat=semantic_repeat,
            max_semantic_frames=max_semantic_frames,
        )

    return build_driving_prompt(
        summary=summary,
        drive_summary=drive_summary,
        mode=prompt_mode,
        min_class_pixels=min_class_pixels,
        prompt_prefix=prompt_prefix,
        prompt_suffix=prompt_suffix,
        camera_count=camera_count,
    )
