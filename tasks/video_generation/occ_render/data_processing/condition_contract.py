"""Frozen settings used by the GT-regressed single-frame condition path."""

from __future__ import annotations

import argparse
import math

from nuscenes_api_index import DEFAULT_CAMERAS, parse_camera_names
from refine_occ005.exo2world_geometry import (
    OCC_COARSE_ORIGIN, OCC_COARSE_RES, SOURCE_IMAGE_WIDTH, SOURCE_IMAGE_HEIGHT,
    TARGET_IMAGE_WIDTH, TARGET_IMAGE_HEIGHT,
)

CONDITION_PROFILES = ("native", "training_1280")


def condition_output_size(args: argparse.Namespace) -> tuple[int, int]:
    profile = getattr(args, "condition_profile", "native")
    if profile == "native":
        return SOURCE_IMAGE_WIDTH, SOURCE_IMAGE_HEIGHT
    if profile == "training_1280":
        return TARGET_IMAGE_WIDTH, TARGET_IMAGE_HEIGHT
    raise ValueError(f"Unknown condition profile: {profile}")


def _matches(actual: object, expected: object) -> bool:
    if isinstance(expected, float):
        return isinstance(actual, (int, float)) and math.isclose(actual, expected, rel_tol=0, abs_tol=1e-9)
    return actual == expected


def validate_training_condition_settings(args: argparse.Namespace, *, kind: str) -> None:
    """Reject style/geometry drift unless the output is explicitly diagnostic."""
    condition_output_size(args)
    if args.allow_approximate_semantic_render:
        return
    common = {"fps": 10.0, "semantic_repeat": 1, "ego_pose_channel": "LIDAR_TOP", "allow_missing_cameras": False}
    semantic = {
        "semantic_render_backend": "gaussian", "gaussian_scale": 0.08,
        "gaussian_opacity": 0.90, "alpha_threshold": 0.15, "max_points": 0,
        "semantic_condition_color_order": "rgb", "occ_key": "semantics",
        "mask_key": None, "occ_frame": "ego", "num_classes": 20,
    }
    box = {
        "box_source": "nuscenes", "box_gaussian_color_mode": "semantic_frontness_strong_light",
        "box_gaussian_render_mode": "analytic", "box_gaussian_grid_resolution": 9,
        "box_gaussian_point_radius": 2, "box_gaussian_alpha_scale": 0.72,
        "box_gaussian_box_frame": "lidar", "box_gaussian_box_size_order": "wlh",
        "box_gaussian_yaw_offset_deg": 0.0, "box_gaussian_front_axis_sign": 1,
        "box_gaussian_draw_boxes": False, "min_depth": 0.51, "max_depth": 120.0,
    }
    if kind not in ("semantic", "box"):
        raise ValueError(f"Unknown condition kind: {kind}")
    expected = common | (semantic if kind == "semantic" else box)
    violations = [
        f"{name} must be {value!r} (got {getattr(args, name, None)!r})"
        for name, value in expected.items()
        if not hasattr(args, name) or not _matches(getattr(args, name), value)
    ]
    if parse_camera_names(args.camera_names) != DEFAULT_CAMERAS:
        violations.append(f"camera_names must be {','.join(DEFAULT_CAMERAS)}")
    if kind == "semantic":
        for name, value in (("coarse_origin", OCC_COARSE_ORIGIN), ("coarse_res", OCC_COARSE_RES)):
            actual = tuple(getattr(args, name))
            if len(actual) != len(value) or not all(_matches(a, b) for a, b in zip(actual, value)):
                violations.append(f"{name} must be {value!r}")
        for name in ("static_classes", "ignore_classes"):
            actual = {int(v.strip()) for v in getattr(args, name).split(",") if v.strip()}
            value = set() if name == "static_classes" else {0, 17, 255}
            if actual != value:
                violations.append(f"{name} must contain exactly {sorted(value)}")
    if violations:
        raise ValueError(
            "Condition settings differ from the GT-regressed training-compatible profile: "
            + "; ".join(violations)
            + ". Use --allow_approximate_semantic_render only for diagnostic outputs."
        )
