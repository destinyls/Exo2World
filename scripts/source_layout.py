"""Task-owned source locations and the finite set of legacy execution aliases."""

from __future__ import annotations

import os
from pathlib import Path

LEGACY_PATHS = {
    "occ_render": "tasks/video_generation/occ_render",
    "occ_rasterizer": "tasks/video_generation/occ_rasterizer",
    "reproductions/diffusiondrive": "tasks/e2e/diffusiondrive",
    "reproductions/bevformer": "tasks/detection_3d/bevformer",
}
COMPATIBILITY_PATHS = {
    **LEGACY_PATHS,
    "tasks/planning": "tasks/e2e",
    "tasks/occupancy_prediction": "tasks/occupancy",
    "models/VideoGeneration": "tasks/video_generation/occ_render",
    "models/DiffusionDrive": "tasks/e2e/diffusiondrive",
    "models/BEVFormer": "tasks/detection_3d/bevformer",
    "tasks/video_generation/occ_render/occ_rasterizer": "tasks/video_generation/occ_rasterizer",
}

# These private-source aliases are preserved locally, not added to public exports.
LOCAL_COMPATIBILITY_PATHS = {
    f"reproductions/momad/{name}": f"tasks/e2e/momad/{name}"
    for name in ("upstream", "adapted", "patches")
}


def canonical_path(relative: str) -> str:
    # A historical module path may itself contain the nested renderer alias.
    aliases = sorted((COMPATIBILITY_PATHS | LOCAL_COMPATIBILITY_PATHS).items(),
                     key=lambda item: -len(item[0]))
    for _ in range(len(aliases) + 1):
        for old, new in aliases:
            if relative == old or relative.startswith(old + "/"):
                relative = new + relative[len(old):]
                break
        else:
            return relative
    raise ValueError(f"Cyclic source alias: {relative}")


def legacy_path(relative: str) -> str:
    relative = canonical_path(relative)
    for old, new in sorted(LEGACY_PATHS.items(), key=lambda item: -len(item[1])):
        if relative == new or relative.startswith(new + "/"):
            return old + relative[len(new):]
    return relative


def is_compatibility_link(path: Path, root: Path) -> bool:
    relative = path.relative_to(root).as_posix()
    target = COMPATIBILITY_PATHS.get(relative)
    if target is None or not path.is_symlink():
        return False
    expected = root / target
    return (
        os.readlink(path) == os.path.relpath(expected, path.parent)
        and expected.is_dir()
        and not expected.is_symlink()
        and expected.resolve().is_relative_to(root.resolve())
        and path.resolve() == expected.resolve()
    )


def create_compatibility_links(root: Path) -> None:
    """Only for a new source export; never replace an existing path."""
    for relative, target in COMPATIBILITY_PATHS.items():
        path = root / relative
        destination = root / target
        if not destination.is_dir() or destination.is_symlink():
            raise ValueError(f"Missing canonical model directory: {target}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to(os.path.relpath(destination, path.parent), target_is_directory=True)
