#!/usr/bin/env python3
"""Build a new source-only release without changing the workspace."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from check_open_source_readiness import git_visible_files, public_tree_files, run_checks
from export_vendor_sources import VENDORS, export_sources
from source_layout import COMPATIBILITY_PATHS, canonical_path, create_compatibility_links, is_compatibility_link

ROOT_FILES = {
    ".editorconfig", ".gitattributes", ".gitignore", "README.md", "LICENSE",
    "CITATION.cff", "CODE_OF_CONDUCT.md", "CONTRIBUTING.md", "SECURITY.md",
    "THIRD_PARTY_NOTICES.md", "Makefile", "requirements-dev.txt", "requirements-test-model.txt", "requirements-dataset-release.txt", "ruff.toml",
}
PREFIXES = (
    ".github/", "assets/", "docs/", "scripts/", "tests/", "data_tools/",
    "tasks/video_generation/occ_render/", "tasks/video_generation/occ_rasterizer/",
    "tasks/e2e/", "tasks/detection_3d/", "tasks/occupancy_prediction/",
    "tasks/video_generation/standalone/",
)
INDEX_FILES = {
    "reproductions/README.md", "models/README.md", "tasks/README.md",
    "tasks/video_generation/README.md", "tasks/e2e/README.md", "tasks/detection_3d/README.md",
}
MANIFEST = "SOURCE_RELEASE_MANIFEST.json"


def selected(relative: str) -> bool:
    relative = canonical_path(relative)
    if relative.startswith(("tasks/e2e/momad/upstream/", "tasks/e2e/momad/patches/",
                            "tasks/e2e/bev_planner/upstream/", "tasks/e2e/gaussianad/upstream/")):
        return False
    return (relative in ROOT_FILES or relative in INDEX_FILES
            or relative.startswith(PREFIXES))


def export_release(root: Path, output: Path) -> dict:
    root, output = root.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError("Use a new release directory; existing files are never overwritten")
    files = git_visible_files(root)
    vendor_prefixes = tuple(path + "/" for path in VENDORS)
    export_sources(root, output)
    for source in files:
        rel = source.relative_to(root).as_posix()
        if rel in COMPATIBILITY_PATHS:
            if not is_compatibility_link(source, root):
                raise ValueError(f"Invalid legacy execution alias: {rel}")
            continue
        if not selected(rel) or rel.startswith(vendor_prefixes) or rel == MANIFEST:
            continue
        if source.is_symlink():
            raise ValueError(f"Review symlink before publishing: {rel}")
        target = output / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        if target.read_bytes() != source.read_bytes():
            raise ValueError(f"Copy verification failed: {rel}")
    create_compatibility_links(output)
    exported, findings = run_checks(output, tree=True)
    if findings:
        details = "\n".join(f"{f.check}: {f.path}: {f.detail}" for f in findings)
        raise ValueError("Release validation failed; staging retained for inspection:\n" + details)
    manifest = {
        "schema_version": 2,
        "scope": "VideoGeneration, eight E2E integrations, nine 3D detectors, ten Occupancy adapters and external-source OCC data tools; separately acquired upstream sources retain their own licenses",
        "checks": "privacy, secret assignments, required paths, first-party links, Python and shell syntax",
        "limitations": "This exporter verifies source integrity, not runtime reproduction; component licenses apply. See docs/reproducibility.md for separately executed checks.",
        "files": [
            file_record(p, output)
            for p in exported
        ],
    }
    (output / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def file_record(path: Path, root: Path) -> dict:
    if path.is_symlink():
        if not is_compatibility_link(path, root):
            raise ValueError(f"Unsafe release link: {path.relative_to(root)}")
        return {"path": path.relative_to(root).as_posix(), "symlink": path.readlink().as_posix()}
    return {"path": path.relative_to(root).as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}


def verify_release(root: Path) -> dict:
    root = root.resolve()
    manifest = json.loads((root / MANIFEST).read_text())
    expected = {row["path"]: row for row in manifest["files"]}
    actual = {p.relative_to(root).as_posix() for p in public_tree_files(root)}
    if actual != set(expected) | {MANIFEST}:
        raise ValueError("Release file set changed")
    for rel, row in expected.items():
        path = root / rel
        if Path(rel).is_absolute() or ".." in Path(rel).parts:
            raise ValueError("Unsafe release manifest path")
        if "symlink" in row:
            if not is_compatibility_link(path, root) or path.readlink().as_posix() != row["symlink"]:
                raise ValueError(f"Release alias changed: {rel}")
            continue
        if path.is_symlink():
            raise ValueError("Unsafe release manifest path")
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Release checksum changed: {rel}")
    _, findings = run_checks(root, tree=True)
    if findings:
        raise ValueError(f"Release content checks failed: {findings}")
    return {"status": "passed", "files": len(expected)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path)
    action.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(verify_release(args.verify)))
    else:
        result = export_release(args.root, args.output)
        print(json.dumps({"files": len(result["files"]), "output": str(args.output)}))


if __name__ == "__main__":
    main()
