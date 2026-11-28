#!/usr/bin/env python3
"""Import a source-only remote snapshot without retaining deployment paths."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

UPSTREAM = "https://github.com/hustvl/DiffusionDrive"
COMMIT = "ae54fd87b32b3762f20e63ffd0af91d343cade85"
ROOT_FILES = {"README.md", "LICENSE", "requirement.txt"}
ROOT_DIRS = {"projects", "tools", "scripts", "docs", "resources"}
SKIP_PARTS = {".git", "__pycache__", "build", ".dist_test", "work_dirs"}
SOURCE_SUFFIXES = {
    ".py", ".sh", ".md", ".txt", ".json", ".yaml", ".yml",
    ".cpp", ".cc", ".c", ".cu", ".cuh", ".h", ".hpp", ".hip",
    ".png", ".jpg", ".svg", ".rst", ".toml",
}
BASE_DEST = "projects/configs/diffusiondrive_configs/_base_remote_train.py"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def selected(path: Path) -> bool:
    if SKIP_PARTS.intersection(path.parts):
        return False
    return path.as_posix() in ROOT_FILES or (
        path.parts[0] in ROOT_DIRS and path.suffix in SOURCE_SUFFIXES
    )


def normalize(path: str, raw: bytes) -> bytes:
    """Change deployment paths only; preserve the learned model implementation."""
    replacements = {}
    if path.startswith("projects/configs/") and path.endswith(".py"):
        replacements = {
            "/prior/provenance/configs/train.py": "_base_remote_train.py",
            "/workspace/code/projects/configs/diffusiondrive_configs/": "",
            "/workspace/results/": "work_dirs/",
            "/workspace/data/": "data/",
            "/source_dataset": "data/gt_vehicle",
        }
    if path in {"tools/visualization/bev_render.py", "tools/visualization/bev_render_bak.py"}:
        raw = re.sub(rb"/home/(?:[A-Za-z0-9_.-]+/)+PlanWrapper/data/", b"data/", raw)
    for before, after in replacements.items():
        raw = raw.replace(before.encode(), after.encode())
    return raw


def import_source(source: Path, base_config: Path, destination: Path) -> dict:
    source, base_config, destination = source.resolve(), base_config.resolve(), destination.resolve()
    if destination == source or source in destination.parents or destination in source.parents:
        raise ValueError("Source and destination must not contain one another")
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError("Destination must be empty; existing source is never overwritten")
    for name in ROOT_FILES:
        if not (source / name).is_file():
            raise FileNotFoundError(source / name)
    if not base_config.is_file():
        raise FileNotFoundError(base_config)
    inputs = []
    for path in sorted(source.rglob("*")):
        rel = path.relative_to(source)
        if selected(rel):
            if path.is_symlink():
                raise ValueError(f"Source symlink is not allowed: {rel}")
            if path.is_file():
                inputs.append((path, rel.as_posix()))
    if any(rel == BASE_DEST for _, rel in inputs):
        raise ValueError("Imported base config would overwrite a source file")
    inputs.append((base_config, BASE_DEST))
    destination.mkdir(parents=True, exist_ok=True)
    records = []
    for path, rel in inputs:
        raw = path.read_bytes()
        content = normalize(rel, raw)
        target = destination / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        shutil.copymode(path, target)
        records.append(dict(path=rel, source_sha256=digest(raw), sha256=digest(content),
                            bytes=len(content), path_normalized=content != raw,
                            origin="external_base_config" if rel == BASE_DEST else "remote_code"))
    manifest = dict(
        schema_version=1, upstream_repository=UPSTREAM, upstream_base_commit=COMMIT,
        snapshot_kind="adapted_nuscenes_four_camera_source_not_pristine_upstream",
        source_commit_evidence="remote source_receipt.json; upstream lineage, not adapted tree hash",
        transformation="Relative config inheritance and local data/work paths only",
        excludes=["weights", "datasets", "logs", "runtime state", "compiled extensions", "git metadata"],
        files=records,
    )
    (destination.parent / "SOURCE_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def verify(destination: Path) -> dict:
    manifest = json.loads((destination.parent / "SOURCE_MANIFEST.json").read_text())
    errors = []
    expected = set()
    for row in manifest["files"]:
        rel = Path(row["path"])
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError("Unsafe manifest path")
        expected.add(rel.as_posix())
        path = destination / rel
        if path.is_symlink() or not path.is_file() or digest(path.read_bytes()) != row["sha256"]:
            errors.append(rel.as_posix())
    actual = {p.relative_to(destination).as_posix() for p in destination.rglob("*")
              if p.is_file() and not SKIP_PARTS.intersection(p.relative_to(destination).parts)}
    errors.extend(sorted(actual - expected))
    if errors:
        raise ValueError(f"Source manifest mismatch: {errors}")
    return dict(status="passed", files=len(expected),
                path_normalized=sum(row["path_normalized"] for row in manifest["files"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--base-config", type=Path)
    parser.add_argument("--destination", type=Path, default=Path(__file__).parent / "upstream")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify:
        if args.source is None or args.base_config is None:
            parser.error("Import requires --source and --base-config")
        import_source(args.source, args.base_config, args.destination)
    print(json.dumps(verify(args.destination), indent=2))


if __name__ == "__main__":
    main()
