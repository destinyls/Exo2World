#!/usr/bin/env python3
"""Flatten downstream vendor sources into a new staging tree, without Git metadata."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

VENDORS = (
    "tasks/e2e/diffusiondrive/upstream",
    "tasks/e2e/sparsedrive/upstream",
    "tasks/e2e/ssr/upstream",
    "tasks/e2e/law/upstream",
    "tasks/e2e/genad/upstream",
    "tasks/detection_3d/bevformer/upstream",
    "tasks/detection_3d/bevformer/mmdetection3d",
    "tasks/detection_3d/bevdepth/upstream",
    "tasks/detection_3d/polarformer/upstream",
    "tasks/detection_3d/sparsebev/upstream",
    "tasks/detection_3d/streampetr/upstream",
    "tasks/detection_3d/bevdet4d/upstream",
    "tasks/detection_3d/bevheight_plus/upstream",
    "tasks/detection_3d/bevheight/upstream",
)
BLOCKED_PARTS = {".git", ".mim", "__pycache__", ".pytest_cache", "build", ".dist_test", "work_dirs", "closed-loop"}
BLOCKED_SUFFIXES = {".pyc", ".so", ".o", ".pth", ".pt", ".ckpt", ".safetensors", ".log", ".pkl", ".npz", ".npy", ".bin", ".mp4", ".gif", ".ipynb", ".zip", ".tar", ".gz"}


def source_files(source: Path) -> tuple[list[Path], str | None]:
    if (source / ".git").exists():
        result = subprocess.run(
            ["git", "-C", str(source), "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
            check=True, capture_output=True,
        )
        paths = [Path(name.decode()) for name in result.stdout.split(b"\0") if name]
        revision = subprocess.run(
            ["git", "-C", str(source), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
    else:
        paths = [p.relative_to(source) for p in source.rglob("*") if p.is_file()]
        revision = None
    return sorted(set(paths)), revision


def export_sources(root: Path, output: Path, vendors: tuple[str, ...] = VENDORS) -> dict:
    root, output = root.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError("Use a new staging directory; existing files are never overwritten")
    if output == root or output in root.parents:
        raise ValueError("Output must not contain the working repository")
    files = []
    versions = {}
    exclusions = []
    previous_path = root / "VENDOR_SOURCE_MANIFEST.json"
    previous = json.loads(previous_path.read_text()) if previous_path.is_file() else {}
    for vendor in vendors:
        source = root / vendor
        if not source.is_dir():
            raise FileNotFoundError(source)
        if output == source.resolve() or source.resolve() in output.parents:
            raise ValueError("Output must not be inside a vendor source directory")
        paths, versions[vendor] = source_files(source)
        if versions[vendor] is None:
            versions[vendor] = previous.get("base_commits", {}).get(vendor)
        for rel in paths:
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError("Unsafe source path")
            src = source / rel
            if (BLOCKED_PARTS.intersection(rel.parts) or rel.suffix in BLOCKED_SUFFIXES
                    or any(part.endswith(".egg-info") for part in rel.parts)
                    or rel.parts[0] == "data" or rel.as_posix().startswith(("demo/data/", "tests/data/", "test/data/"))):
                exclusions.append((Path(vendor) / rel).as_posix())
                continue
            if src.is_symlink() and not src.resolve().is_relative_to(source.resolve()):
                raise ValueError(f"External symlink cannot be exported: {vendor}/{rel}")
            if not src.exists():
                continue
            if not src.is_file():
                raise ValueError(f"Nested gitlink/directory needs explicit handling: {vendor}/{rel}")
            files.append((src, Path(vendor) / rel))
    for vendor in vendors:
        if not any(rel.parent == Path(vendor) and rel.name in {"LICENSE", "LICENSE.md"} for _, rel in files):
            raise ValueError(f"Missing vendor license: {vendor}")
    output.mkdir(parents=True)
    records = []
    for source, rel in files:
        target = output / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target, follow_symlinks=True)
        source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        if hashlib.sha256(target.read_bytes()).hexdigest() != source_hash:
            raise ValueError(f"Copy verification failed: {rel}")
        records.append(dict(path=rel.as_posix(), sha256=source_hash, bytes=target.stat().st_size))
    manifest = dict(schema_version=1, scope="vendor source staging only; not a complete public release",
                    base_commits=versions, files=records, excluded=exclusions,
                    local_modifications="Included from working files, not git archive")
    (output / "VENDOR_SOURCE_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = export_sources(args.root, args.output)
    print(json.dumps(dict(files=len(result["files"]), excluded=len(result["excluded"]),
                          output=str(args.output), scope=result["scope"]), indent=2))


if __name__ == "__main__":
    main()
