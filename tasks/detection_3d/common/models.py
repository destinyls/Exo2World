"""Inspect additional detector recipes, provenance and isolated environments."""

import argparse
import hashlib
import importlib.metadata
import json
import subprocess
import sys

from .model_profiles import PROFILES, profile
from .upstream_runtime import configuration, register


def source_record(name):
    spec = profile(name)
    root = spec.root()
    if (root / ".git").exists():
        revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
        if revision != spec.revision:
            raise ValueError(f"Unexpected upstream revision for {name}: {revision}")
    files = [p for p in root.rglob("*") if p.is_file() and ".git" not in p.relative_to(root).parts
             and not {"build", "__pycache__", ".pytest_cache", "work_dirs"}.intersection(p.relative_to(root).parts)
             and (p.suffix in {".py", ".cpp", ".cu", ".h", ".cuh"} or p.name == "LICENSE")]
    if not (root / "LICENSE").is_file() or not (root / spec.config).is_file():
        raise ValueError(f"Incomplete source checkout for {name}")
    return dict(schema_version=1, model=name, repository=spec.source, base_commit=spec.revision,
                local_changes_included=True, runtime_qualified=False,
                source_files={str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)})


def verify_source(name):
    spec = profile(name)
    saved_path = spec.root().parents[1] / name / "SOURCE_MANIFEST.json"
    saved = json.loads(saved_path.read_text())
    if saved != source_record(name):
        raise ValueError(f"Source differs from recorded integration: {name}")
    return dict(model=name, status="source_verified", files=len(saved["source_files"]),
                runtime_qualified=False)


def environment_report(name):
    versions = {}
    for package in ("torch", "torchvision", "numpy", "mmcv-full", "mmdet", "mmsegmentation", "nuscenes-devkit"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    result = dict(model=name, versions=versions, python=sys.version.split()[0], runtime_qualified=False)
    try:
        import torch

        result["cuda_available"] = torch.cuda.is_available()
        result["device_count"] = torch.cuda.device_count()
        if not result["cuda_available"]:
            raise RuntimeError("A Linux CUDA/HCU environment with compiled native operators is required")
        register(name)
        import mmdet3d

        expected = "1.0.0rc4" if name in ("bevdet4d", "bevheight_plus") else "1.0.0rc6"
        if mmdet3d.__version__ != expected:
            raise RuntimeError(f"Expected MMDetection3D {expected}, got {mmdet3d.__version__}")
        result.update(status="imports_only", mmdet3d=mmdet3d.__version__, native_source=mmdet3d.__file__)
    except Exception as error:
        result.update(status="blocked", error=f"{type(error).__name__}: {error}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(PROFILES))
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--config", action="store_true")
    actions.add_argument("--check-environment", action="store_true")
    actions.add_argument("--record-source", action="store_true")
    actions.add_argument("--verify-source", action="store_true")
    args = parser.parse_args()
    if not args.model:
        if any((args.config, args.check_environment, args.record_source, args.verify_source)):
            parser.error("This action requires --model")
        result = {name: spec.contract() for name, spec in PROFILES.items()}
    elif args.config:
        result = configuration(args.model)
    elif args.check_environment:
        result = environment_report(args.model)
    elif args.verify_source:
        result = verify_source(args.model)
    elif args.record_source:
        spec = profile(args.model)
        path = spec.root().parents[1] / args.model / "SOURCE_MANIFEST.json"
        record = source_record(args.model)
        path.write_text(json.dumps(record, indent=2) + "\n")
        result = dict(path=str(path), files=len(record["source_files"]), runtime_qualified=False)
    else:
        result = profile(args.model).contract()
    print(json.dumps(result, indent=2))
    if result.get("status") == "blocked":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
