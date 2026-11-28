"""Assemble an isolated runtime; never overwrite an installed experiment."""
import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def build(destination, image_protocol="gt_virtual_fourcam_v1"):
    module = Path(__file__).resolve().parent
    sys.path.insert(0, str(module.parent))
    from common.image_protocol import image_spec, stage_config_helpers
    image_spec(image_protocol)
    repo = module.parents[2]
    source = module / "upstream"
    infrastructure = module.parent / "diffusiondrive/upstream"
    if destination.exists():
        raise FileExistsError(destination)
    ignore = shutil.ignore_patterns(".git", "__pycache__", "*.pyc", "*.so", "build")
    shutil.copytree(source, destination, ignore=ignore)
    overlays = ["projects/mmdet3d_plugin/" + p for p in
                ("datasets", "apis", "core", "ops", "models/attention.py")]
    overlays += ["tools/train.py", "tools/test.py"]
    for relative in overlays:
        src, dst = infrastructure / relative, destination / relative
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True, ignore=ignore)
        else:
            shutil.copy2(src, dst)
    helpers = ("diffusiondrive_benchmark_plugin.py", "diffusiondrive_distributed_eval.py")
    for name in helpers:
        shutil.copy2(repo / "scripts" / name, destination / name)
    for path in module.glob("*.py"):
        if path.name != "build_runtime.py":
            shutil.copy2(path, destination / path.name)
    spec = importlib.util.spec_from_file_location("sparsedrive_stable_depth", module / "stable_depth.py")
    stable_depth = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stable_depth)
    depth_source = destination / "projects/mmdet3d_plugin/models/blocks.py"
    depth_source.write_text(stable_depth.patch_depth_source(depth_source.read_text()))
    stage_config_helpers(destination, image_protocol)
    receipt = dict(
        upstream_commit="fbadea693cbef3f3daea7705e521c0dd3321605c",
        model="SparseDrive-S map-free adaptation; not DiffusionDrive", image_protocol=image_protocol,
        upstream_modifications=["motion_planning_head.py: optional map with fail-closed cross_gnn guard",
                                "blocks.py: preserve exp forward and finite gradients; masked overflow has zero derivative"],
        infrastructure_overlays=overlays,
        pretrained_task_weights="none; per-arm Stage1 is trained on the new data",
        files={str(p.relative_to(destination)): sha256(p)
               for p in destination.rglob("*") if p.is_file()})
    (destination / "runtime_manifest.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument("--image-protocol", default="gt_virtual_fourcam_v1",
                        choices=("gt_virtual_fourcam_v1", "gt_virtual_fourcam_native_v2"))
    args = parser.parse_args()
    print(json.dumps({"files": len(build(args.destination, args.image_protocol)["files"])}))
