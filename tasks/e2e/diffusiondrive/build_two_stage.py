"""Build a new DiffusionDrive runtime without touching installed experiments."""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(destination, image_protocol="gt_virtual_fourcam_v1"):
    module = Path(__file__).resolve().parent
    sys.path.insert(0, str(module.parent))
    from common.image_protocol import image_spec, stage_config_helpers
    image_spec(image_protocol)
    repo = module.parents[2]
    sibling = module.parent / "sparsedrive"
    if destination.exists():
        raise FileExistsError(destination)
    shutil.copytree(module / "upstream", destination, ignore=shutil.ignore_patterns(
        ".git", "__pycache__", "*.pyc", "*.so", "build"))
    for name in ("qualify.py", "fit_anchors.py", "smoke_predict.py"):
        shutil.copy2(sibling / name, destination / name)
    for source, target in (("two_stage_config.py", "configure.py"),
                           ("two_stage_plugin.py", "two_stage_plugin.py"),
                           ("two_stage_run.py", "two_stage_run.py"),
                           ("torch_compat.py", "torch_compat.py"),
                           ("evaluation_compat.py", "evaluation_compat.py"),
                           ("two_stage_evaluate.py", "two_stage_evaluate.py")):
        shutil.copy2(module / source, destination / target)
    for name in ("diffusiondrive_benchmark_plugin.py", "diffusiondrive_distributed_eval.py"):
        shutil.copy2(repo / "scripts" / name, destination / name)
    shutil.copy2(module.parent / "common/evaluate.py", destination / "common_evaluate.py")
    detection = destination / "detection_metrics"
    detection.mkdir()
    (detection / "__init__.py").touch()
    for name in ("schema.py", "evaluation.py"):
        shutil.copy2(repo / "tasks/detection_3d/common" / name, detection / name)
    stage_config_helpers(destination, image_protocol)
    receipt = dict(model="DiffusionDrive map-free two-stage", historical_runs_unchanged=True,
                   image_protocol=image_protocol,
                   initialization="ImageNet backbone; per-arm fresh Stage1; no public task weights",
                   files={str(p.relative_to(destination)): digest(p)
                          for p in destination.rglob("*") if p.is_file()})
    (destination / "runtime_manifest.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--image-protocol", default="gt_virtual_fourcam_v1",
                        choices=("gt_virtual_fourcam_v1", "gt_virtual_fourcam_native_v2"))
    args = parser.parse_args()
    build(args.destination, args.image_protocol)
