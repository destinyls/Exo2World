"""Build a fresh native two-stage runtime; historical runtimes remain unchanged."""
import argparse
import hashlib
import importlib.util
import json
import shutil
from pathlib import Path


def build(model, destination):
    common = Path(__file__).resolve().parent
    e2e = common.parent
    spec = importlib.util.spec_from_file_location("model_builder", e2e / model / "build_runtime.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.build(destination, "gt_virtual_fourcam_native_v2")
    shutil.copy2(destination / "configure.py", destination / "_model_configure.py")
    copies = {
        common / "sparse_formal_config.py": "configure.py",
        common / "sparse_formal.py": "formal.py",
        common / "sparse_formal_plugin.py": "sparse_formal_plugin.py",
        common / "sparse_formal_evaluate.py": "two_stage_evaluate.py",
        common / "evaluate.py": "common_evaluate.py",
        e2e / "diffusiondrive/two_stage_run.py": "_two_stage_run.py",
        e2e / "diffusiondrive/two_stage_plugin.py": "two_stage_plugin.py",
        e2e / "diffusiondrive/torch_compat.py": "torch_compat.py",
        e2e / "diffusiondrive/evaluation_compat.py": "evaluation_compat.py",
        e2e / "sparsedrive/qualify.py": "qualify.py",
    }
    for source, name in copies.items():
        shutil.copy2(source, destination / name)
    detection = destination / "detection_metrics"
    detection.mkdir()
    (detection / "__init__.py").touch()
    for name in ("schema.py", "evaluation.py"):
        shutil.copy2(e2e.parent / "detection_3d/common" / name, detection / name)
    (destination / "formal_model.json").write_text(json.dumps({"model": model}) + "\n")
    path = destination / "runtime_manifest.json"
    receipt = json.loads(path.read_text())
    receipt["formal_protocol"] = "native_100k_40k_proportional_best_stage1_v1"
    receipt["files"] = {str(p.relative_to(destination)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in destination.rglob("*") if p.is_file() and p != path}
    path.write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("sparsedrive", "momad"), required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps({"files": len(build(args.model, args.destination)["files"])}))
