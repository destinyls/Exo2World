"""Fail-closed Stage1 -> Stage2 -> validation selection -> held-out test."""
import argparse
import copy
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import traceback

from configure import validate
from qualify import check_bundle, command, write


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify(root, runtime, arm):
    from mmcv import Config
    protocol = json.loads((root / "protocol.json").read_text())
    gate = json.loads((root / "qualification/receipt.json").read_text())
    if gate["status"] != "passed" or protocol["nuscenes_weights"] or protocol["nuscenes_anchors"]:
        raise ValueError("Missing two-stage qualification or forbidden initialization")
    for name, expected in protocol["configs"].items():
        if sha256(root / "configs" / name) != expected:
            raise ValueError(f"Frozen config changed: {name}")
    manifest = json.loads((runtime / "runtime_manifest.json").read_text())
    if gate["runtime_manifest_sha256"] != sha256(runtime / "runtime_manifest.json"):
        raise ValueError("Formal runtime differs from the qualified runtime")
    for name, expected in manifest["files"].items():
        if sha256(runtime / name) != expected:
            raise ValueError(f"Frozen runtime changed: {name}")
    anchors = root / "anchors" / arm
    receipt = json.loads((anchors / "receipt.json").read_text())
    expected_info = "gt_train.pkl" if arm == "gt_only" else "mixed_train.pkl"
    if Path(receipt["input"]).name != expected_info or sha256(receipt["input"]) != receipt["input_sha256"]:
        raise ValueError("Anchors are not fitted from the matching training split")
    for name, expected in receipt["files"].items():
        if sha256(anchors / name) != expected:
            raise ValueError("Anchor changed after fitting")
    runs = [item for item in protocol["runs"] if item["arm"] == arm]
    if [item["stage"] for item in runs] != [1, 2]:
        raise ValueError("Both training stages are required")
    stage1 = Path(runs[0]["work_dir"]) / f"full_iter_{runs[0]['steps']:06d}" / "model.pth"
    for item in runs:
        cfg = Config.fromfile(item["config"])
        validate(cfg, item["stage"], stage1 if item["stage"] == 2 else None)
        if cfg.model.img_backbone.pretrained:
            backbone = Path(cfg.model.img_backbone.pretrained)
            if not sha256(backbone).startswith("19c8e357"):
                raise ValueError("Only the pinned ImageNet backbone is permitted")
    return protocol, runs


def metric_check(destination, split):
    expected, eligible = (340, 220) if split == "val" else (578, 374)
    metrics = json.loads((destination / "planning_metrics.json").read_text())
    if metrics["status"] != "complete" or metrics["predictions"] != expected or metrics["dataset_samples"] != expected or metrics["eligible_samples"] != eligible:
        raise ValueError("Held-out sample counts differ")
    collection = json.loads((destination / "rank_audit/collection.json").read_text())
    if collection["status"] != "complete" or collection["world_size"] != 8 or collection["ordered_indices"] != list(range(expected)):
        raise ValueError("Eight-rank evaluation is incomplete")
    indices, tokens = [], []
    for rank in range(8):
        part = json.loads((destination / "rank_audit" / f"rank_{rank}.json").read_text())
        if part["status"] != "complete" or part["rank"] != rank or part["world_size"] != 8:
            raise ValueError("Invalid rank receipt")
        indices.extend(part["indices"])
        tokens.extend(part["sample_tokens"])
    if indices != collection["ordered_indices"] or tokens != collection["sample_tokens"] or len(set(tokens)) != expected:
        raise ValueError("Rank sample coverage differs from collection")
    if not all(math.isfinite(value["average"]) for value in metrics["metrics"].values()):
        raise ValueError("Non-finite evaluation")
    metrics["protocol"] = "four-camera map-free SparseDrive adapted planning; not official nuScenes"
    write(destination / "planning_metrics.json", metrics)
    return metrics


def validate_input_overlay(receipt_path, runtime, root):
    receipt = json.loads(receipt_path.read_text())
    if (receipt["status"] != "passed" or not receipt["exact_inputs"] or not receipt["exact_rng"]
            or min(receipt["domains"].get(key, 0) for key in ("gt", "virtual")) < 8):
        raise ValueError("Camera parallelism lacks paired real-data equivalence")
    if receipt["runtime_manifest_sha256"] != sha256(runtime / "runtime_manifest.json"):
        raise ValueError("Input equivalence was checked against another runtime")
    if receipt["config_sha256"] != sha256(root / "configs/gt_virtual_stage1_seed0.py"):
        raise ValueError("Input equivalence was checked against another dataset/pipeline")
    for name in ("parallel_input.py", "train_parallel_input.py", "validate_parallel_input.py", "run_experiment.py"):
        if receipt["source_files"].get(name) != sha256(Path(__file__).with_name(name)):
            raise ValueError(f"Input optimization source changed after validation: {name}")


def validate_batch_overlay(receipt_path, root, camera_threads, batch_threads):
    receipt = json.loads(receipt_path.read_text())
    if (receipt.get("camera_threads") != camera_threads or receipt.get("batch_threads") != batch_threads
            or not receipt.get("exact_sampler") or not receipt.get("exact_resume")):
        raise ValueError("Synchronous batch input lacks sampler/RNG resume equivalence")
    for arm in ("gt_only", "gt_virtual"):
        for stage in (1, 2):
            name = f"{arm}_stage{stage}_seed0.py"
            if receipt.get("config_hashes", {}).get(name) != sha256(root / "configs" / name):
                raise ValueError(f"Batch input was not qualified on this pipeline: {name}")
    for name in ("batch_input.py", "validate_batch_input.py"):
        if receipt["source_files"].get(name) != sha256(Path(__file__).with_name(name)):
            raise ValueError(f"Batch input source changed after validation: {name}")


def validate_compact_overlay(receipt_path, camera_threads, batch_threads):
    receipt = json.loads(receipt_path.read_text())
    if not receipt.get("compact_input") or (camera_threads, batch_threads) != (8, 4):
        raise ValueError("Compact input lacks paired pipeline qualification")
    name = "compact_input.py"
    if receipt["source_files"].get(name) != sha256(Path(__file__).with_name(name)):
        raise ValueError("Compact input source changed after validation")


def run(root, runtime, arm, input_threads=0, input_validation=None, resume_stage1=None, batch_threads=0,
        compact_input=False):
    from mmcv import Config
    operational = root / "execution" / arm
    operational.mkdir(parents=True, exist_ok=True)
    with (operational / "coordinator.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol, runs = verify(root, runtime, arm)
        if input_threads:
            if input_validation is None:
                raise ValueError("Input equivalence receipt is required")
            validate_input_overlay(input_validation, runtime, root)
        if batch_threads:
            if not input_threads or input_validation is None:
                raise ValueError("Batch input requires a qualified camera input path")
            validate_batch_overlay(input_validation, root, input_threads, batch_threads)
        if compact_input:
            if input_validation is None or not batch_threads:
                raise ValueError("Compact input requires qualified synchronous batch input")
            validate_compact_overlay(input_validation, input_threads, batch_threads)
        if resume_stage1 is not None:
            manifest = json.loads(resume_stage1.read_text())
            if resume_stage1.parent.parent.resolve() != Path(runs[0]["work_dir"]).resolve():
                raise ValueError("Stage1 resume must come from this arm's formal work directory")
            if manifest["max_iters"] != runs[0]["steps"] or not 0 < manifest["completed_iters"] < runs[0]["steps"]:
                raise ValueError("Resume must preserve the original learning-rate horizon")
            check_bundle(resume_stage1.parent, 8, manifest["completed_iters"])
        for item in runs:
            if item["stage"] == 2:
                stage1 = runs[0]
                bundle = Path(stage1["work_dir"]) / f"full_iter_{stage1['steps']:06d}"
                check_bundle(bundle, 8, stage1["steps"])
                write(operational / "stage_transition.json", dict(
                    status="verified", source_arm=arm, source=str(bundle / "model.pth"),
                    source_sha256=sha256(bundle / "model.pth"), new_optimizer=True,
                    new_scheduler=True, public_stage1_used=False))
            entry = ["tools/train.py"]
            if input_threads:
                entry = [str(Path(__file__).with_name("train_parallel_input.py")),
                         "--runtime", str(runtime), "--input-threads", str(input_threads)]
                if batch_threads:
                    entry += ["--batch-threads", str(batch_threads)]
                if compact_input:
                    entry += ["--compact-input"]
            resume_args = ["--resume-from", str(resume_stage1)] if item["stage"] == 1 and resume_stage1 else []
            command(operational, runtime, f"stage{item['stage']}_train", [sys.executable, "-m",
                "torch.distributed.run", "--nproc_per_node=8", "--master_port=29881", *entry,
                item["config"], "--launcher", "pytorch", "--no-validate", "--deterministic", "--seed", "0",
                "--work-dir", item["work_dir"], *resume_args])
            check_bundle(Path(item["work_dir"]) / f"full_iter_{item['steps']:06d}", 8, item["steps"])
        stage2 = runs[1]
        cfg = Config.fromfile(stage2["config"])

        def evaluate(split, step):
            phase = f"val_{step:06d}" if split == "val" else "test"
            destination = root / "evaluation" / arm / phase
            destination.mkdir(parents=True, exist_ok=False)
            evaluation = copy.deepcopy(cfg)
            if split == "val":
                evaluation.data.test = evaluation.data.val.copy()
            evaluation.eval_config = evaluation.data.test.eval_config.copy()
            evaluation.data.samples_per_gpu = 1
            evaluation.data.workers_per_gpu = 0
            path = destination / "config.py"
            evaluation.dump(str(path))
            env = dict(os.environ, DD_PLANNING_METRICS_FILE=str(destination / "planning_metrics.json"),
                       SPARSEDRIVE_EVAL_AUDIT_DIR=str(destination / "rank_audit"))
            checkpoint = Path(stage2["work_dir"]) / f"full_iter_{step:06d}"
            check_bundle(checkpoint, 8, step)
            command(operational, runtime, phase, [sys.executable, "-m", "torch.distributed.run",
                "--nproc_per_node=8", "--master_port=29882", "evaluate.py", str(path), str(checkpoint / "model.pth"),
                "--launcher", "pytorch", "--deterministic", "--seed", "0", "--eval", "bbox",
                "--out", str(destination / "predictions.pkl")], env)
            return metric_check(destination, split)

        candidates = []
        for step in cfg.custom_hooks[-1].checkpoint_iters:
            metrics = evaluate("val", step)
            candidates.append(dict(step=step, l2=metrics["metrics"]["L2"]["average"]))
        selected = min(candidates, key=lambda row: (row["l2"], row["step"]))
        write(root / "evaluation" / arm / "selection.json", dict(status="complete", **selected,
              candidates=candidates, test_used_for_selection=False, evaluation_world_size=8))
        evaluate("test", selected["step"])
        write(operational / "status.json", dict(status="complete", stage="test_complete", arm=arm))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--arm", choices=("gt_only", "gt_virtual"), required=True)
    parser.add_argument("--input-threads", type=int, choices=(0, 2, 4, 8), default=0)
    parser.add_argument("--batch-threads", type=int, choices=(0, 2, 4), default=0)
    parser.add_argument("--compact-input", action="store_true")
    parser.add_argument("--input-validation", type=Path)
    parser.add_argument("--resume-stage1", type=Path)
    args = parser.parse_args()
    try:
        run(args.root, args.runtime, args.arm, args.input_threads, args.input_validation,
            args.resume_stage1, args.batch_threads, args.compact_input)
    except Exception as error:
        write(args.root / "execution" / args.arm / "failure.json",
              dict(status="failed", error=str(error), traceback=traceback.format_exc()))
        raise
