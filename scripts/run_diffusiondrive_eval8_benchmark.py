"""Opt-in eight-rank evaluation amendment around unchanged frozen arm runners."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys
import traceback

import run_diffusiondrive_benchmark as benchmark
import run_diffusiondrive_benchmark_arm as arm_runner


def evaluation_command(root: Path, argv: list[str], env: dict, audit: Path):
    command = list(argv)
    if command.count("tools/test.py") != 1 or "--nproc_per_node=1" not in command:
        raise ValueError("Not the frozen single-rank evaluation command")
    command[command.index("--nproc_per_node=1")] = "--nproc_per_node=8"
    command[command.index("tools/test.py")] = str(root / "code/scripts/diffusiondrive_distributed_eval.py")
    environment = dict(env, HIP_VISIBLE_DEVICES="0,1,2,3,4,5,6,7",
                       CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7", DD_EVAL_AUDIT_DIR=str(audit))
    return command, environment


def compare_metrics(reference: dict, candidate: dict, atol: float = 1e-5) -> dict:
    for key in ("status", "predictions", "dataset_samples", "eligible_samples"):
        if reference[key] != candidate[key]:
            raise ValueError(f"Evaluation receipt mismatch: {key}")
    differences = {}

    def compare(a, b, path):
        if isinstance(a, dict):
            if set(a) != set(b):
                raise ValueError(f"Metric keys changed: {path}")
            for key in a:
                compare(a[key], b[key], path + "/" + key)
        elif isinstance(a, list):
            if len(a) != len(b):
                raise ValueError(f"Metric array length changed: {path}")
            for i, (x, y) in enumerate(zip(a, b)):
                compare(x, y, path + f"/{i}")
        elif isinstance(a, (int, float)):
            import math
            delta = abs(a - b)
            if not math.isfinite(delta) or delta > atol:
                raise ValueError(f"Single/eight-rank metric mismatch: {path}: {a} vs {b}")
            differences[path] = delta
        elif a != b:
            raise ValueError(f"Metric value changed: {path}")

    compare(reference["metrics"], candidate["metrics"], "metrics")
    return dict(status="passed", absolute_tolerance=atol,
                max_absolute_difference=max(differences.values()), differences=differences)


def qualification(root: Path, arm: str) -> None:
    _, protocol = arm_runner.verify_assignment(root, arm)
    item = next(row for row in protocol["runs"] if row["arm"] == arm and row["seed"] == 0)
    directory = root / "parallel/eval8_qualification" / arm
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / "val_000500"
    environment = dict(os.environ, DD_PLANNING_METRICS_FILE=str(destination / "planning_metrics.json"))
    argv = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=1",
            "--master_port=29752", "tools/test.py", item["evaluation_configs"]["val"],
            str(Path(item["work_dir"]) / "full_iter_000500/model.pth"),
            "--launcher", "pytorch", "--seed", "0", "--deterministic", "--eval", "bbox",
            "--out", str(destination / "predictions.pkl")]
    argv, environment = evaluation_command(root, argv, environment, destination / "rank_audit")
    destination.mkdir(exist_ok=True)
    benchmark.command(directory, "eight_rank_val_000500", argv, environment)
    reference = root / "evaluation" / item["name"] / "val_000500/planning_metrics.json"
    a = benchmark.metrics_check(reference, protocol["counts"]["gt_val"])
    b = benchmark.metrics_check(destination / "planning_metrics.json", protocol["counts"]["gt_val"])
    try:
        comparison = compare_metrics(a, b)
    except ValueError as error:
        comparison = dict(status="not_equivalent", error=str(error), absolute_tolerance=1e-5,
                          reference_metrics=a["metrics"], candidate_metrics=b["metrics"])
    comparison.update(reference=str(reference), candidate=str(destination / "planning_metrics.json"),
                      protocol_sha256=arm_runner.digest(root / "protocol.json"))
    benchmark.write_json(directory / "parity.json", comparison)
    print(json.dumps(comparison), flush=True)


def execute_run(root: Path, result_root: Path, protocol: dict, item: dict) -> None:
    name = item["name"]
    train_name = name + "_train" if name == "gt_only_seed0" else "parallel_" + name + "_train"
    if item["seed"] == 0:
        receipt = root / "logs" / (train_name + ".exit.json")
        if not receipt.is_file() or json.loads(receipt.read_text())["returncode"] != 0:
            raise RuntimeError("Seed-0 re-evaluation requires successful existing training; no retraining")
    benchmark.command(root, train_name, [sys.executable, "-m", "torch.distributed.run",
                      "--nproc_per_node=8", "--master_port=29751", "tools/train.py", item["config"],
                      "--launcher", "pytorch", "--deterministic", "--no-validate",
                      "--seed", str(item["seed"]), "--work-dir", item["work_dir"]])

    def evaluate(split: str, checkpoint: str, phase: str) -> dict:
        destination = result_root / "evaluation" / name / phase
        destination.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, DD_PLANNING_METRICS_FILE=str(destination / "planning_metrics.json"))
        argv = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=1",
                "--master_port=29752", "tools/test.py", item["evaluation_configs"][split], checkpoint,
                "--launcher", "pytorch", "--seed", str(item["seed"]), "--deterministic",
                "--eval", "bbox", "--out", str(destination / "predictions.pkl")]
        argv, env = evaluation_command(root, argv, env, destination / "rank_audit")
        benchmark.command(result_root, "eval8_" + name + "_" + phase, argv, env)
        return benchmark.metrics_check(destination / "planning_metrics.json", protocol["counts"]["gt_" + split])

    candidates = []
    for iteration in range(500, protocol["iterations"] + 1, 500):
        checkpoint = Path(item["work_dir"]) / f"full_iter_{iteration:06d}/model.pth"
        assert checkpoint.is_file() and checkpoint.stat().st_size > 0
        metric = evaluate("val", str(checkpoint), f"val_{iteration:06d}")
        candidates.append((metric["metrics"]["L2"]["average"], iteration, str(checkpoint)))
    score, iteration, checkpoint = min(candidates)
    benchmark.write_json(result_root / "evaluation" / name / "selection.json", dict(
        validation_l2=score, iteration=iteration, checkpoint=checkpoint,
        rule=protocol["selection"], test_used_for_selection=False, evaluation_world_size=8))
    evaluate("test", checkpoint, "test")


def run(root: Path, arm: str) -> None:
    policy_path = root / "parallel/evaluation_execution.json"
    policy = json.loads(policy_path.read_text())
    assert policy["status"] == "verified" and policy["world_size"] == 8
    assert policy["mode"] == "uniform_eight_rank_re_evaluation"
    assert policy["user_authorized_re_evaluation"] is True
    assert policy["protocol_sha256"] == arm_runner.digest(root / "protocol.json")
    assert policy["assignment_sha256"] == arm_runner.digest(root / "parallel_assignment.json")
    for name, digest in policy["code"].items():
        assert arm_runner.digest(root / "code/scripts" / name) == digest, name
    for name, digest in policy["execution_receipts"].items():
        path = root / name
        assert arm_runner.digest(path) == digest and json.loads(path.read_text())["status"] == "passed"
    _, protocol = arm_runner.verify_assignment(root, arm)
    result_root = root / "eval8"
    result_root.mkdir(exist_ok=True)
    lock = (root / "parallel" / (arm + ".lock")).open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    benchmark.state = lambda path, **kwargs: arm_runner.arm_state(
        root, arm, evaluation_root=str(result_root / "evaluation"), evaluation_world_size=8, **kwargs)
    try:
        for item in protocol["runs"]:
            if item["arm"] == arm:
                execute_run(root, result_root, protocol, item)
        benchmark.state(root, status="complete", stage="arm_evaluation_complete")
        with (root / "parallel/comparison.lock").open("a+") as comparison_lock:
            fcntl.flock(comparison_lock, fcntl.LOCK_EX)
            states = [json.loads((root / "parallel" / ("status_" + a + ".json")).read_text())
                      for a in ("gt_only", "gt_virtual")]
            if all(row["status"] == "complete" and row.get("evaluation_world_size") == 8 for row in states):
                benchmark.summarize(result_root, protocol)
                result = json.loads((result_root / "comparison.json").read_text())
                result.update(evaluation_execution_sha256=arm_runner.digest(policy_path),
                              evaluation_world_size=8, historical_single_rank_results_used=False)
                benchmark.write_json(result_root / "comparison.json", result)
                benchmark.write_json(root / "comparison.json", result)
                shutil.copy2(result_root / "COMPARISON.md", root / "COMPARISON.md")
                arm_runner.update_overall(root)
    except Exception as error:
        benchmark.state(root, status="failed", stage="stopped_without_retry",
                        error=str(error), traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--arm", choices=("gt_only", "gt_virtual"), required=True)
    parser.add_argument("--qualify", action="store_true")
    args = parser.parse_args()
    (qualification if args.qualify else run)(args.root, args.arm)
