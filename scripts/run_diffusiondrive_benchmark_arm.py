"""Independent arm execution with a receipt-bound legacy coordinator handoff."""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time
import traceback

import run_diffusiondrive_benchmark as benchmark


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def verify_assignment(root, arm):
    assignment = json.loads((root / "parallel_assignment.json").read_text())
    assert assignment["protocol_sha256"] == digest(root / "protocol.json")
    assert assignment["node_by_arm"][arm] == os.environ["DD_BENCHMARK_NODE"]
    assert assignment["arm_runner_sha256"] == digest(Path(__file__))
    assert assignment["legacy_guard_sha256"] == digest(root / assignment["legacy_guard"])
    protocol = json.loads((root / "protocol.json").read_text())
    for name, expected in protocol["configs"].items():
        assert digest(root / "configs" / name) == expected, name
    for name, expected in protocol["code"].items():
        assert digest(root / "code/scripts" / name) == expected, name
    assert digest(protocol["initialization"]["path"]) == protocol["initialization"]["sha256"]
    assert protocol["world_size"] == 8 and protocol["global_batch"] == 48
    return assignment, protocol


def validate_legacy_result(root, protocol):
    for phase in ("gt_only_seed0_train", "gt_only_seed0_test"):
        receipt = json.loads((root / "logs" / (phase + ".exit.json")).read_text())
        if receipt["returncode"] != 0:
            raise RuntimeError(f"Cannot adopt a failed legacy phase: {phase}")
    directory = root / "evaluation/gt_only_seed0"
    selection = json.loads((directory / "selection.json").read_text())
    assert selection["test_used_for_selection"] is False
    assert selection["rule"] == protocol["selection"]
    benchmark.metrics_check(directory / "test/planning_metrics.json", protocol["counts"]["gt_test"])


def legacy_handoff(root, protocol):
    old = json.loads((root / "status.json").read_text())
    if old["status"] == "running":
        return None
    expected = f"Unresolved previous attempt: {root / 'logs/gt_virtual_seed0_train.log'}"
    if old["status"] != "failed" or old.get("error") != expected:
        raise RuntimeError(f"Legacy coordinator did not reach the planned handoff: {old}")
    validate_legacy_result(root, protocol)
    return dict(status="handed_off", legacy_status=old, adopted_run="gt_only_seed0",
                reason="legacy guard delegates the mixed arm; baseline training and evaluation completed")


def update_overall(root):
    directory = root / "parallel"
    with (directory / "status.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        arms = {}
        for arm in ("gt_only", "gt_virtual"):
            path = directory / ("status_" + arm + ".json")
            arms[arm] = json.loads(path.read_text()) if path.exists() else dict(status="pending")
        if arms["gt_only"].get("stage") == "waiting_legacy_seed0":
            arms["gt_only"]["legacy_active_phase"] = json.loads((root / "status.json").read_text())
        states = [row["status"] for row in arms.values()]
        overall = "failed" if "failed" in states else "running"
        if all(value == "complete" for value in states) and (root / "comparison.json").exists():
            overall = "complete"
        value = dict(updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                     status=overall, stage="parallel_arms", arms=arms)
        benchmark.write_json(root / "parallel_status.json", value)
        if (directory / "legacy_handoff.json").exists():
            benchmark.write_json(root / "status.json", value)


def arm_state(root, arm, **kwargs):
    value = dict(updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                 arm=arm, node=os.environ.get("DD_BENCHMARK_NODE"), hostname=socket.gethostname(),
                 **kwargs)
    benchmark.write_json(root / "parallel" / ("status_" + arm + ".json"), value)
    print(json.dumps(value), flush=True)
    update_overall(root)


def execute_run(root, protocol, item):
    python = sys.executable
    prefix = "parallel_" + item["name"]
    benchmark.command(root, prefix + "_train", [python, "-m", "torch.distributed.run",
                      "--nproc_per_node=8", "--master_port=29751", "tools/train.py", item["config"],
                      "--launcher", "pytorch", "--deterministic", "--no-validate",
                      "--seed", str(item["seed"]), "--work-dir", item["work_dir"]])
    candidates = []
    for iteration in range(500, protocol["iterations"] + 1, 500):
        checkpoint = Path(item["work_dir"]) / f"full_iter_{iteration:06d}/model.pth"
        assert checkpoint.is_file() and checkpoint.stat().st_size > 0, checkpoint
        destination = root / "evaluation" / item["name"] / f"val_{iteration:06d}"
        destination.mkdir(parents=True, exist_ok=True)
        environment = dict(os.environ, HIP_VISIBLE_DEVICES="0", CUDA_VISIBLE_DEVICES="0",
                           DD_PLANNING_METRICS_FILE=str(destination / "planning_metrics.json"))
        benchmark.command(root, prefix + f"_val_{iteration:06d}",
                          [python, "-m", "torch.distributed.run", "--nproc_per_node=1",
                           "--master_port=29752", "tools/test.py", item["evaluation_configs"]["val"],
                           str(checkpoint), "--launcher", "pytorch", "--seed", str(item["seed"]),
                           "--deterministic", "--eval", "bbox", "--out", str(destination / "predictions.pkl")],
                          environment)
        metric = benchmark.metrics_check(destination / "planning_metrics.json", protocol["counts"]["gt_val"])
        candidates.append((metric["metrics"]["L2"]["average"], iteration, str(checkpoint)))
    score, iteration, checkpoint = min(candidates)
    destination = root / "evaluation" / item["name"] / "test"
    destination.mkdir(parents=True, exist_ok=True)
    benchmark.write_json(destination.parent / "selection.json", dict(validation_l2=score,
                         iteration=iteration, checkpoint=checkpoint, rule=protocol["selection"],
                         test_used_for_selection=False))
    environment = dict(os.environ, HIP_VISIBLE_DEVICES="0", CUDA_VISIBLE_DEVICES="0",
                       DD_PLANNING_METRICS_FILE=str(destination / "planning_metrics.json"))
    benchmark.command(root, prefix + "_test", [python, "-m", "torch.distributed.run",
                      "--nproc_per_node=1", "--master_port=29752", "tools/test.py",
                      item["evaluation_configs"]["test"], checkpoint, "--launcher", "pytorch",
                      "--seed", str(item["seed"]), "--deterministic", "--eval", "bbox",
                      "--out", str(destination / "predictions.pkl")], environment)
    benchmark.metrics_check(destination / "planning_metrics.json", protocol["counts"]["gt_test"])


def finish_if_ready(root, protocol):
    with (root / "parallel/comparison.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for arm in ("gt_only", "gt_virtual"):
            path = root / "parallel" / ("status_" + arm + ".json")
            if not path.exists() or json.loads(path.read_text())["status"] != "complete":
                return False
        benchmark.summarize(root, protocol)
        path = root / "comparison.json"
        result = json.loads(path.read_text())
        result["execution_schedule_sha256"] = digest(root / "parallel_assignment.json")
        benchmark.write_json(path, result)
    update_overall(root)
    return True


def run(root, arm):
    directory = root / "parallel"
    directory.mkdir(exist_ok=True)
    lock = (directory / (arm + ".lock")).open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    benchmark.state = lambda path, **kwargs: arm_state(path, arm, **kwargs)
    try:
        assignment, protocol = verify_assignment(root, arm)
        if arm == "gt_only":
            handed_off = directory / "legacy_handoff.json"
            if handed_off.exists():
                receipt = json.loads(handed_off.read_text())
                assert receipt["assignment_sha256"] == digest(root / "parallel_assignment.json")
                validate_legacy_result(root, protocol)
            else:
                arm_state(root, arm, status="waiting", stage="waiting_legacy_seed0")
                while True:
                    receipt = legacy_handoff(root, protocol)
                    if receipt is not None:
                        receipt["assignment_sha256"] = digest(root / "parallel_assignment.json")
                        benchmark.write_json(handed_off, receipt)
                        break
                    time.sleep(15)
        else:
            arm_state(root, arm, status="running", stage="mixed_arm_startup")
        items = [item for item in protocol["runs"] if item["arm"] == arm]
        assert len(items) == len(protocol["seeds"])
        for item in items:
            if arm == "gt_only" and item["seed"] == 0:
                continue
            execute_run(root, protocol, item)
        arm_state(root, arm, status="complete", stage="arm_evaluation_complete")
        finish_if_ready(root, protocol)
    except Exception as error:
        arm_state(root, arm, status="failed", stage="stopped_without_retry", error=str(error),
                  traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--arm", choices=("gt_only", "gt_virtual"), required=True)
    args = parser.parse_args()
    run(args.root, args.arm)
