"""Fail-closed three-arm experiment with two independently assigned node roles."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import statistics
import sys
import traceback

import run_diffusiondrive_benchmark as benchmark
from configure_diffusiondrive_benchmark import digest
from diffusiondrive_formal_protocol import COMPARISONS, NODES, validate_protocol, validation_steps
from run_diffusiondrive_eval8_benchmark import evaluation_command


def verify(root: Path, role: str) -> dict:
    protocol = json.loads((root / "protocol.json").read_text())
    validate_protocol(protocol)
    if os.environ.get("DD_BENCHMARK_NODE") != NODES[role]:
        raise ValueError("Node differs from the frozen role assignment")
    for name, expected in protocol["configs"].items():
        if digest(root / "configs" / name) != expected:
            raise ValueError(f"Config changed: {name}")
    for name, expected in protocol["code"].items():
        if digest(root / "code/scripts" / name) != expected:
            raise ValueError(f"Execution code changed: {name}")
    for name, expected in protocol["base_code_sha256"].items():
        if digest(Path("/workspace/code") / name) != expected:
            raise ValueError(f"Installed model code changed: {name}")
    if digest(protocol["initialization"]["path"]) != protocol["initialization"]["sha256"]:
        raise ValueError("Stage-1 initialization changed")
    gate = json.loads((root / "preflight.json").read_text())
    if gate["status"] != "passed" or gate["protocol_sha256"] != digest(root / "protocol.json"):
        raise ValueError("Missing matching formal preflight")
    return protocol


def state(root: Path, role: str, **kwargs) -> None:
    value = dict(updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                 role=role, node=NODES[role], evaluation_world_size=8, **kwargs)
    benchmark.write_json(root / "parallel" / f"status_{role}.json", value)
    print(json.dumps(value), flush=True)


def check_checkpoint(path: Path) -> None:
    for name in ("model.pth", "manifest.json", *(f"rank_{r}.pth" for r in range(8))):
        if not (path / name).is_file() or (path / name).stat().st_size == 0:
            raise RuntimeError(f"Incomplete full-state checkpoint: {path / name}")


def check_eval_audit(destination: Path, count: int) -> None:
    collection = json.loads((destination / "rank_audit/collection.json").read_text())
    if (collection["status"] != "complete" or collection["world_size"] != 8
            or collection["ordered_indices"] != list(range(count))
            or len(collection["sample_tokens"]) != count
            or len(set(collection["sample_tokens"])) != count):
        raise RuntimeError("Incomplete or duplicate eight-rank evaluation")
    indices = []
    tokens = []
    for rank in range(8):
        row = json.loads((destination / "rank_audit" / f"rank_{rank}.json").read_text())
        if row["status"] != "complete" or row["rank"] != rank or row["world_size"] != 8:
            raise RuntimeError("Missing successful evaluation rank")
        if len(row["indices"]) != row["predictions"] or row["predictions"] != collection["rank_counts"][rank]:
            raise RuntimeError("Per-rank prediction count mismatch")
        indices.extend(row["indices"])
        tokens.extend(row["sample_tokens"])
    if indices != collection["ordered_indices"] or tokens != collection["sample_tokens"]:
        raise RuntimeError("Per-rank coverage differs from merged evaluation")


def execute_run(root: Path, protocol: dict, item: dict) -> None:
    name = item["name"]
    benchmark.command(root, name + "_train", [sys.executable, "-m", "torch.distributed.run",
                      "--nproc_per_node=8", "--master_port=29751", "tools/train.py", item["config"],
                      "--launcher", "pytorch", "--deterministic", "--no-validate",
                      "--seed", str(item["seed"]), "--work-dir", item["work_dir"]])
    check_checkpoint(Path(item["work_dir"]) / f"full_iter_{item['iterations']:06d}")

    def evaluate(split: str, checkpoint: str, phase: str) -> dict:
        destination = root / "evaluation" / name / phase
        destination.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, DD_PLANNING_METRICS_FILE=str(destination / "planning_metrics.json"))
        argv = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=1",
                "--master_port=29752", "tools/test.py", item["evaluation_configs"][split], checkpoint,
                "--launcher", "pytorch", "--seed", str(item["seed"]), "--deterministic",
                "--eval", "bbox", "--out", str(destination / "predictions.pkl")]
        argv, env = evaluation_command(root, argv, env, destination / "rank_audit")
        benchmark.command(root, name + "_" + phase, argv, env)
        count = protocol["counts"]["gt_" + split]
        metric = benchmark.metrics_check(destination / "planning_metrics.json", count)
        check_eval_audit(destination, count)
        return metric

    candidates = []
    for iteration in validation_steps(item):
        checkpoint = Path(item["work_dir"]) / f"full_iter_{iteration:06d}"
        check_checkpoint(checkpoint)
        metric = evaluate("val", str(checkpoint / "model.pth"), f"val_{iteration:06d}")
        candidates.append((metric["metrics"]["L2"]["average"], iteration, str(checkpoint / "model.pth")))
    score, iteration, checkpoint = min(candidates)
    benchmark.write_json(root / "evaluation" / name / "selection.json", dict(
        validation_l2=score, iteration=iteration, checkpoint=checkpoint, candidates=20,
        rule=protocol["selection"], test_used_for_selection=False, evaluation_world_size=8))
    evaluate("test", checkpoint, "test")


def summarize(root: Path, protocol: dict) -> None:
    results = {item["name"]: benchmark.metrics_check(
        root / "evaluation" / item["name"] / "test/planning_metrics.json", protocol["counts"]["gt_test"])
        for item in protocol["runs"]}
    comparisons = {}
    for title, reference, candidate in COMPARISONS:
        metrics = {}
        for key in ("L2", "obj_col", "obj_box_col"):
            a = [results[f"{reference}_seed{s}"]["metrics"][key]["average"] for s in protocol["seeds"]]
            b = [results[f"{candidate}_seed{s}"]["metrics"][key]["average"] for s in protocol["seeds"]]
            deltas = [y - x for x, y in zip(a, b)]
            mean_a, mean_b = statistics.mean(a), statistics.mean(b)
            metrics[key] = dict(reference=a, candidate=b, reference_mean=mean_a, candidate_mean=mean_b,
                                reference_std=statistics.stdev(a), candidate_std=statistics.stdev(b),
                                paired_delta=deltas, delta_mean=statistics.mean(deltas),
                                relative_improvement=(mean_a-mean_b)/mean_a if mean_a else None)
        comparisons[title] = dict(reference=reference, candidate=candidate, metrics=metrics)
    benchmark.write_json(root / "comparison.json", dict(
        status="complete", scope=protocol["scope"], evaluation_world_size=8,
        protocol_sha256=digest(root / "protocol.json"), comparisons=comparisons, per_run=results,
        collision_units="fraction", l2_units="metres", official_or_closed_loop_result=False))


def run(root: Path, role: str) -> None:
    directory = root / "parallel"
    directory.mkdir(exist_ok=True)
    with (directory / f"{role}.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        benchmark.state = lambda path, **kw: state(root, role, **kw)
        try:
            protocol = verify(root, role)
            for item in protocol["runs"]:
                if item["role"] == role:
                    execute_run(root, protocol, item)
            state(root, role, status="complete", stage="role_complete")
            with (directory / "comparison.lock").open("a+") as guard:
                fcntl.flock(guard, fcntl.LOCK_EX)
                ready = all((directory / f"status_{r}.json").exists()
                            and json.loads((directory / f"status_{r}.json").read_text())["status"] == "complete"
                            for r in NODES)
                if ready:
                    summarize(root, protocol)
        except Exception as error:
            state(root, role, status="failed", stage="stopped_without_retry", error=str(error),
                  traceback=traceback.format_exc())
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--role", choices=tuple(NODES), required=True)
    args = parser.parse_args()
    run(args.root, args.role)
