"""Durable, fail-closed preparation, paired training and held-out evaluation."""
import argparse
import datetime
import fcntl
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import traceback


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def state(root, **kwargs):
    value = dict(updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), **kwargs)
    write_json(root / "status.json", value)
    print(json.dumps(value), flush=True)


def command(root, name, argv, env=None):
    log = root / "logs" / (name + ".log")
    receipt = root / "logs" / (name + ".exit.json")
    if receipt.exists():
        old = json.loads(receipt.read_text())
        if old["returncode"] != 0:
            raise RuntimeError(f"Previous failure requires diagnosis, not silent retry: {receipt}")
        return
    if log.exists():
        raise RuntimeError(f"Unresolved previous attempt: {log}")
    log.parent.mkdir(parents=True, exist_ok=True)
    state(root, stage=name, status="running", log=str(log))
    with log.open("x") as stream:
        child = subprocess.Popen(argv, stdout=stream, stderr=subprocess.STDOUT,
                                 cwd="/workspace/code", env=env)
        write_json(log.with_suffix(".command.json"), dict(argv=argv, pid=child.pid, log=str(log)))
        result = child.wait()
    write_json(receipt, dict(returncode=result, argv=argv))
    if result:
        raise RuntimeError(f"Stage {name} exited {result}; see {log}")


def metrics_check(path, expected_count):
    metric = json.loads(path.read_text())
    assert metric["status"] == "complete"
    assert metric["predictions"] == metric["dataset_samples"] == expected_count
    assert metric["eligible_samples"] == expected_count // 17 * 11
    for value in metric["metrics"].values():
        assert math.isfinite(value["average"])
    return metric


def summarize(root, protocol):
    results = {}
    for run in protocol["runs"]:
        path = root / "evaluation" / run["name"] / "test/planning_metrics.json"
        results[run["name"]] = metrics_check(path, protocol["counts"]["gt_test"])
    comparison = {}
    for metric in ("L2", "obj_col", "obj_box_col"):
        a = [results[f"gt_only_seed{s}"]["metrics"][metric]["average"] for s in protocol["seeds"]]
        b = [results[f"gt_virtual_seed{s}"]["metrics"][metric]["average"] for s in protocol["seeds"]]
        delta = [y-x for x, y in zip(a, b)]
        mean_a, mean_b = statistics.mean(a), statistics.mean(b)
        comparison[metric] = dict(gt_only=a, gt_virtual=b, paired_delta_mixed_minus_gt=delta,
                                 gt_mean=mean_a, mixed_mean=mean_b,
                                 gt_sample_std=statistics.stdev(a), mixed_sample_std=statistics.stdev(b),
                                 mean_delta=statistics.mean(delta),
                                 relative_improvement=(mean_a-mean_b)/mean_a if mean_a else None,
                                 lower_is_better=True)
    write_json(root / "comparison.json", dict(status="complete", scope=protocol["scope"],
                                             comparisons=comparison, per_run=results))
    lines = ["# DiffusionDrive GT / GT+Virtual", "", protocol["scope"], "",
             "Equal compute, unequal GT exposure; 3 paired seeds. Lower is better.", "",
             "| Metric | GT mean +/- std | Mixed mean +/- std | Mixed - GT |",
             "| --- | --- | --- | --- |"]
    for key, row in comparison.items():
        lines.append(f"| {key} | {row['gt_mean']:.6f} +/- {row['gt_sample_std']:.6f} | "
                     f"{row['mixed_mean']:.6f} +/- {row['mixed_sample_std']:.6f} | {row['mean_delta']:+.6f} |")
    lines.extend(["", "L2 is metres. Collision values are fractions, not percentages.",
                  "Pointwise and horizon metrics are retained in comparison.json.",
                  "This does not establish official nuScenes or closed-loop improvement.",
                  "Generator holdout provenance is not independently verified."])
    (root / "COMPARISON.md").write_text("\n".join(lines) + "\n")


def run(root):
    lock = (root / "coordinator.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    scripts = root / "code/scripts"
    python = sys.executable
    datasets = Path(os.environ["DD_DATASETS"])
    try:
        command(root, "prepare", [python, str(scripts / "diffusiondrive_benchmark_data.py"),
                "--gt", str(datasets / "gt_vehicle_nuscenes_1280x704"),
                "--virtual", str(datasets / "virtual_vehicle_nuscenes_rgb"),
                "--output", str(root / "infos"), "--native-cache", "/prior_benchmark/infos"])
        command(root, "configure", [python, str(scripts / "configure_diffusiondrive_benchmark.py"),
                "--root", str(root)])
        protocol = json.loads((root / "protocol.json").read_text())
        from configure_diffusiondrive_benchmark import digest
        for name, expected in protocol["configs"].items():
            assert digest(root / "configs" / name) == expected
        for name, expected in protocol["code"].items():
            assert digest(scripts / name) == expected
        assert digest(protocol["initialization"]["path"]) == protocol["initialization"]["sha256"]
        command(root, "preflight", [python, str(scripts / "check_diffusiondrive_benchmark.py"),
                "--root", str(root)])
        assert json.loads((root / "preflight.json").read_text())["status"] == "passed"
        for item in protocol["runs"]:
            command(root, item["name"] + "_train", [python, "-m", "torch.distributed.run",
                    "--nproc_per_node=8", "--master_port=29751", "tools/train.py", item["config"],
                    "--launcher", "pytorch", "--deterministic", "--no-validate", "--seed", str(item["seed"]),
                    "--work-dir", item["work_dir"]])
            candidates = []
            for iteration in range(500, protocol["iterations"]+1, 500):
                checkpoint = Path(item["work_dir"]) / f"full_iter_{iteration:06d}/model.pth"
                assert checkpoint.is_file() and checkpoint.stat().st_size > 0, checkpoint
                destination = root / "evaluation" / item["name"] / f"val_{iteration:06d}"
                destination.mkdir(parents=True, exist_ok=True)
                environment = dict(os.environ, HIP_VISIBLE_DEVICES="0", CUDA_VISIBLE_DEVICES="0",
                                   DD_PLANNING_METRICS_FILE=str(destination / "planning_metrics.json"))
                command(root, item["name"] + f"_val_{iteration:06d}",
                        [python, "-m", "torch.distributed.run", "--nproc_per_node=1", "--master_port=29752",
                         "tools/test.py", item["evaluation_configs"]["val"], str(checkpoint),
                         "--launcher", "pytorch", "--seed", str(item["seed"]), "--deterministic",
                         "--eval", "bbox", "--out", str(destination / "predictions.pkl")], environment)
                metric = metrics_check(destination / "planning_metrics.json", protocol["counts"]["gt_val"])
                candidates.append((metric["metrics"]["L2"]["average"], iteration, str(checkpoint)))
            score, iteration, checkpoint = min(candidates)
            destination = root / "evaluation" / item["name"] / "test"
            destination.mkdir(parents=True, exist_ok=True)
            write_json(destination.parent / "selection.json", dict(validation_l2=score, iteration=iteration,
                       checkpoint=checkpoint, rule=protocol["selection"], test_used_for_selection=False))
            environment = dict(os.environ, HIP_VISIBLE_DEVICES="0", CUDA_VISIBLE_DEVICES="0",
                               DD_PLANNING_METRICS_FILE=str(destination / "planning_metrics.json"))
            command(root, item["name"] + "_test", [python, "-m", "torch.distributed.run",
                    "--nproc_per_node=1", "--master_port=29752", "tools/test.py",
                    item["evaluation_configs"]["test"], checkpoint, "--launcher", "pytorch",
                    "--seed", str(item["seed"]), "--deterministic", "--eval", "bbox",
                    "--out", str(destination / "predictions.pkl")], environment)
            metrics_check(destination / "planning_metrics.json", protocol["counts"]["gt_test"])
        summarize(root, protocol)
        state(root, status="complete", stage="comparison", results=str(root / "comparison.json"))
    except Exception as error:
        state(root, status="failed", stage="stopped_without_retry", error=str(error),
              traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    run(parser.parse_args().root)
