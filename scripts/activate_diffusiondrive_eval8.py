"""Activate the explicitly approved uniform eight-rank evaluation amendment.

Run on the host after both coordinators reached the planned seed-1 guards and
the isolated eight-rank executions exited successfully. No containers are killed
or launched here. Existing single-rank artifacts and frozen files are retained.
"""
import argparse
import datetime
import json
from pathlib import Path
import shutil

from run_diffusiondrive_benchmark import metrics_check, write_json
from run_diffusiondrive_benchmark_arm import digest
from run_diffusiondrive_eval8_benchmark import compare_metrics


def activate(root: Path) -> dict:
    policy_path = root / "parallel/evaluation_execution.json"
    if policy_path.exists():
        raise FileExistsError("Evaluation amendment already exists; inspect instead of overwriting")
    protocol = json.loads((root / "protocol.json").read_text())
    backup = root / "attempts/eval8_cutover_20261011"
    assert digest(backup / "protocol.json") == digest(root / "protocol.json")
    assert digest(backup / "parallel_assignment.json") == digest(root / "parallel_assignment.json")
    guards = []
    executions = {}
    for arm in ("gt_only", "gt_virtual"):
        guard = root / f"logs/parallel_{arm}_seed1_train.log"
        assert json.loads(guard.read_text())["kind"] == "planned_eval8_cutover_guard"
        state = json.loads((root / "parallel" / f"status_{arm}.json").read_text())
        assert state["status"] == "failed"
        assert state["error"] == f"Unresolved previous attempt: /benchmark/logs/{guard.name}"
        assert not guard.with_suffix(".exit.json").exists()
        assert not (backup / guard.name).exists()
        guards.append(guard)
        folder = root / "parallel/eval8_qualification" / arm
        result = folder / "val_000500"
        exit_receipt = json.loads((folder / "logs/eight_rank_val_000500.exit.json").read_text())
        assert exit_receipt["returncode"] == 0 and "--nproc_per_node=8" in exit_receipt["argv"]
        assert f"/benchmark/configs/{arm}_seed0_val.py" in exit_receipt["argv"]
        assert f"/benchmark/runs/{arm}_seed0/full_iter_000500/model.pth" in exit_receipt["argv"]
        metrics = metrics_check(result / "planning_metrics.json", protocol["counts"]["gt_val"])
        collection = json.loads((result / "rank_audit/collection.json").read_text())
        assert collection["status"] == "complete" and collection["world_size"] == 8
        assert collection["ordered_indices"] == list(range(protocol["counts"]["gt_val"]))
        ranks = [json.loads((result / f"rank_audit/rank_{i}.json").read_text()) for i in range(8)]
        assert all(row["rank"] == i and row["status"] == "complete" and row["world_size"] == 8
                   for i, row in enumerate(ranks))
        assert [i for row in ranks for i in row["indices"]] == collection["ordered_indices"]
        assert [t for row in ranks for t in row["sample_tokens"]] == collection["sample_tokens"]
        assert len(set(collection["sample_tokens"])) == protocol["counts"]["gt_val"]
        scene_owner = {}
        for i, row in enumerate(ranks):
            assert row["predictions"] == len(row["indices"]) == collection["rank_counts"][i]
            for scene in row["scenes"]:
                assert scene_owner.setdefault(scene, i) == i
        executions[arm] = (folder, result, metrics, collection)

    result_root = root / "eval8"
    if result_root.exists():
        raise FileExistsError("New evaluation namespace must be empty before activation")
    receipts = {}
    for arm, (folder, result, metrics, collection) in executions.items():
        reference_path = root / f"evaluation/{arm}_seed0/val_000500/planning_metrics.json"
        reference = json.loads(reference_path.read_text())
        try:
            parity = compare_metrics(reference, metrics)
        except ValueError as error:
            parity = dict(status="not_equivalent", error=str(error),
                          reference_metrics=reference["metrics"], candidate_metrics=metrics["metrics"])
        write_json(folder / "parity.json", parity)
        receipt_path = folder / "execution_validation.json"
        write_json(receipt_path, dict(status="passed", world_size=8,
                   predictions=metrics["predictions"], eligible_samples=metrics["eligible_samples"],
                   rank_counts=collection["rank_counts"], scene_atomic=True,
                   duplicate_samples=0, missing_samples=0, single_rank_parity=parity["status"],
                   collection_sha256=digest(result / "rank_audit/collection.json"),
                   metrics_sha256=digest(result / "planning_metrics.json")))
        receipts[str(receipt_path.relative_to(root))] = digest(receipt_path)
        destination = result_root / f"evaluation/{arm}_seed0/val_000500"
        shutil.copytree(result, destination)
        name = f"eval8_{arm}_seed0_val_000500"
        for ending in (".log", ".command.json", ".exit.json"):
            target = result_root / "logs" / (name + ending)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(folder / "logs" / ("eight_rank_val_000500" + ending), target)
        write_json(destination / "adoption.json", dict(
            source=str(result), reason="Reuse already successful identical eight-rank execution",
            metrics_sha256=digest(result / "planning_metrics.json"),
            predictions_sha256=digest(result / "predictions.pkl")))

    policy = dict(status="verified", mode="uniform_eight_rank_re_evaluation", world_size=8,
                  created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  user_authorized_re_evaluation=True,
                  authorization="User chose uniform eight-card re-evaluation of seed0; no retraining",
                  single_rank_equivalence=False, historical_single_rank_results_used=False,
                  historical_results="evaluation/", active_results="eval8/evaluation/",
                  protocol_sha256=digest(root / "protocol.json"),
                  assignment_sha256=digest(root / "parallel_assignment.json"),
                  rng_policy="legacy_serial_stream_prefix_advance_v1",
                  code={name: digest(root / "code/scripts" / name) for name in (
                      "diffusiondrive_distributed_eval.py", "run_diffusiondrive_eval8_benchmark.py")},
                  launcher_sha256=digest(root / "code/scripts/launch_diffusiondrive_benchmark_arm.sh"),
                  execution_receipts=receipts)
    write_json(policy_path, policy)
    for guard in guards:
        guard.rename(backup / guard.name)
    for arm in executions:
        shutil.copy2(root / f"parallel/status_{arm}.json", backup / f"status_{arm}_before_activation.json")
    write_json(root / "active_evaluation.json", dict(
        world_size=8, results="eval8/evaluation/", amendment="parallel/evaluation_execution.json",
        historical_results="evaluation/", single_rank_results_are_historical_only=True))
    return policy


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--confirm-uniform-eight-rank", action="store_true", required=True)
    args = parser.parse_args()
    print(json.dumps(activate(args.root), indent=2))
