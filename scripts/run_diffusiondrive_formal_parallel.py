"""Execution-only third-node amendment; the frozen training protocol stays intact."""
from __future__ import annotations

import argparse
import datetime
import fcntl
import json
import os
import time
import traceback
from pathlib import Path

import run_diffusiondrive_formal_benchmark as formal
from configure_diffusiondrive_benchmark import digest
from diffusiondrive_formal_protocol import validate_protocol

NODES = {"gt_short": os.environ.get("DD_NODE_GT"), "gt_long": os.environ.get("DD_NODE_GT_LONG")}
ARMS = {"gt_short": "gt_only_10k", "gt_long": "gt_only_40k"}
GUARD = "logs/gt_only_40k_seed0_train.log"
ASSIGNMENT = "parallel/three_node_assignment.json"


def verify(root: Path, role: str) -> dict:
    if not all(NODES.values()) or len(set(NODES.values())) != len(NODES):
        raise ValueError("Set distinct DD_NODE_GT and DD_NODE_GT_LONG before a parallel run")
    assignment = json.loads((root / ASSIGNMENT).read_text())
    if assignment["node_by_role"] != NODES or os.environ.get("DD_BENCHMARK_NODE") != NODES[role]:
        raise ValueError("Third-node assignment or execution node changed")
    if assignment["protocol_sha256"] != digest(root / "protocol.json"):
        raise ValueError("Frozen protocol changed")
    if assignment["guard_sha256"] != digest(root / GUARD):
        raise ValueError("Missing delegation guard; duplicate execution is not safe")
    for name, expected in assignment["code"].items():
        if digest(root / "parallel/three_node_code" / name) != expected:
            raise ValueError(f"Amendment code changed: {name}")
    if digest(Path(__file__)) != assignment["code"][Path(__file__).name]:
        raise ValueError("Runner is not the approved amendment")
    protocol = json.loads((root / "protocol.json").read_text())
    validate_protocol(protocol)
    for folder, hashes in ((root / "configs", protocol["configs"]),
                           (root / "code/scripts", protocol["code"]),
                           (Path("/workspace/code"), protocol["base_code_sha256"])):
        for name, expected in hashes.items():
            if digest(folder / name) != expected:
                raise ValueError(f"Frozen input changed: {folder / name}")
    if digest(protocol["initialization"]["path"]) != protocol["initialization"]["sha256"]:
        raise ValueError("Stage-1 initializer changed")
    gate = json.loads((root / "preflight.json").read_text())
    if gate["status"] != "passed" or gate["protocol_sha256"] != digest(root / "protocol.json"):
        raise ValueError("Missing matching preflight")
    return protocol


def state(root: Path, role: str, **kwargs) -> None:
    value = dict(updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                 role=role, arm=ARMS[role], node=NODES[role], evaluation_world_size=8,
                 execution_assignment=ASSIGNMENT, **kwargs)
    formal.benchmark.write_json(root / "parallel" / f"status_{role}.json", value)
    print(json.dumps(value), flush=True)


def handoff(root: Path, protocol: dict) -> dict | None:
    old = json.loads((root / "parallel/status_gt.json").read_text())
    if old["status"] == "running":
        return None
    expected = f"Unresolved previous attempt: {root / GUARD}"
    if old["status"] != "failed" or old.get("error") != expected:
        raise RuntimeError(f"Unexpected original GT exit; refusing takeover: {old}")
    name = "gt_only_10k_seed0"
    for phase in ("train", "test", *(f"val_{i:06d}" for i in range(500, 10001, 500))):
        receipt = root / "logs" / f"{name}_{phase}.exit.json"
        if json.loads(receipt.read_text())["returncode"] != 0:
            raise RuntimeError(f"Cannot adopt failed phase: {receipt}")
    formal.check_checkpoint(root / "runs" / name / "full_iter_010000")
    destination = root / "evaluation" / name
    selection = json.loads((destination / "selection.json").read_text())
    if (selection["candidates"] != 20 or selection["test_used_for_selection"]
            or selection["evaluation_world_size"] != 8 or selection["rule"] != protocol["selection"]):
        raise RuntimeError("Cannot adopt a changed selection protocol")
    formal.benchmark.metrics_check(destination / "test/planning_metrics.json", protocol["counts"]["gt_test"])
    formal.check_eval_audit(destination / "test", protocol["counts"]["gt_test"])
    return dict(status="handed_off", original_state=old, adopted_run=name,
                reason="Original GT seed0 completed; long arm delegated to third node")


def command_name(role: str, name: str) -> str:
    # Leave the original guard untouched even after third-node training completes.
    return "parallel_" + name if role == "gt_long" else name


def collect(root: Path, protocol: dict) -> None:
    with (root / "parallel/comparison.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        states = {}
        for role in (*NODES, "mixed"):
            p = root / "parallel" / f"status_{role}.json"
            states[role] = json.loads(p.read_text()) if p.exists() else {"status": "pending"}
        if all(states[role]["status"] == "complete" for role in NODES):
            formal.benchmark.write_json(root / "parallel/status_gt.json", dict(
                status="complete", stage="delegated_gt_roles_complete", roles=states,
                updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
        if all(row["status"] == "complete" for row in states.values()):
            formal.summarize(root, protocol)


def run(root: Path, role: str) -> None:
    directory = root / "parallel"
    with (directory / f"{role}.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        original_command, original_state = formal.benchmark.command, formal.benchmark.state
        legacy_lock = None
        try:
            protocol = verify(root, role)
            if role == "gt_short":
                state(root, role, status="waiting", stage="waiting_original_gt_seed0")
                while (receipt := handoff(root, protocol)) is None:
                    time.sleep(60)
                legacy_lock = (directory / "gt.lock").open("a+")
                fcntl.flock(legacy_lock, fcntl.LOCK_EX)
                formal.benchmark.write_json(directory / "three_node_handoff.json", receipt)
            formal.benchmark.state = lambda path, **kwargs: state(root, role, **kwargs)
            formal.benchmark.command = lambda path, name, argv, env=None: original_command(
                path, command_name(role, name), argv, env)
            for item in protocol["runs"]:
                if item["arm"] == ARMS[role] and not (role == "gt_short" and item["seed"] == 0):
                    formal.execute_run(root, protocol, item)
            state(root, role, status="complete", stage="role_complete")
            collect(root, protocol)
        except Exception as error:
            state(root, role, status="failed", stage="stopped_without_retry", error=str(error),
                  traceback=traceback.format_exc())
            raise
        finally:
            formal.benchmark.command, formal.benchmark.state = original_command, original_state
            if legacy_lock is not None:
                legacy_lock.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--role", choices=tuple(NODES), required=True)
    args = parser.parse_args()
    run(args.root, args.role)
