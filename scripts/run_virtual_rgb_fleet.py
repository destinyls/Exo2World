#!/usr/bin/env python3
"""Render every Condition before starting any Virtual RGB fleet inference."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import time

import build_virtual_rgb_dataset as builder

EXECUTION_MODE = "condition_then_generation"
STAGES = ("conditions", "generation")


class LockBusyError(RuntimeError):
    pass


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def load_config(path: Path) -> dict:
    config = builder.load_config(path)
    config.setdefault("execution_mode", EXECUTION_MODE)
    if config["execution_mode"] != EXECUTION_MODE:
        raise ValueError("Full fleets require the global Condition-then-generation barrier")
    nodes = config.get("nodes", [])
    if (len(nodes) not in (1, 2) or len({node["host"] for node in nodes}) != len(nodes)
            or len({node["hostname"] for node in nodes}) != len(nodes)
            or config["devices"] != [str(index) for index in range(8)]):
        raise ValueError("Fleet requires one or two distinct hosts/hostnames and devices 0 through 7")
    pilot = Path(config["validated_pilot_root"])
    if not pilot.is_absolute() or pilot.parent not in builder.reuse_work_roots(config):
        raise ValueError("Validated pilot must belong to one of the absolute reused work roots")
    config["validated_pilot_root"] = str(pilot.resolve())
    return config


def make_plan(rows: list[dict], config: dict, input_sha256: str) -> dict:
    tokens = [row["scene_token"] for row in rows]
    if not rows or len(tokens) != len(set(tokens)):
        raise ValueError("Scenes must be nonempty and unique")
    workers = []
    worker_count = len(config["nodes"]) * 8
    for index in range(worker_count):
        workers.append({"id": index, "node_index": index // 8,
                        "host": config["nodes"][index // 8]["host"], "device": str(index % 8),
                        "scene_tokens": tokens[index::worker_count]})
    return {"schema_version": 2, "execution_mode": EXECUTION_MODE, "input_sha256": input_sha256,
            "source_scene_count": len(rows), "source_sample_count": len(rows) * 81,
            "generated_image_count": len(rows) * 81 * 4, "workers": workers, "scenes": rows}


@contextmanager
def owned_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise LockBusyError(f"An active coordinator or child owns {path}") from error
        # Do not explicitly unlock: inherited child descriptors must retain ownership.
        yield handle


def fleet_inputs(config: dict) -> dict:
    inputs = builder.seal_inputs(config)
    inputs["files_sha256"][str(Path(__file__).resolve())] = builder.sha256(Path(__file__).resolve())
    inputs.pop("sha256")
    inputs["sha256"] = digest(inputs)
    return inputs


def verify_receipt(receipt: dict, count: int) -> None:
    if (receipt.get("status") != "complete" or receipt.get("scene_count") != count
            or receipt.get("sample_count") != count * 81
            or receipt.get("generated_image_count") != count * 324
            or receipt.get("verified_generated_image_checksums") != count * 324
            or receipt.get("devkit_check") is not True):
        raise ValueError("Dataset receipt does not prove the expected complete coverage and devkit check")


def prepare(config: dict, accept_pilot: bool) -> dict:
    if not accept_pilot:
        raise ValueError("Full processing requires explicit --accept-pilot operator authorization")
    work = Path(config["work_root"])
    with owned_lock(work / "prepare.lock"):
        if (work / "prepared.json").exists():
            return load_prepared(config)[0]
        if Path(config["output_root"]).exists():
            raise FileExistsError("Published output already exists; refusing to take ownership")
        inputs = fleet_inputs(config)
        builder.preflight(config, inputs)
        pilot_root = Path(config["validated_pilot_root"])
        saved_receipt = json.loads((pilot_root / "validation_receipt.json").read_text())
        verify_receipt(saved_receipt, 6)
        receipt = builder.validate_generated_rgb_dataset(pilot_root)
        verify_receipt(receipt, 6)
        rows = builder.catalog(builder.load_tables(builder.MetadataSource(Path(config["source_root"]), "v1.0-trainval")))
        if len(rows) != 840:
            raise ValueError("This campaign requires precisely the 840 retained source scenes")
        plan = make_plan(rows, config, inputs["sha256"])
        builder.write_json(work / "inputs.json", inputs)
        builder.write_json(work / "plan.json", plan)
        prepared = {"status": "prepared", "input_sha256": inputs["sha256"], "plan_sha256": digest(plan),
                    "prepared_at": time.time(), "validated_pilot_root": str(pilot_root),
                    "pilot_receipt_sha256": builder.sha256(pilot_root / "validation_receipt.json"),
                    "operator_authorized_full_processing": True, "visual_quality_claim": "not_automatically_accepted"}
        builder.write_json(work / "prepared.json", prepared)
        builder.write_json(work / "status.json", {"status": "prepared", "target_scenes": len(rows),
                                                   "condition_complete_scenes": 0, "complete_scenes": 0,
                                                   "execution_mode": EXECUTION_MODE, "updated_at": time.time()})
        return prepared


def load_prepared(config: dict) -> tuple[dict, dict]:
    work = Path(config["work_root"])
    prepared = json.loads((work / "prepared.json").read_text())
    inputs = json.loads((work / "inputs.json").read_text())
    if inputs["config"] != config or prepared["input_sha256"] != inputs["sha256"]:
        raise ValueError("Configuration changed; use a new isolated run")
    unsigned = dict(inputs)
    unsigned.pop("sha256")
    if digest(unsigned) != inputs["sha256"]:
        raise ValueError("Sealed input record changed")
    for path, expected in inputs["files_sha256"].items():
        if builder.sha256(Path(path)) != expected:
            raise ValueError(f"Sealed source/code/model manifest changed: {path}")
    plan = json.loads((work / "plan.json").read_text())
    if digest(plan) != prepared["plan_sha256"] or plan != make_plan(plan["scenes"], config, inputs["sha256"]):
        raise ValueError("Sealed fleet plan changed")
    return prepared, plan


def worker_path(work: Path, worker_id: int, stage: str) -> Path:
    return work / f"{'condition_' if stage == 'conditions' else ''}worker{worker_id:02d}.json"


def require_condition_gate(config: dict, plan: dict) -> dict:
    path = Path(config["work_root"]) / "condition_stage_completed.json"
    if not path.is_file():
        raise RuntimeError("All Conditions must be verified and sealed before any Video Generation")
    gate = json.loads(path.read_text())
    signatures = gate.get("scenes", [])
    expected = [row["scene_token"] for row in plan["scenes"]]
    unsigned = dict(gate)
    unsigned.pop("sha256", None)
    if (gate.get("status") != "complete" or gate.get("execution_mode") != EXECUTION_MODE
            or gate.get("input_sha256") != plan["input_sha256"] or gate.get("plan_sha256") != digest(plan)
            or gate.get("scene_count") != len(expected)
            or [row["scene_token"] for row in signatures] != expected or gate.get("sha256") != digest(unsigned)):
        raise ValueError("Condition barrier does not match the complete sealed scene/input plan")
    return gate


def run_worker(config: dict, assignment: dict, scenes: dict, lock_fd: int, stage: str, plan: dict) -> dict:
    if stage not in STAGES:
        raise ValueError("Unknown fleet stage")
    signatures = {}
    if stage == "generation":
        signatures = {row["scene_token"]: row for row in require_condition_gate(config, plan)["scenes"]}
    path = worker_path(Path(config["work_root"]), assignment["id"], stage)
    state = {"worker_id": assignment["id"], "host": assignment["host"], "hostname": socket.gethostname(),
             "device": assignment["device"], "pid": os.getpid(), "status": "running", "stage": stage,
             "assigned_scenes": len(assignment["scene_tokens"]), "completed": [], "failed": {}, "started_at": time.time()}

    def save() -> None:
        state["updated_at"] = time.time()
        builder.write_json(path, state)

    save()
    for token in assignment["scene_tokens"]:
        state.update(current_scene=token, scene_started_at=time.time())
        save()
        try:
            if stage == "conditions":
                builder.build_condition(config, scenes[token], assignment["device"], lock_fd)
            else:
                if builder.condition_signature(config, scenes[token], verify_files=False) != signatures[token]:
                    raise ValueError("Condition receipt changed after the global barrier")
                entry = builder.generate_scene(config, scenes[token], assignment["device"], lock_fd)
                if entry["scene_token"] != token or entry["frame_tokens"] != scenes[token]["sample_tokens"]:
                    raise ValueError("Generated scene does not match its assignment")
            state["completed"].append(token)
        except Exception as error:
            state["failed"][token] = str(error)
        save()
    state.update(status="failed" if state["failed"] else "complete", current_scene=None, finished_at=time.time())
    save()
    return state


def seal_conditions(config: dict, plan: dict) -> dict:
    work = Path(config["work_root"])
    with owned_lock(work / "condition_barrier.lock"):
        path = work / "condition_stage_completed.json"
        if path.exists():
            return require_condition_gate(config, plan)
        state = phase_progress(config, plan, "conditions")
        if (state["failed_scenes"] or state["complete_scenes"] != len(plan["scenes"])
                or any(worker["status"] != "complete" for worker in state["workers"])):
            raise RuntimeError("Condition stage incomplete or failed; Video Generation remains blocked")
        builder.write_json(work / "condition_validation_status.json",
                           {"status": "verifying", "verified_scenes": 0, "target_scenes": len(plan["scenes"])})
        signatures = []
        try:
            for scene in plan["scenes"]:
                signatures.append(builder.condition_signature(config, scene))
                builder.write_json(work / "condition_validation_status.json",
                                   {"status": "verifying", "verified_scenes": len(signatures),
                                    "target_scenes": len(plan["scenes"]), "updated_at": time.time()})
        except Exception as error:
            builder.write_json(work / "condition_validation_status.json",
                               {"status": "failed", "verified_scenes": len(signatures), "error": str(error),
                                "scene_token": scene["scene_token"], "updated_at": time.time()})
            raise
        gate = {"schema_version": 1, "status": "complete", "execution_mode": EXECUTION_MODE,
                "input_sha256": plan["input_sha256"], "plan_sha256": digest(plan),
                "scene_count": len(signatures), "scenes": signatures, "verified_at": time.time()}
        gate["sha256"] = digest(gate)
        builder.write_json(path, gate)
        builder.write_json(work / "condition_validation_status.json",
                           {"status": "complete", "verified_scenes": len(signatures), "updated_at": time.time()})
        return gate


def wait_for_conditions(config: dict, plan: dict, poll_seconds: int) -> None:
    work = Path(config["work_root"])
    while True:
        if (work / "condition_stage_completed.json").exists():
            require_condition_gate(config, plan)
            return
        state = phase_progress(config, plan, "conditions")
        if all(worker["status"] in ("complete", "failed", "fatal") for worker in state["workers"]):
            if state["failed_scenes"] or state["complete_scenes"] != len(plan["scenes"]):
                raise RuntimeError("A fleet Condition failed; no Video Generation will start")
            try:
                seal_conditions(config, plan)
            except LockBusyError:
                pass  # Another node is validating the global barrier.
            else:
                return
        time.sleep(poll_seconds)


def run_node(config: dict, node_index: int, stage: str = "all", poll_seconds: int = 60) -> dict:
    if stage not in (*STAGES, "all"):
        raise ValueError("Unknown node stage")
    if node_index not in range(len(config["nodes"])) or socket.gethostname() != config["nodes"][node_index]["hostname"]:
        raise ValueError("Node identity does not match the sealed assignment")
    _, plan = load_prepared(config)
    assignments = [row for row in plan["workers"] if row["node_index"] == node_index]
    scenes = {row["scene_token"]: row for row in plan["scenes"]}
    work = Path(config["work_root"])
    with ExitStack() as stack:
        stack.enter_context(owned_lock(work / f"node{node_index}.lock"))
        # Acquire the entire node before spawning children, including retained children after a crash.
        locks = {row["id"]: stack.enter_context(owned_lock(work / "locks" / f"worker{row['id']:02d}.lock"))
                 for row in assignments}
        for phase in STAGES if stage == "all" else (stage,):
            if phase == "generation":
                if stage == "all":
                    wait_for_conditions(config, plan, poll_seconds)
                else:
                    require_condition_gate(config, plan)
            failures = []
            with ThreadPoolExecutor(max_workers=8) as pool:
                futures = {pool.submit(run_worker, config, row, scenes, locks[row["id"]].fileno(), phase, plan): row
                           for row in assignments}
                for future in as_completed(futures):
                    row = futures[future]
                    try:
                        state = future.result()
                        if state["status"] == "failed":
                            failures.append(row["id"])
                    except Exception as error:
                        failures.append(row["id"])
                        builder.write_json(worker_path(work, row["id"], phase),
                                           {"worker_id": row["id"], "stage": phase, "status": "fatal",
                                            "error": str(error), "updated_at": time.time()})
            receipt = {"node_index": node_index, "stage": phase, "status": "failed" if failures else "complete",
                       "failed_workers": failures, "finished_at": time.time()}
            builder.write_json(work / f"node{node_index}.{phase}.completed.json", receipt)
            if failures:
                break
        if receipt["stage"] == "generation" or receipt["status"] == "failed":
            builder.write_json(work / f"node{node_index}.completed.json", receipt)
        return receipt


def phase_progress(config: dict, plan: dict, stage: str) -> dict:
    work = Path(config["work_root"])
    completed, failures, workers = set(), {}, []
    for assignment in plan["workers"]:
        path = worker_path(work, assignment["id"], stage)
        state = json.loads(path.read_text()) if path.exists() else {"worker_id": assignment["id"], "stage": stage, "status": "waiting"}
        if not set(state.get("completed", [])).issubset(assignment["scene_tokens"]):
            raise ValueError("Worker completion lies outside its sealed assignment")
        completed.update(state.get("completed", []))
        failures.update(state.get("failed", {}))
        if state["status"] == "fatal":
            failures[f"worker{assignment['id']:02d}"] = state["error"]
        workers.append(state)
    return {"target_scenes": len(plan["scenes"]), "complete_scenes": len(completed),
            "failed_scenes": failures, "workers": workers, "output": config["output_root"], "updated_at": time.time()}


def progress(config: dict, plan: dict) -> dict:
    conditions = phase_progress(config, plan, "conditions")
    generation = phase_progress(config, plan, "generation")
    gate_path = Path(config["work_root"]) / "condition_stage_completed.json"
    gate_complete = gate_path.exists()
    if gate_complete:
        require_condition_gate(config, plan)
    generation_started = any(worker["status"] != "waiting" for worker in generation["workers"])
    if generation_started and not gate_complete:
        raise ValueError("Generation worker exists without the global Condition barrier")
    status = "generating" if generation_started else "ready_for_generation" if gate_complete else "rendering_conditions"
    if not gate_complete and conditions["complete_scenes"] == len(plan["scenes"]):
        status = "verifying_conditions"
    validation = Path(config["work_root"]) / "condition_validation_status.json"
    validation_state = json.loads(validation.read_text()) if validation.exists() else None
    if (validation_state and validation_state["status"] == "failed" and not gate_complete
            and all(worker["status"] in ("complete", "failed", "fatal") for worker in conditions["workers"])):
        status = "condition_validation_failed"
    return dict(generation, status=status, execution_mode=EXECUTION_MODE,
                condition_complete_scenes=conditions["complete_scenes"], condition_workers=conditions["workers"],
                condition_failed_scenes=conditions["failed_scenes"], condition_gate_complete=gate_complete,
                condition_validation=validation_state)


def complete_entries(config: dict, plan: dict) -> list[dict]:
    entries = []
    for scene in plan["scenes"]:
        path = Path(config["work_root"]) / "scenes" / scene["scene_token"] / "generation_completed.json"
        entry = json.loads(path.read_text())
        if (entry["scene_token"] != scene["scene_token"] or entry["frame_tokens"] != scene["sample_tokens"]
                or entry["sample_data_tokens"] != scene["sample_data_tokens"]
                or entry["checkpoint"] != config["checkpoint"] or entry["prompt"] != config["prompt"]
                or entry["seed"] != 43 or entry["num_inference_steps"] != 50 or entry["prompt_condition"] != "on"):
            raise ValueError("Scene receipt does not match the sealed frame/model/prompt contract")
        builder.verify_native(entry)
        entries.append(entry)
    return entries


def supervise(config: dict, poll_seconds: int = 60) -> dict:
    _, plan = load_prepared(config)
    work = Path(config["work_root"])
    with owned_lock(work / "export.lock"):
        try:
            while True:
                state = progress(config, plan)
                builder.write_json(work / "status.json", state)
                if state["status"] == "condition_validation_failed":
                    raise RuntimeError(f"Global Condition validation failed: {state['condition_validation']['error']}")
                if (state["condition_failed_scenes"] and all(worker["status"] in ("complete", "failed", "fatal")
                                                            for worker in state["condition_workers"])):
                    raise RuntimeError("Condition stage failed; preserving artifacts without inference or publication")
                if all(worker["status"] in ("complete", "failed", "fatal") for worker in state["workers"]):
                    break
                time.sleep(poll_seconds)
            if state["failed_scenes"] or state["complete_scenes"] != len(plan["scenes"]):
                raise RuntimeError("Fleet incomplete or failed; preserving all artifacts without publication")
            state.update(status="verifying_generated_frames", updated_at=time.time())
            builder.write_json(work / "status.json", state)
            # Recheck source and snapshot once more before publication, not once per scene.
            load_prepared(config)
            entries = complete_entries(config, plan)
            manifest = work / "full_generation_manifest.jsonl"
            content = "".join(json.dumps(entry, sort_keys=True) + "\n" for entry in entries)
            if manifest.exists() and manifest.read_text() != content:
                raise ValueError("Previously sealed generation manifest changed")
            manifest.write_text(content)
            state.update(status="exporting", updated_at=time.time())
            builder.write_json(work / "status.json", state)
            output = Path(config["output_root"])
            if output.exists():
                provenance = json.loads((output / "provenance.json").read_text())
                if provenance["source_manifest_sha256"] != builder.sha256(manifest):
                    raise FileExistsError("Published output belongs to a different generation manifest")
            else:
                builder.export_generated_rgb_dataset(builder.ExportConfig(
                    source_root=Path(config["source_root"]), manifest_path=manifest,
                    output_root=output, copy_occ_data=True, rebuild_infos=True, resume=True))
            state.update(status="validating_publication", updated_at=time.time())
            builder.write_json(work / "status.json", state)
            receipt = builder.validate_generated_rgb_dataset(output)
            verify_receipt(receipt, len(plan["scenes"]))
            state.update(status="complete", validation=receipt, finished_at=time.time(), updated_at=time.time())
            builder.write_json(work / "status.json", state)
            return state
        except Exception as error:
            existing = json.loads((work / "status.json").read_text()) if (work / "status.json").exists() else {}
            existing.update(status="failed", error=str(error), updated_at=time.time())
            builder.write_json(work / "status.json", existing)
            raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "node", "seal-conditions", "supervise", "status"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--accept-pilot", action="store_true")
    parser.add_argument("--node-index", type=int)
    parser.add_argument("--stage", choices=(*STAGES, "all"), default="all")
    parser.add_argument("--poll-seconds", type=int, default=60)
    args = parser.parse_args()
    if args.action in ("node", "supervise") and args.poll_seconds < 10:
        parser.error("Polling interval must be at least ten seconds")
    if args.action == "node" and args.node_index is None:
        parser.error("node requires --node-index")
    config = load_config(args.config)
    if args.action == "prepare":
        result = prepare(config, args.accept_pilot)
    elif args.action == "node":
        result = run_node(config, args.node_index, args.stage, args.poll_seconds)
        if result["status"] != "complete":
            raise RuntimeError(f"Node failed; see node{args.node_index}.completed.json and worker receipts")
    elif args.action == "seal-conditions":
        _, plan = load_prepared(config)
        result = seal_conditions(config, plan)
    elif args.action == "supervise":
        result = supervise(config, args.poll_seconds)
    else:
        work = Path(config["work_root"])
        plan = json.loads((work / "plan.json").read_text())
        result = progress(config, plan)
        if (work / "status.json").exists():
            saved = json.loads((work / "status.json").read_text())
            if saved.get("status") in ("verifying_generated_frames", "exporting", "validating_publication", "complete", "failed"):
                result.update(status=saved["status"], validation=saved.get("validation"), error=saved.get("error"))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
