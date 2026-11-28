"""Plan or explicitly execute sequential, isolated E2E jobs on one assigned host.

Native experiment coordinators retain ownership of qualification, checkpoints,
sampling and evaluation. This module never imports a model's plugin or uses SSH.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import signal
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = Path(__file__).with_name("registry.json")
IDENTIFIER = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]*\Z")
VISIBLE_DEVICES = ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def source_path(relative: str) -> Path:
    path = (ROOT / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(ROOT):
        raise ValueError(f"Source path escapes repository: {relative}")
    return path


def build_plan(spec: dict, registry: dict | None = None) -> dict:
    registry = read_json(REGISTRY) if registry is None else registry
    if spec.get("schema_version") != 1 or set(spec) != {"schema_version", "jobs"}:
        raise ValueError("Expected schema_version=1 and jobs")
    if not isinstance(spec["jobs"], list) or not spec["jobs"]:
        raise ValueError("jobs must be a nonempty list")
    jobs, names = [], set()
    for job in spec["jobs"]:
        required = {"id", "model", "entry", "protocol", "python", "devices", "args"}
        if not isinstance(job, dict) or set(job) != required:
            raise ValueError(f"Each job must contain exactly {sorted(required)}")
        name = job["id"]
        if not isinstance(name, str) or not IDENTIFIER.fullmatch(name) or name in names:
            raise ValueError("Job IDs must be unique, simple names")
        names.add(name)
        model = registry["models"].get(job["model"])
        if model is None or job["entry"] not in model["entries"]:
            raise ValueError(f"Unsupported model/entry: {job['model']}/{job['entry']}")
        if job["protocol"] not in model["protocols"]:
            raise ValueError(f"{job['model']} has no adapter for {job['protocol']}")
        entry = model["entries"][job["entry"]]
        if job["protocol"] not in entry.get("protocols", model["protocols"]):
            raise ValueError(f"{job['model']}/{job['entry']} has no adapter for {job['protocol']}")
        devices = job["devices"]
        if (not isinstance(devices, list) or len(devices) != entry["devices"]
                or any(type(device) is not int or device < 0 for device in devices)
                or len(set(devices)) != len(devices)):
            raise ValueError(f"{name} requires {entry['devices']} distinct nonnegative device indices")
        python = Path(job["python"])
        # Do not resolve a venv interpreter symlink: that would lose the venv.
        if not python.is_absolute():
            raise ValueError("python must be an absolute path to the model environment")
        args = job["args"]
        if not isinstance(args, list) or not args or any(not isinstance(arg, str) or "\0" in arg for arg in args):
            raise ValueError("args must be a nonempty array of strings, not a shell command")
        if any(arg == "--launcher" or arg.startswith("--launcher=") for arg in args):
            raise ValueError("launcher is managed by the entry; do not override it")
        script, cwd = source_path(entry["script"]), source_path(entry["cwd"])
        if not script.is_file() or not cwd.is_dir():
            raise FileNotFoundError(f"{name}: source not installed; see {model['guide']}")
        command = [str(python)]
        if entry["torchrun"]:
            command += ["-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={len(devices)}"]
        command += [str(script), *args]
        if entry["torchrun"]:
            command += ["--launcher", "pytorch"]
        elif job["entry"] == "evaluate":
            command += ["--launcher", "none"]
        environment = {key: ",".join(map(str, devices)) for key in VISIBLE_DEVICES}
        environment["PYTHONPATH"] = os.pathsep.join([str(cwd), *(str(source_path(p)) for p in entry["pythonpath"])])
        # Record small explicit input files without opening large checkpoints.
        inputs = {}
        for arg in args:
            path = Path(arg)
            if path.is_absolute() and path.is_file() and path.suffix in {".py", ".json", ".yaml", ".yml"}:
                if path.stat().st_size < 20 * 1024 * 1024:
                    inputs[str(path)] = sha256(path)
        jobs.append({**job, "command": command, "cwd": str(cwd), "env": environment,
                     "entry_sha256": sha256(script), "input_sha256": inputs})
    return {"schema_version": 1, "created_at": timestamp(), "registry_sha256": sha256(REGISTRY),
            "mode": "sequential_on_one_host", "jobs": jobs,
            "result_scope": "Process exit only; native selection/test receipts determine experiment completion"}


def write_new(path: Path, value: dict) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def validate_execution(plan: dict, output: Path) -> None:
    if output.exists():
        raise FileExistsError("Use a new batch output directory; no implicit retry/resume")
    for folder in ("tasks", "scripts", "reproductions", "models"):
        if output.is_relative_to(ROOT / folder):
            raise ValueError("Batch outputs must be outside source directories")
    if sha256(REGISTRY) != plan["registry_sha256"]:
        raise ValueError("Registry changed after planning")
    for job in plan["jobs"]:
        python = Path(job["python"])
        if not python.is_file() or not os.access(python, os.X_OK):
            raise ValueError(f"Python environment is unavailable: {python}")
        script = source_path(read_json(REGISTRY)["models"][job["model"]]["entries"][job["entry"]]["script"])
        if sha256(script) != job["entry_sha256"]:
            raise ValueError(f"Entrypoint changed after planning: {job['id']}")
        for path, digest in job["input_sha256"].items():
            if sha256(Path(path)) != digest:
                raise ValueError(f"Input configuration changed after planning: {path}")


def run_child(job: dict, log: Path) -> int:
    environment = dict(os.environ)
    # Never inherit another model's plugin path or a parent distributed rank.
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT",
                "ROCR_VISIBLE_DEVICES"):
        environment.pop(key, None)
    environment.update(job["env"])
    with log.open("xb") as stream:
        process = subprocess.Popen(job["command"], cwd=job["cwd"], env=environment,
                                   stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return process.wait()
        except BaseException:
            # Only children launched by this invocation are signalled.
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            raise


def execute(plan: dict, output: Path) -> int:
    output = output.resolve()
    validate_execution(plan, output)
    locks = []
    lock_root = Path(tempfile.gettempdir()) / f"geniedrive-e2e-{os.getuid()}"
    lock_root.mkdir(mode=0o700, exist_ok=True)
    try:
        # Cooperating launchers cannot overlap devices, even with different run dirs.
        for device in sorted({d for job in plan["jobs"] for d in job["devices"]}):
            lock = (lock_root / f"device-{device}.lock").open("a")
            locks.append(lock)
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError(f"Device {device} is reserved by another E2E batch") from error
        output.mkdir(parents=True, exist_ok=False)
        write_new(output / "plan.json", plan)
        results = []
        try:
            for job in plan["jobs"]:
                destination = output / job["id"]
                destination.mkdir()
                write_new(destination / "started.json", {"started_at": timestamp(), "job": job})
                code = run_child(job, destination / "process.log")
                result = {"id": job["id"], "returncode": code, "finished_at": timestamp()}
                write_new(destination / "exit.json", result)
                results.append(result)
                if code:
                    break
        except BaseException as error:
            write_new(output / "result.json", {"status": "interrupted", "error": str(error), "jobs": results,
                                               "finished_at": timestamp()})
            raise
        success = len(results) == len(plan["jobs"]) and all(row["returncode"] == 0 for row in results)
        write_new(output / "result.json", {"status": "processes_completed" if success else "failed",
                                           "jobs": results, "finished_at": timestamp(),
                                           "result_scope": plan["result_scope"]})
        return 0 if success else 1
    finally:
        for lock in locks:
            lock.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("list", help="List model capabilities without importing ML dependencies")
    plan_parser = commands.add_parser("plan", help="Validate and print a batch; never starts training")
    plan_parser.add_argument("--spec", required=True, type=Path)
    plan_parser.add_argument("--output", type=Path, help="Optional new JSON path; parent must exist")
    run_parser = commands.add_parser("run", help="Explicitly launch a batch in this host/environment")
    run_parser.add_argument("--spec", required=True, type=Path)
    run_parser.add_argument("--output-dir", required=True, type=Path)
    run_parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.action == "list":
        print(json.dumps(read_json(REGISTRY), indent=2))
        return
    plan = build_plan(read_json(args.spec))
    if args.action == "plan":
        if args.output:
            write_new(args.output, plan)
        else:
            print(json.dumps(plan, indent=2))
    else:
        if not args.execute:
            parser.error("run requires --execute; use plan for a read-only preview")
        raise SystemExit(execute(plan, args.output_dir))


if __name__ == "__main__":
    main()
