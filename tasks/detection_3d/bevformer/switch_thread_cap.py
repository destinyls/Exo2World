"""One authorized, checkpoint-gated runtime handoff for an exact BEVFormer arm."""

import argparse
import fcntl
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path


ARMS = ("gt_only_40k", "gt_virtual_40k")


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(dict(updated_unix=time.time(), **value), indent=2) + "\n")
    temporary.replace(path)


def complete_checkpoint(path: Path, step: int) -> dict:
    receipt = json.loads((path / "manifest.json").read_text())
    if (receipt.get("status") != "complete" or receipt.get("step") != step
            or receipt.get("world_size") != 8 or receipt.get("full_state") is not True):
        raise RuntimeError("Checkpoint receipt mismatch")
    required = ["full_state.pth", "manifest.json"] + [f"rank_{r}_rng.pth" for r in range(8)]
    sizes = {name: (path / name).stat().st_size for name in required}
    if not all(sizes.values()):
        raise RuntimeError("Empty checkpoint file")
    return sizes


def processes(root: Path, arm: str) -> list:
    found = []
    scripts = {str(root / "code/benchmark.py"),
               str(root / "parallel/benchmark_thread_cap.py")}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            command = entry.joinpath("cmdline").read_bytes().decode().strip("\0").split("\0")
            if (not scripts.intersection(command) or "--arm" not in command
                    or command[command.index("--arm") + 1] != arm
                    or "--root" not in command
                    or command[command.index("--root") + 1] != str(root / "runs")):
                continue
            start = entry.joinpath("stat").read_text().rsplit(")", 1)[1].split()[19]
            found.append(dict(pid=int(entry.name), command=command, start=start,
                              launcher="torch.distributed.run" in command))
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    return found


def validate_profile(path: Path) -> None:
    profile = json.loads(path.read_text())
    if profile.get("status") != "complete" or profile.get("device") != "cpu":
        raise RuntimeError("Missing successful input equivalence test")
    for domain in ("gt", "virtual"):
        rows = [v for v in profile["records"] if v["domain"] == domain]
        baseline = next(v for v in rows if v["threads"] == 128)
        candidate = next(v for v in rows if v["threads"] == 1)
        if (not candidate["exact_input_rng_match"]
                or candidate["median_seconds"] >= baseline["median_seconds"]):
            raise RuntimeError(f"Thread cap has no verified improvement: {domain}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--checkpoint-step", type=int, default=2000)
    args = parser.parse_args()
    root = Path(os.environ["BEVFORMER_ROOT"])
    run = root / "runs" / f"{args.arm}_seed0"
    output = root / "parallel" / f"thread_cap_{args.arm}"
    output.mkdir(exist_ok=True)
    lock = (output / "switch.lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    status = output / "status.json"
    logfile = root / "logs" / f"thread_cap_{args.arm}_seed0.log"
    if logfile.exists() or (output / "handoff.json").exists():
        raise RuntimeError("Handoff already attempted; no automatic retry")
    validate_profile(root / "parallel/input_profile_v1.json")
    checkpoint = run / f"checkpoint_{args.checkpoint_step:06d}"
    original = processes(root, args.arm)
    launchers = [p for p in original if p["launcher"]]
    if len(launchers) != 1 or len(original) != 9:
        raise RuntimeError(f"Expected exactly one launcher and eight ranks: {original}")
    launcher = launchers[0]
    if str(root / "code/benchmark.py") not in launcher["command"]:
        raise RuntimeError("Target is not the original frozen benchmark")
    if "--nproc_per_node=8" not in launcher["command"] or "--resume" in launcher["command"]:
        raise RuntimeError("Unexpected original distributed launch")
    protocol = json.loads((root / "campaign_protocol_40k_only.json").read_text())
    for name in ("benchmark.py", "data.py", "bootstrap.py"):
        if hashlib.sha256((root / "code" / name).read_bytes()).hexdigest() != protocol["code_files"][name]:
            raise RuntimeError(f"Frozen source changed: {name}")
    common = dict(arm=args.arm, checkpoint=str(checkpoint), log=str(logfile),
                  runtime_revision="opencv_threads_1", old_processes=original,
                  wrapper_sha256=hashlib.sha256(
                      (root / "parallel/benchmark_thread_cap.py").read_bytes()).hexdigest(),
                  switch_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    atomic_json(status, dict(stage="waiting_complete_checkpoint", **common))
    deadline = time.monotonic() + 3600
    while not checkpoint.exists():
        current = processes(root, args.arm)
        if not any(p["pid"] == launcher["pid"] and p["start"] == launcher["start"] for p in current):
            raise RuntimeError("Original training exited before checkpoint; no restart")
        if time.monotonic() > deadline:
            raise TimeoutError("Checkpoint wait expired; original training unchanged")
        time.sleep(2)
    sizes = complete_checkpoint(checkpoint, args.checkpoint_step)
    for name in ("manifest.json", "status.json", "config.py"):
        with (output / ("before_" + name)).open("xb") as stream:
            stream.write((run / name).read_bytes())
    current = processes(root, args.arm)
    if not any(p["pid"] == launcher["pid"] and p["start"] == launcher["start"] for p in current):
        raise RuntimeError("Original launcher identity changed; refusing signal")
    atomic_json(output / "handoff.json", dict(
        stage="planned_checkpoint_handoff", checkpoint_file_sizes=sizes,
        reason="User authorized throughput optimization; preserve full-state and frozen protocol",
        **common))
    os.kill(launcher["pid"], signal.SIGTERM)
    deadline = time.monotonic() + 90
    while processes(root, args.arm):
        if time.monotonic() > deadline:
            raise TimeoutError("Old workers have not exited; no duplicate training launched")
        time.sleep(1)
    complete_checkpoint(checkpoint, args.checkpoint_step)
    command = launcher["command"].copy()
    command[command.index(str(root / "code/benchmark.py"))] = str(root / "parallel/benchmark_thread_cap.py")
    if "--resume" in command:
        raise RuntimeError("Unexpected existing resume argument")
    command += ["--resume", str(checkpoint)]
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    command = [f"--master_port={port}" if item.startswith("--master_port=") else item
               for item in command]
    atomic_json(status, dict(stage="resuming", command=command, **common))
    begun = time.time()
    with logfile.open("x") as stream:
        child = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
        atomic_json(status, dict(stage="running", pid=child.pid, command=command, **common))
        returncode = child.wait()
    atomic_json(logfile.with_suffix(".exit.json"), dict(
        returncode=returncode, started_unix=begun, command=command, logfile=str(logfile)))
    atomic_json(status, dict(stage="complete" if returncode == 0 else "failed",
                             returncode=returncode, **common))
    raise SystemExit(returncode)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        # Preserve actionable failure evidence without retrying or changing another run.
        print(f"HANDOFF_FAILED {type(error).__name__}: {error}", flush=True)
        raise
