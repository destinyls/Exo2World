"""Qualify CPU prefetch, then launch one bounded Mixed fine-tuning run."""

import argparse
import fcntl
import json
import os
import socket
import sys
import time
from pathlib import Path

from benchmark import write_json
from continuation_protocol import prefetch_gate
from launch import execute


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("profile", "train"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--infos", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    (root / "logs").mkdir(exist_ok=True)
    with (root / "launch.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        command = [sys.executable, "-m", "torch.distributed.run", "--master_addr=127.0.0.1",
                   f"--master_port={port}", "--nnodes=1", "--nproc_per_node=8",
                   str(Path(__file__).with_name("continue_training.py")),
                   "--source-run", str(args.source_run), "--infos", str(args.infos)]
        try:
            if args.phase == "profile":
                for workers in (0, 2):
                    write_json(root / "controller.json", dict(stage="profile", workers=workers,
                               pid=os.getpid(), updated_unix=time.time()))
                    execute([*command, "--output", str(root / f"profile_workers{workers}"),
                             "--mode", "profile", "--steps", "40", "--workers", str(workers)],
                            root / f"logs/profile_workers{workers}.log")
                reference, proposed = [json.loads((root / f"profile_workers{w}/profile.json").read_text())
                                       for w in (0, 2)]
                gate = prefetch_gate(reference, proposed)
                gate.update(status="complete", workers=2 if gate["passed"] else 0,
                            baseline_seconds=reference["seconds_per_step"],
                            prefetch_seconds=proposed["seconds_per_step"],
                            profile_steps=40, burn_in_steps=10,
                            source_sha256=reference["source_sha256"],
                            excludes="initialization, validation and checkpoint I/O")
                write_json(root / "prefetch_gate.json", gate)
                write_json(root / "controller.json", dict(stage="qualified", **gate))
                return
            gate = json.loads((root / "prefetch_gate.json").read_text())
            if gate["status"] != "complete":
                raise RuntimeError("Profile qualification missing")
            output = root / "run"
            if output.exists():
                raise FileExistsError("Refusing duplicate continuation")
            write_json(root / "controller.json", dict(stage="running", pid=os.getpid(),
                       workers=gate["workers"], updated_unix=time.time()))
            execute([*command, "--output", str(output), "--mode", "train",
                     "--steps", "10000", "--interval", "1000", "--patience", "3",
                     "--lr", "0.00002", "--workers", str(gate["workers"])],
                    root / "logs/train.log")
            write_json(root / "controller.json", dict(stage="complete", updated_unix=time.time()))
        except BaseException as error:
            write_json(root / "controller.json", dict(stage="failed", error=str(error),
                       phase=args.phase, updated_unix=time.time()))
            raise


if __name__ == "__main__":
    main()
