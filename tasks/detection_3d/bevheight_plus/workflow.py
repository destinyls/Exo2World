"""GT-only or balanced Mixed: independent Height or sequential ++ depth/fusion."""

import argparse
import fcntl
import json
import socket
import subprocess
import sys
import time
from pathlib import Path


def write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("bevheight_plus", "bevheight"), required=True)
    parser.add_argument("--arm", choices=("gt_only", "gt_virtual"), default="gt_virtual")
    for name in ("root", "infos", "pretrained", "qualification"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--height-efficiency", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--continuation", type=Path)
    args = parser.parse_args()
    if bool(args.resume) != bool(args.continuation) or (args.resume and not args.height_efficiency):
        raise ValueError("Execution transition needs a qualified explicit full-state parent")
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root / "workflow.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (args.root / "workflow.json").exists():
            raise ValueError("Existing workflow: inspect its state; no implicit retry or rewind")
        stages = ("depth", "fusion") if args.model == "bevheight_plus" else ("height",)
        for stage in stages:
            if stage == "fusion":
                parent_status = json.loads((args.root / "depth/status.json").read_text())
                if parent_status.get("stage") != "depth_complete" or parent_status.get("step") != 50000:
                    raise ValueError("Completed final depth stage required")
            with socket.socket() as port:
                port.bind(("127.0.0.1", 0))
                number = port.getsockname()[1]
            command = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=8",
                       "--master-addr=127.0.0.1", f"--master-port={number}", "-m", "tasks.detection_3d.common.benchmark",
                       "--model", args.model, "--arm", args.arm, "--seed", "0", "--sampling-policy", "balanced",
                       "--image-input", "original", "--workers", str(args.workers), "--height-recipe", "mixed100k_v1",
                       "--budget", "50000" if stage != "height" else "100000", "--infos", str(args.infos),
                       "--pretrained", str(args.pretrained), "--output", str(args.root / stage),
                       "--qualification", str(args.qualification / stage)]
            if stage != "height":
                command += ["--height-stage", stage]
            if args.height_efficiency:
                command += ["--height-efficiency"]
            if args.resume and stage == stages[0]:
                command += ["--resume", str(args.resume), "--height-continuation", str(args.continuation)]
            if stage == "fusion":
                command += ["--height-parent", str(args.root / "depth/checkpoint_050000/full_state.pth")]
            begun = time.time()
            log = args.root / f"{stage}.log"
            write(args.root / "workflow.json", dict(stage=stage, status="starting", command=command,
                                                    log=str(log), begun=begun))
            with log.open("x") as stream:
                child = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
                write(args.root / "workflow.json", dict(stage=stage, status="running", pid=child.pid,
                                                        command=command, log=str(log), begun=begun))
                code = child.wait()
            write(args.root / f"{stage}.exit.json", dict(returncode=code, stage=stage, started=begun,
                                                        finished=time.time(), command=command, log=str(log)))
            if code:
                write(args.root / "workflow.json", dict(stage=stage, status="failed", returncode=code, log=str(log)))
                raise SystemExit(code)
        write(args.root / "workflow.json", dict(status="complete", stages=list(stages), finished=time.time()))


if __name__ == "__main__":
    main()
