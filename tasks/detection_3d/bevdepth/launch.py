"""Launch one guarded arm, recording exit independently of the trainer."""

import argparse
import fcntl
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

from schedule import ARMS, budget_for_arm


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--pretrained", type=Path, required=True)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--mode", choices=("smoke1", "smoke8", "train"), required=True)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--smoke-steps", type=int, default=4)
    p.add_argument("--tag", default="")
    p.add_argument("--qualification", default="gt_virtual_40k_seed0_smoke8")
    p.add_argument("--extend-from", type=Path)
    p.add_argument("--sampling", choices=("iid", "cycle"), default="iid")
    args = p.parse_args()
    root = args.root
    name = f"{args.arm}_seed0_{args.mode}"
    if args.tag:
        if not args.tag.replace("_", "").isalnum():
            raise ValueError("Invalid tag")
        name += "_" + args.tag
    output = root / "runs" / name
    log = root / "logs" / (name + ".log")
    exit_path = root / "logs" / (name + ".exit.json")
    lock = (root / (name + ".lock")).open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if output.exists() or log.exists() or exit_path.exists():
        raise FileExistsError(f"Existing attempt must be inspected, never overwritten: {name}")
    if args.mode == "train":
        if args.batch_size != 1:
            raise ValueError("Formal comparison keeps global batch eight")
        if not args.qualification.replace("_", "").isalnum():
            raise ValueError("Invalid qualification name")
        gate = json.loads((root / "input_checks/receipt.json").read_text())
        target_gate = json.loads((root / "input_checks/targets_receipt.json").read_text())
        if target_gate["status"] != "complete":
            raise RuntimeError("Prefetched targets are not qualified")
        qualified_dir = root / "runs" / args.qualification
        status = json.loads((qualified_dir / "status.json").read_text())
        exited = json.loads((root / "logs" / (args.qualification + ".exit.json")).read_text())
        if gate["status"] != "complete" or status["stage"] != "smoke_complete" or exited["returncode"] != 0:
            raise RuntimeError("Qualification has not passed")
        qualified = json.loads((qualified_dir / "manifest.json").read_text())
        if (
            qualified["batch_size_per_rank"] != args.batch_size
            or qualified["precision"] != args.precision
            or qualified["workers"] != args.workers
            or qualified["budget"] != budget_for_arm(args.arm)
            or (qualified.get("sampling") == "domain-wise permutation cycles") != (args.sampling == "cycle")
        ):
            raise RuntimeError("Formal launch differs from qualified configuration")
        if qualified["world_size"] != 8:
            raise RuntimeError("Eight-rank qualification required")
        checked = json.loads((root / (args.qualification + ".controller.json")).read_text())["code_sha256"]
        for file in (
            "benchmark.py",
            "model.py",
            "dataset.py",
            "geometry.py",
            "targets.py",
            "schedule.py",
            "sampling.py",
            "upstream/bevdepth/layers/heads/bev_depth_head.py",
        ):
            if checked[file] != hashlib.sha256((root / "code" / file).read_bytes()).hexdigest():
                raise RuntimeError(f"Code changed after qualification: {file}")
        if args.extend_from:
            parent = json.loads((args.extend_from / "manifest.json").read_text())
            if parent["status"] != "complete" or parent["step"] != qualified["continuation"]["start_step"]:
                raise RuntimeError("Continuation differs from qualified start step")
        elif qualified.get("continuation"):
            raise RuntimeError("Qualification requires full-state continuation")
    world = 1 if args.mode == "smoke1" else 8
    with socket.socket() as rendezvous:
        rendezvous.bind(("127.0.0.1", 0))
        master_port = rendezvous.getsockname()[1]
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nnodes=1",
        "--master-addr=127.0.0.1",
        f"--master-port={master_port}",
        f"--nproc_per_node={world}",
        str(root / "code/benchmark.py"),
        "--infos",
        str(root / "infos"),
        "--output",
        str(output),
        "--pretrained",
        str(args.pretrained),
        "--arm",
        args.arm,
        "--workers",
        str(args.workers),
        "--batch-size",
        str(args.batch_size),
        "--precision",
        args.precision,
        "--smoke-steps",
        str(args.smoke_steps),
    ]
    if args.mode != "train":
        command.append("--smoke")
    if args.extend_from:
        command += ["--extend-from", str(args.extend_from)]
    if args.sampling != "iid":
        command += ["--sampling", args.sampling]
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    hashes = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in (root / "code").glob("*.py")}
    head_path = "upstream/bevdepth/layers/heads/bev_depth_head.py"
    hashes[head_path] = hashlib.sha256((root / "code" / head_path).read_bytes()).hexdigest()
    with log.open("x") as stream:
        child = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, env=env)
        write(
            root / (name + ".controller.json"),
            dict(stage="running", pid=child.pid, command=command, code_sha256=hashes, started_unix=time.time()),
        )
        code = child.wait()
    write(exit_path, dict(returncode=code, finished_unix=time.time(), command=command))
    status = json.loads((output / "status.json").read_text()) if (output / "status.json").exists() else {}
    write(
        root / (name + ".controller.json"),
        dict(stage="exited", returncode=code, status=status, code_sha256=hashes, finished_unix=time.time()),
    )
    sys.exit(code)


if __name__ == "__main__":
    main()
