"""Run the delegated GT-only arm without interrupting the Mixed coordinator."""

import fcntl
import hashlib
import json
import os
import socket
import sys
import time
from pathlib import Path

from launch import execute


ARM = "gt_only_40k"


def validate_delegation(root, assignment):
    if assignment["seed"] != 0 or assignment["delegated_arm"] != ARM:
        raise RuntimeError("Unexpected parallel assignment")
    guard = json.loads((root / "logs" / f"{ARM}_seed0.log").read_text())
    if (guard.get("kind") != "delegation_guard" or guard.get("arm") != ARM
            or guard.get("assignment_id") != assignment["assignment_id"]):
        raise RuntimeError("Missing or mismatched legacy queue guard")
    logfile = root / "logs" / f"parallel_{ARM}_seed0.log"
    for path in (root / "runs" / f"{ARM}_seed0", logfile,
                 logfile.with_suffix(".exit.json")):
        if path.exists():
            raise RuntimeError(f"Refusing duplicate or overwrite: {path}")
    return logfile


def write_status(path, **fields):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(dict(updated_unix=time.time(), **fields), indent=2) + "\n")
    temporary.replace(path)


def main():
    root = Path(os.environ["BEVFORMER_ROOT"])
    assignment = json.loads((root / "parallel/assignment.json").read_text())
    lock = (root / "parallel/gt_only_40k.lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    logfile = validate_delegation(root, assignment)
    protocol = root / "campaign_protocol_40k_only.json"
    if hashlib.sha256(protocol.read_bytes()).hexdigest() != assignment["protocol_sha256"]:
        raise RuntimeError("Frozen campaign protocol changed")
    code = root / "code"
    for relative, expected in json.loads(protocol.read_text())["code_files"].items():
        if hashlib.sha256((code / relative).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Frozen code changed: {relative}")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    command = [
        sys.executable, "-m", "torch.distributed.run", "--master_addr=127.0.0.1",
        f"--master_port={port}", "--nnodes=1", "--node_rank=0", "--nproc_per_node=8",
        str(code / "benchmark.py"), "--infos",
        str(root.parent / "diffusiondrive_gt_virtual_1280_20261011_v2/infos"),
        "--pretrained", str(root / "weights/resnet50-0676ba61.pth"),
        "--root", str(root / "runs"), "--arm", ARM, "--seed", "0",
    ]
    status = root / "parallel/status_gt_only_40k_seed0.json"
    common = dict(arm=ARM, seed=0, assignment_id=assignment["assignment_id"],
                  node=assignment["roles"][ARM]["node"], log=str(logfile))
    write_status(status, stage="running", **common)
    try:
        execute(command, logfile)
    except BaseException as error:
        write_status(status, stage="failed", error=str(error), **common)
        raise
    write_status(status, stage="complete", **common)


if __name__ == "__main__":
    main()
