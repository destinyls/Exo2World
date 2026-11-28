"""Run bounded qualification or the explicitly approved sequential campaign."""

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


CAMPAIGN_ARMS = ("gt_virtual_40k", "gt_only_40k")
PROTOCOL_FILE = "campaign_protocol_40k_only.json"


def validate_fresh_campaign(root):
    paths = [root / PROTOCOL_FILE]
    for arm in CAMPAIGN_ARMS:
        paths.extend([root / "runs" / f"{arm}_seed0",
                      root / "logs" / f"{arm}_seed0.log",
                      root / "logs" / f"{arm}_seed0.exit.json"])
    existing = [str(path) for path in paths if path.exists()]
    if existing:
        raise RuntimeError("Refusing to overwrite or duplicate campaign: " + ", ".join(existing))


def execute(command, logfile):
    start = time.time()
    with logfile.open("x") as stream:
        child = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
    receipt = dict(command=command, returncode=child.returncode, started_unix=start,
                   finished_unix=time.time(), logfile=str(logfile))
    logfile.with_suffix(".exit.json").write_text(json.dumps(receipt, indent=2) + "\n")
    if child.returncode:
        raise SystemExit(child.returncode)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("qualify", "distributed-smoke", "campaign"))
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    root = Path(os.environ["BEVFORMER_ROOT"])
    code = root / "code"
    infos = root.parent / "diffusiondrive_gt_virtual_1280_20261011_v2/infos"
    weight = root / "weights/resnet50-0676ba61.pth"
    partial = weight.with_suffix(".pth.download")
    if not weight.exists() and partial.exists():
        sha = hashlib.sha256(partial.read_bytes()).hexdigest()
        if not sha.startswith("0676ba61"):
            raise RuntimeError("Official ResNet-50 checksum prefix mismatch")
        partial.rename(weight)
    lock = (root / "launch.lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    logs = root / "logs"
    logs.mkdir(exist_ok=True)
    common = ["--infos", str(infos), "--pretrained", str(weight)]
    if args.phase == "qualify":
        if os.environ.get("HIP_VISIBLE_DEVICES") != "0":
            raise RuntimeError("Single-device qualification must be restricted to device 0")
        execute([sys.executable, str(code / "qualify.py"), *common,
                 "--output", str(root / f"qualification/attempt{args.attempt}"), "--steps", "6"],
                logs / f"qualification_{args.attempt}.log")
        return
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    prefix = [sys.executable, "-m", "torch.distributed.run", "--master_addr=127.0.0.1",
              f"--master_port={port}", "--nnodes=1", "--node_rank=0",
              "--nproc_per_node=8", str(code / "benchmark.py"), *common]
    if args.phase == "distributed-smoke":
        execute([*prefix, "--root", str(root / f"distributed_qualification/attempt{args.attempt}"),
                 "--arm", "gt_virtual_40k", "--smoke"], logs / f"distributed_smoke_{args.attempt}.log")
        return
    qualifications = list((root / "qualification").glob("*/qualification_receipt.json"))
    if not any(json.loads(p.read_text()).get("status") == "complete" for p in qualifications):
        raise RuntimeError("Single-device qualification has not passed")
    smokes = list((root / "distributed_qualification").glob("*/gt_virtual_40k_seed0_smoke/status.json"))
    if not any(json.loads(p.read_text()).get("stage") == "smoke_complete" for p in smokes):
        raise RuntimeError("Eight-device qualification has not passed")
    validate_fresh_campaign(root)
    sources = {str(path.relative_to(code)): hashlib.sha256(path.read_bytes()).hexdigest()
               for path in sorted(code.rglob("*.py")) if not path.name.startswith("._")}
    protocol = dict(
        seed=0, arms=list(CAMPAIGN_ARMS),
        code_files=sources,
        code_tree_sha256=hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest(),
        container_image="sha256:a951dccd09a262ff7ef7c7104c272cba1bc7d88023fd3711b7c0337b4934b97f",
        dataset_mount="read-only", original_environment_mount="read-only", created_unix=time.time(),
    )
    previous = root / "campaign_protocol.json"
    if previous.exists():
        protocol["supersedes"] = dict(
            path=str(previous), sha256=hashlib.sha256(previous.read_bytes()).hexdigest(),
            reason="User requested only GT+Virtual 40k and GT-only 40k; preserve prior outputs",
        )
    with (root / PROTOCOL_FILE).open("x") as stream:
        json.dump(protocol, stream, indent=2)
    # A single node is used sequentially; no unrelated containers are stopped.
    for index, arm in enumerate(CAMPAIGN_ARMS):
        (root / "campaign_status.json").write_text(json.dumps(dict(
            stage="running", arm=arm, queued_arms=list(CAMPAIGN_ARMS[index + 1:]),
            completed_arms=list(CAMPAIGN_ARMS[:index]), protocol=PROTOCOL_FILE)) + "\n")
        try:
            execute([*prefix, "--root", str(root / "runs"), "--arm", arm], logs / f"{arm}_seed0.log")
        except BaseException as error:
            (root / "campaign_status.json").write_text(json.dumps(dict(
                stage="failed", arm=arm, error=str(error), protocol=PROTOCOL_FILE,
                log=str(logs / f"{arm}_seed0.log"))) + "\n")
            raise
    (root / "campaign_status.json").write_text(json.dumps(dict(
        stage="complete", completed_arms=list(CAMPAIGN_ARMS), protocol=PROTOCOL_FILE)) + "\n")


if __name__ == "__main__":
    main()
