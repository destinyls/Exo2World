"""One-shot continuation using a run's frozen trainer and full-state contract."""

import argparse
import fcntl
import json
import os
import socket
import subprocess
import time
from pathlib import Path

from tasks.occupancy_prediction.common.formal import atomic_json, check_full_state, file_sha256, runtime_script
from tasks.occupancy_prediction.common.qualification import canonical_hash
from tasks.occupancy_prediction.tools.train_campaign import verify_package


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--operation", required=True)
    args = parser.parse_args()
    if not args.operation.replace("_", "").isalnum():
        raise ValueError("Operation must be a single alphanumeric identifier")
    config = json.loads(args.config.read_text())
    own = Path(config["output"])
    logdir = own / "resumptions" / args.operation
    lock = (own / "worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    logdir.mkdir(parents=True, exist_ok=False)
    record = dict(status="checking", operation=args.operation, at_unix=time.time())
    try:
        code = Path(os.environ["OCC_CODE_ROOT"])
        verify_package(code)
        accepted = json.loads((own / "qualified.json").read_text())
        protocol = json.loads((own / "run/protocol.json").read_text())
        if (config != protocol["config"] or canonical_hash(protocol) != accepted["contract_sha256"]
                or file_sha256(code / "source_manifest.json") != accepted["code_sha256"]):
            raise ValueError("Frozen protocol or source changed")
        manifest = json.loads((args.checkpoint / "manifest.json").read_text())
        check_full_state(manifest, accepted["contract_sha256"], args.checkpoint)
        # Older frozen trainers used PID-only attempt names. Advance this private
        # container's PID namespace past them without editing or moving old evidence.
        previous = [int(p.name.rsplit("_", 1)[1]) for p in (own / "run/attempts").glob("resume_*")
                    if p.name.rsplit("_", 1)[1].isdigit()]
        largest = max(previous, default=0)
        if largest > 10000:
            raise RuntimeError("Legacy attempt PID requires a separate continuation strategy")
        if largest:
            for _ in range(largest + 64):
                child = subprocess.Popen(["/bin/true"])
                child.wait()
                if child.pid > largest + 32:
                    break
            else:
                raise RuntimeError("Cannot isolate legacy attempt names")
        with socket.socket() as reservation:
            reservation.bind(("127.0.0.1", 0))
            port = reservation.getsockname()[1]
        command = ["bash", str(code / "tasks/occupancy_prediction/tools" / runtime_script(config["model"])),
                   "-m", "torch.distributed.run", "--rdzv-backend=static", "--master-addr=127.0.0.1",
                   f"--master-port={port}", "--nnodes=1", "--nproc-per-node=8", "--max-restarts=0",
                   "-m", "tasks.occupancy_prediction.tools.train", "--config", str(args.config),
                   "--mode", "formal", "--resume", str(args.checkpoint)]
        record.update(status="resuming", command=command, checkpoint=str(args.checkpoint),
                      parent_step=manifest["step"], contract_sha256=accepted["contract_sha256"],
                      code_sha256=accepted["code_sha256"])
        atomic_json(logdir / "command.json", record)
        pause = own / "user_paused.json"
        if pause.exists():
            atomic_json(logdir / "prior_user_paused.json", json.loads(pause.read_text()))
        atomic_json(pause, dict(status="resume_authorized", operation=args.operation,
                    automatic_resume_allowed=False, authority="user requested paired OCC experiments",
                    command_receipt=str(logdir / "command.json"), at_unix=time.time()))
        with (logdir / "train.log").open("x") as stream:
            rc = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                                env=dict(os.environ, NCCL_IB_DISABLE="1", NCCL_DEBUG="WARN")).returncode
        record.update(status="complete" if rc == 0 else "failed", returncode=rc, finished_unix=time.time())
        atomic_json(logdir / "exit.json", record)
        raise SystemExit(rc)
    except Exception as error:
        atomic_json(logdir / "failure.json", dict(record, status="failed", error=str(error)))
        raise


if __name__ == "__main__":
    main()
