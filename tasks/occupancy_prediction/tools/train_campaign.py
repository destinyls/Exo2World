"""One owned occupancy arm: qualify, wait for its paired arm, then train fresh."""

import argparse
import fcntl
import json
import os
import secrets
import socket
import subprocess
import time
import traceback
from pathlib import Path

from tasks.occupancy_prediction.common.formal import atomic_json, file_sha256, runtime_script, validate_config


def verify_package(root):
    manifest = json.loads((root / "source_manifest.json").read_text())
    for name, checksum in manifest["files"].items():
        path = root / name
        if root.resolve() not in path.resolve().parents or file_sha256(path) != checksum:
            raise ValueError(f"Source package changed: {name}")


def verify_upstream(root, family="tpvformer"):
    manifest = json.loads((root.parent / "source_manifest.json").read_text())
    entries = {name: checksum for name, checksum in manifest["files"].items() if name.startswith(f"upstream/{family}/")}
    if not entries:
        raise ValueError(f"{family} upstream manifest missing")
    for name, checksum in entries.items():
        if file_sha256(root.parent / name) != checksum:
            raise ValueError(f"Upstream source changed: {name}")


def rendezvous_port():
    """Avoid the kernel's ephemeral client-port pool during torchrun startup."""
    for _ in range(100):
        port = 20000 + secrets.randbelow(10000)
        with socket.socket() as reservation:
            try:
                reservation.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError("No free rendezvous port in the dedicated launch range")


def runtime_command(code, family, python=None):
    if python is not None:
        python = Path(python)
        if not python.is_absolute() or not python.is_file() or not os.access(python, os.X_OK):
            raise ValueError("--runtime-python must be an executable absolute path")
        # Keep the venv path: resolving its symlink would select the base interpreter.
        return [str(python)]
    return ["bash", str(code / "tasks/occupancy_prediction/tools" / runtime_script(family))]


def check_qualification(root):
    fresh = json.loads((root / "fresh_receipt.json").read_text())
    resumed = json.loads((root / "resume_receipt.json").read_text())
    metric = json.loads((root / "validation/step_000004/metrics.json").read_text())
    if fresh["status"] != "complete" or resumed["status"] != "complete" or metric["samples"] != 16 or metric["world_size"] != 8:
        raise ValueError("Incomplete qualification")
    for receipt, start, end in ((fresh, 0, 2), (resumed, 2, 4)):
        if len(receipt["ranks"]) != 8 or {r["rank"] for r in receipt["ranks"]} != set(range(8)):
            raise ValueError("Missing qualification ranks")
        for rank in receipt["ranks"]:
            if rank["start"] != start or rank["end"] != end:
                raise ValueError("Wrong qualification update count")
            if start and (not rank["restore"]["exact_all_state"] or not rank["restore"]["independent_process"]
                          or not rank["evaluation_preserves_state"]):
                raise ValueError("Full-state restoration or evaluation isolation failed")
    identities = {r["initial_model_sha256"] for receipt in (fresh, resumed) for r in receipt["ranks"]}
    contracts = {r["contract_sha256"] for receipt in (fresh, resumed) for r in receipt["ranks"]}
    if len(identities) != 1 or len(contracts) != 1:
        raise ValueError("Initial model mismatch")
    return dict(status="qualified", initial_model_sha256=identities.pop(), updates=4, world_size=8,
                contract_sha256=contracts.pop(), full_state_restore=True, evaluation_samples=16, root=str(root))


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--runtime-python", type=Path,
                        help="Independent prepared environment; omit for the existing HCU wrapper")
    args = parser.parse_args()
    config = validate_config(json.loads(args.config.read_text()))
    code = Path(os.environ["OCC_CODE_ROOT"])
    runtime = runtime_command(code, config["model"], args.runtime_python)
    output = Path(config["output"])
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / "worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    claim = output / "started.json"
    with claim.open("x") as stream:
        json.dump(dict(pid=os.getpid(), started_unix=time.time(), host=socket.gethostname()), stream)
    try:
        verify_package(code)
        verify_upstream(Path(config["upstream"]), config["model"])
        if file_sha256(config["pretrained"]) != config["pretrained_sha256"]:
            raise ValueError("Pretrained checksum mismatch")
        # YAPF's grammar-cache creation is not atomic across eight fresh workers.
        # Prime imports once in this container before any distributed subprocess.
        logdir = output / "logs"
        logdir.mkdir(exist_ok=True)
        with (logdir / "bootstrap.log").open("x") as stream:
            subprocess.run([*runtime, "-c", "import mmcv"], check=True, stdout=stream, stderr=subprocess.STDOUT)
        def launch(name, mode, resume=None):
            verify_package(code)
            port = rendezvous_port()
            command = [*runtime,
                       "-m", "torch.distributed.run", "--rdzv-backend=static", "--master-addr=127.0.0.1",
                       f"--master-port={port}", "--nnodes=1", "--nproc-per-node=8", "--max-restarts=0",
                       "-m", "tasks.occupancy_prediction.tools.train", "--config", str(args.config), "--mode", mode]
            if resume:
                command += ["--resume", str(resume)]
            logdir = output / "logs"
            logdir.mkdir(exist_ok=True)
            record = dict(command=command, phase=name, started_unix=time.time())
            atomic_json(logdir / f"{name}.command.json", record)
            atomic_json(output / "status.json", dict(stage=name, at_unix=time.time()))
            with (logdir / f"{name}.log").open("x") as stream:
                rc = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                                    env=dict(os.environ, NCCL_IB_DISABLE="1", NCCL_DEBUG="WARN")).returncode
            record.update(returncode=rc, finished_unix=time.time())
            atomic_json(logdir / f"{name}.exit.json", record)
            if rc:
                raise RuntimeError(f"{name} exited {rc}; no automatic retry")
        launch("qualification_fresh", "qualification")
        launch("qualification_resume", "qualification", output / "qualification/checkpoints/full_step_000002")
        accepted = check_qualification(output / "qualification")
        accepted["code_sha256"] = file_sha256(code / "source_manifest.json")
        atomic_json(output / "qualified.json", accepted)
        campaign = Path(config["campaign_root"])
        other = campaign / ("gt_only" if config["arm"] == "gt_virtual" else "gt_virtual")
        atomic_json(output / "status.json", dict(stage="waiting_for_paired_qualification", at_unix=time.time()))
        deadline = time.monotonic() + 3600
        while not (other / "qualified.json").exists():
            if (other / "failure.json").exists() or time.monotonic() > deadline:
                raise RuntimeError("Paired qualification failed or timed out; formal training not started")
            time.sleep(5)
        paired = json.loads((other / "qualified.json").read_text())
        for key in ("initial_model_sha256", "code_sha256"):
            if accepted[key] != paired[key]:
                raise ValueError(f"Paired arms mismatch: {key}")
        own_config = dict(config)
        other_config = json.loads((other / "config.json").read_text())
        for c in (own_config, other_config):
            c.pop("arm")
            c.pop("output")
        if own_config != other_config:
            raise ValueError("Paired scientific settings differ")
        launch("formal", "formal")
        atomic_json(output / "status.json", dict(stage="complete", at_unix=time.time()))
    except Exception as error:
        record = dict(stage="failed", error=str(error), traceback=traceback.format_exc(), at_unix=time.time())
        atomic_json(output / "failure.json", record)
        atomic_json(output / "status.json", record)
        raise


if __name__ == "__main__":
    main()
