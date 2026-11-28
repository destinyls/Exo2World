"""Follow saved checkpoints without writing to, pausing, or restarting training."""

import argparse
import fcntl
import gzip
import hashlib
import ipaddress
import json
import os
import shlex
import shutil
import socket
import subprocess
import time
import traceback
from pathlib import Path

MODELS = ("bevformer", "bevformer_v2")
ARMS = ("gt_only", "gt_virtual")
STEPS = tuple(range(2000, 100001, 2000))
MILESTONES = (12000, 20000, 40000, 60000, 80000, 100000)
BACKFILL_PRIORITY = (MILESTONES + tuple(s for s in STEPS if s >= 12000 and s not in MILESTONES)
                     + tuple(s for s in STEPS if s < 12000))
SCHEDULING_POLICY = "latest_paired_with_backfill"


def read(path: Path) -> dict:
    if not path.exists() and path.with_suffix(path.suffix + ".gz").exists():
        with gzip.open(path.with_suffix(path.suffix + ".gz"), "rt") as stream:
            return json.load(stream)
    return json.loads(path.read_text())


def write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            value.update(block)
    return value.hexdigest()


def validate_snapshot(snapshot: dict, stream: dict, config: dict) -> None:
    protocol = snapshot["manifest"]["protocol"]
    expected = dict(model=stream["model"], arm=stream["arm"], budget=100000,
                    seed=0, world_size=8, global_batch=8, precision="fp32",
                    mixed=stream["arm"] == "gt_virtual", infos_sha256=config["infos_sha256"])
    for key, value in expected.items():
        if protocol.get(key) != value:
            raise ValueError(f"Source protocol mismatch: {key}")
    geometry = protocol.get("image_geometry", {})
    if (geometry.get("name") != "original" or geometry.get("resize_wh") != [1280, 704]
            or geometry.get("padded_wh") != [1280, 704] or geometry.get("crop") is not False):
        raise ValueError("Unexpected source image geometry")
    for step, checkpoint in snapshot["checkpoints"].items():
        receipt = checkpoint["manifest"]
        if (int(step) not in STEPS or receipt["step"] != int(step) or receipt["status"] != "complete"
                or receipt["world_size"] != 8 or not checkpoint["complete_files"]):
            raise ValueError(f"Incomplete source checkpoint: {step}")
    for step, cached in snapshot.get("validations", {}).items():
        identity, metrics, receipt = cached["identity"], cached["metrics"], cached["manifest"]
        if (int(step) not in STEPS or receipt["step"] != int(step)
                or receipt["full_state_sha256"] != identity["checkpoint_sha256"]
                or identity["infos_sha256"] != config["infos_sha256"] or identity["split"] != "val"
                or identity["world_size"] != 8 or identity["limit"] is not None
                or metrics["status"] != "complete" or metrics["samples"] != 1620
                or metrics["evaluation_world_size"] != 8):
            raise ValueError(f"Invalid completed source validation: {step}")


def new_schedule() -> dict:
    return dict(policy=SCHEDULING_POLICY, pending_pairs={}, active_model=None,
                live_cursor=0, backfill_cursor=0, live_pairs_since_backfill=0)


def choose_job(streams: list[dict], snapshots: dict, finished: set, failed: set,
               schedule: dict) -> tuple[int, int] | None:
    terminal = finished | failed
    groups = {model: [i for i, stream in enumerate(streams) if stream["model"] == model]
              for model in MODELS}
    available = {name: {int(s) for s in source["checkpoints"]} |
                 {int(s) for s in source.get("validations", {})}
                 for name, source in snapshots.items()}
    pending = schedule["pending_pairs"]

    def unfinished(model: str, step: int) -> list[int]:
        return [i for i in groups[model] if (streams[i]["id"], step) not in terminal]

    def available_job(model: str, step: int) -> tuple[int, int] | None:
        return next(((i, step) for i in unfinished(model, step)
                     if step in available.get(streams[i]["id"], set())), None)

    # A pinned pair survives new checkpoints and coordinator restarts.
    for model, pair in list(pending.items()):
        if not unfinished(model, pair["step"]):
            cursor = (MODELS.index(model) + 1) % len(MODELS)
            if pair["kind"] == "latest":
                schedule["live_cursor"] = cursor
                schedule["live_pairs_since_backfill"] += 1
            else:
                schedule["backfill_cursor"] = cursor
                schedule["live_pairs_since_backfill"] = 0
            del pending[model]
    order = sorted(pending, key=lambda model: model != schedule["active_model"])
    for model in order:
        job = available_job(model, pending[model]["step"])
        if job is not None:
            schedule["active_model"] = model
            return job

    modes = ("backfill", "latest") if schedule["live_pairs_since_backfill"] >= 2 else ("latest", "backfill")
    for kind in modes:
        cursor = schedule["live_cursor" if kind == "latest" else "backfill_cursor"]
        for offset in range(len(MODELS)):
            model = MODELS[(cursor + offset) % len(MODELS)]
            if model in pending or len(groups[model]) != 2:
                continue
            names = [streams[i]["id"] for i in groups[model]]
            common = set.intersection(*(available.get(name, set()) for name in names))
            candidates = [max(common)] if kind == "latest" and common else []
            if kind == "backfill":
                candidates = [step for step in BACKFILL_PRIORITY if step in common]
            for step in candidates:
                if not unfinished(model, step):
                    continue
                pending[model] = dict(step=step, kind=kind)
                schedule["active_model"] = model
                return available_job(model, step)
    return None


def validate_result(output: Path, checkpoint_hash: str, infos_hash: str) -> dict:
    metrics = read(output / "detection_metrics.json")
    collection = read(output / "collection.json")
    identity = read(output / "identity.json")
    if (metrics["status"] != "complete" or metrics["samples"] != 1620
            or metrics["evaluation_world_size"] != 8
            or collection["status"] != "complete" or collection["world_size"] != 8
            or collection["missing"] != 0 or collection["duplicates"] != 0
            or collection["indices"] != list(range(1620))
            or len(set(collection["frame_ids"])) != 1620
            or identity["checkpoint_sha256"] != checkpoint_hash or identity["infos_sha256"] != infos_hash
            or identity["split"] != "val" or identity["world_size"] != 8 or identity["limit"] is not None):
        raise ValueError("Validation identity or collection mismatch")
    indices = []
    for rank in range(8):
        record = read(output / f"rank_{rank}.json")
        expected = list(range(rank, 1620, 8))
        if (record["status"] != "complete" or record["rank"] != rank
                or record["world_size"] != 8 or record["indices"] != expected
                or set(record["predictions"]) != {collection["frame_ids"][i] for i in expected}):
            raise ValueError(f"Invalid rank collection: {rank}")
        indices.extend(record["indices"])
    if sorted(indices) != list(range(1620)):
        raise ValueError("Missing or duplicate rank indices")
    return metrics


class Watcher:
    def __init__(self, config_path: Path, resume: bool = False):
        self.config_path = config_path.resolve()
        self.config = read(self.config_path)
        self.root = Path(self.config["root"])
        self.local = Path(self.config["local_root"])
        self.streams = self.config["streams"]
        self.resume = resume
        schedule_path = self.root / "schedule.json"
        self.schedule = read(schedule_path) if schedule_path.exists() else new_schedule()
        if self.schedule["policy"] != SCHEDULING_POLICY:
            raise ValueError("Unexpected saved scheduling policy")
        if ({(s["model"], s["arm"]) for s in self.streams}
                != {(m, a) for m in MODELS for a in ARMS} or len(self.streams) != 4):
            raise ValueError("Exactly four paired streams required")
        for stream in self.streams:
            if stream["id"] != stream["model"] + "_" + stream["arm"]:
                raise ValueError("Invalid stream identifier")
            ipaddress.ip_address(stream["ip"])
        self.finished, self.failed = set(), set()
        for path in (self.root / "jobs").glob("*/step_*/receipt.json"):
            receipt = read(path)
            key = (receipt["model"] + "_" + receipt["arm"], receipt["step"])
            if receipt["status"] != "complete" or key[0] not in {s["id"] for s in self.streams}:
                raise ValueError("Unexpected previous receipt")
            validate_result(Path(receipt["output"]), receipt["source_checkpoint_sha256"], self.config["infos_sha256"])
            self.finished.add(key)
        for path in (self.root / "failures").glob("*.json"):
            failure = read(path)
            if (failure["stream"], failure["step"]) not in self.finished:
                self.failed.add((failure["stream"], failure["step"]))

    def ssh(self, stream: dict, command: list[str], **kwargs) -> subprocess.CompletedProcess:
        return subprocess.run(["ssh", "-n", "-oBatchMode=yes", "-oConnectTimeout=15", "-oControlPath=none",
                               "-p", "36000", "root@" + stream["ip"], shlex.join(command)],
                              text=True, capture_output=True, **kwargs)

    def discover(self, stream: dict) -> dict:
        code = """import json,sys
from pathlib import Path
r=Path(sys.argv[1]);out={'manifest':json.loads((r/'manifest.json').read_text()),'checkpoints':{},'validations':{}}
for p in sorted(r.glob('checkpoint_*/manifest.json')):
    suffix=p.parent.name.removeprefix('checkpoint_')
    if len(suffix)!=6 or not suffix.isdigit():continue
    d=json.loads(p.read_text())
    files=['full_state.pth']+['rank_%d.pth'%i for i in range(8)]
    out['checkpoints'][str(int(suffix))]={'manifest':d,'complete_files':all((p.parent/n).is_file() and (p.parent/n).stat().st_size>0 for n in files),'weight_bytes':(p.parent/'full_state.pth').stat().st_size}
retention=r/'retention.json'
if retention.exists():
    retention=json.loads(retention.read_text())
    if retention['status']=='complete':
        receipts={int(k):v['manifest'] for k,v in out['checkpoints'].items()}
        receipts.update({v['step']:v['manifest'] for v in retention['removed_checkpoints']})
        for p in sorted(r.glob('val_*/detection_metrics.json')):
            step=int(p.parent.name.split('_')[1])
            if step not in receipts:continue
            out['validations'][str(step)]={'manifest':receipts[step],'metrics':json.loads(p.read_text()),'identity':json.loads((p.parent/'identity.json').read_text()),'output':str(p.parent)}
print(json.dumps(out))
"""
        result = self.ssh(stream, ["python3", "-c", code, stream["run"]], timeout=50)
        if result.returncode:
            raise RuntimeError(result.stderr[-1500:])
        snapshot = json.loads(result.stdout)
        validate_snapshot(snapshot, stream, self.config)
        return snapshot

    def ensure_container(self) -> None:
        if socket.gethostname() != self.config["hostname"]:
            raise ValueError("Wrong evaluation node")
        occupied = subprocess.check_output(["/opt/hyhal/bin/hy-smi", "--showpids"], text=True)
        if "No KFD PIDs currently running" not in occupied:
            raise RuntimeError("Evaluation devices are occupied; do not share training devices")
        if shutil.disk_usage(self.local).free < 15 * 2**30:
            raise RuntimeError("Insufficient staging space")
        name = self.config["container"]
        found = subprocess.run(["docker", "inspect", name], capture_output=True, text=True)
        if found.returncode == 0:
            record = json.loads(found.stdout)[0]
            previous = read(self.root / "deployment.json")
            if (not self.resume or record["Id"] != previous["container_id"]
                    or record["Image"] != self.config["image"] or record["State"]["Running"]):
                raise RuntimeError("Container identity/state is not safe to resume")
            subprocess.run(["docker", "start", name], check=True, capture_output=True, text=True)
            return
        command = ["docker", "run", "-d", "--name", name, "--network", "host", "--shm-size", "16g",
                   "--device", "/dev/kfd", "--device", "/dev/dri"]
        for source, target in self.config["read_only_mounts"]:
            command += ["--mount", f"type=bind,src={source},dst={target},readonly"]
        for path in (self.root, self.local):
            command += ["--mount", f"type=bind,src={path},dst={path}"]
        command += [self.config["image"], "sleep", "infinity"]
        container_id = subprocess.check_output(command, text=True).strip()
        write(self.root / "deployment.json", dict(container=name, container_id=container_id,
              node=self.config["ip"], image=self.config["image"], created_unix=time.time()))

    def run_job(self, stream: dict, step: int, source: dict) -> dict:
        cached = source.get("validations", {}).get(str(step))
        if cached is not None:
            return self.reuse_validation(stream, step, cached)
        checkpoint = source["checkpoints"][str(step)]
        expected_hash = checkpoint["manifest"]["full_state_sha256"]
        output = self.root / "results" / stream["id"] / f"val_{step:06d}"
        job_root = self.root / "jobs" / stream["id"] / f"step_{step:06d}"
        job_root.mkdir(parents=True, exist_ok=False)
        staging = self.local / "staging" / stream["id"] / f"checkpoint_{step:06d}"
        staging.mkdir(parents=True, exist_ok=False)
        weights = staging / "full_state.pth"
        if shutil.disk_usage(self.local).free < checkpoint["weight_bytes"] + 10 * 2**30:
            raise RuntimeError("Insufficient checkpoint staging space")
        source_path = stream["run"] + f"/checkpoint_{step:06d}/full_state.pth"
        command = ["rsync", "-a", "--partial", "--bwlimit=65536", "-e",
                   "ssh -oBatchMode=yes -oConnectTimeout=15 -oControlPath=none -p 36000",
                   "root@" + stream["ip"] + ":" + source_path, str(weights)]
        copied = subprocess.run(command, capture_output=True, text=True, timeout=900)
        if copied.returncode or sha256(weights) != expected_hash:
            raise RuntimeError("Checkpoint transfer/hash failed: " + copied.stderr[-1000:])
        job = dict(model=stream["model"], arm=stream["arm"], step=step, split="val", limit=None,
                   selection_eligible=step >= 12000, source_node=stream["ip"], source_checkpoint=source_path,
                   source_run_manifest=source["manifest"], checkpoint_manifest=checkpoint["manifest"],
                   checkpoint_sha256=expected_hash, weights=str(weights), output=str(output),
                   infos=self.config["infos"], pretrained=self.config["pretrained"],
                   frozen_tasks=self.config["frozen_tasks"], progress=str(self.root / "progress.json"))
        output.parent.mkdir(parents=True, exist_ok=True)
        write(job_root / "job.json", job)
        write(self.root / "progress.json", dict(stage="loading", stream=stream["id"], step=step,
              started_unix=time.time(), source_checkpoint=source_path))
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        command = ["docker", "exec", "-w", self.config["frozen_code"], self.config["container"],
                   "bash", str(self.root / "runtime.sh"), stream["model"],
                   "-m", "torch.distributed.run", "--nnodes=1", "--node_rank=0", "--master_addr=127.0.0.1",
                   f"--master_port={port}", "--nproc_per_node=8", str(self.root / "evaluate_detection_checkpoint.py"),
                   "--job", str(job_root / "job.json")]
        write(job_root / "command.json", dict(command=command, started_unix=time.time()))
        with (job_root / "worker.log").open("x") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            write(job_root / "process.json", dict(pid=process.pid, started_unix=time.time()))
            returncode = process.wait()
        write(job_root / "exit.json", dict(returncode=returncode, finished_unix=time.time()))
        if returncode:
            raise RuntimeError(f"Evaluation returned {returncode}; see {job_root / 'worker.log'}")
        metrics = validate_result(output, expected_hash, self.config["infos_sha256"])
        receipt = dict(status="complete", model=stream["model"], arm=stream["arm"], step=step,
                       mAP_10class=metrics["mAP_10class"], samples=1620, world_size=8,
                       selection_eligible=step >= 12000, test_used_for_selection=False,
                       source_checkpoint_sha256=expected_hash, output=str(output), finished_unix=time.time())
        write(job_root / "receipt.json", receipt)
        write(output / "independent_receipt.json", receipt)
        # Remove only this watcher's verified transfer copy, never training checkpoints.
        weights.unlink()
        return receipt

    def reuse_validation(self, stream: dict, step: int, cached: dict) -> dict:
        output = self.root / "results" / stream["id"] / f"val_{step:06d}"
        job_root = self.root / "jobs" / stream["id"] / f"step_{step:06d}"
        job_root.mkdir(parents=True, exist_ok=False)
        output.mkdir(parents=True, exist_ok=False)
        write(job_root / "source_validation.json", cached)
        command = ["rsync", "-a", "--bwlimit=65536", "-e",
                   "ssh -oBatchMode=yes -oConnectTimeout=15 -oControlPath=none -p 36000",
                   "root@" + stream["ip"] + ":" + cached["output"] + "/", str(output) + "/"]
        result = subprocess.run(command, capture_output=True, text=True, timeout=900)
        write(job_root / "exit.json", dict(returncode=result.returncode, origin="completed_training_validation_cache",
                                          finished_unix=time.time()))
        if result.returncode:
            raise RuntimeError("Completed validation transfer failed: " + result.stderr[-1000:])
        checkpoint_hash = cached["manifest"]["full_state_sha256"]
        metrics = validate_result(output, checkpoint_hash, self.config["infos_sha256"])
        receipt = dict(status="complete", model=stream["model"], arm=stream["arm"], step=step,
                       mAP_10class=metrics["mAP_10class"], samples=1620, world_size=8,
                       selection_eligible=step >= 12000, test_used_for_selection=False,
                       origin="completed_training_validation_cache", source_checkpoint_sha256=checkpoint_hash,
                       output=str(output), finished_unix=time.time())
        write(job_root / "receipt.json", receipt)
        write(output / "independent_receipt.json", receipt)
        return receipt

    def summary(self, stage: str, **extra) -> None:
        by_stream = {}
        for stream in self.streams:
            identifier = stream["id"]
            done = sorted(s for name, s in self.finished if name == identifier)
            failed = sorted(s for name, s in self.failed if name == identifier)
            curve = []
            for step in done:
                receipt = read(self.root / "jobs" / identifier / f"step_{step:06d}" / "receipt.json")
                curve.append({k: receipt[k] for k in ("step", "mAP_10class", "selection_eligible")})
            by_stream[identifier] = dict(completed_steps=done, failed_steps=failed, curve=curve)
        write(self.root / "status.json", dict(stage=stage, streams=by_stream, updated_unix=time.time(),
              validation_samples=1620, evaluation_world_size=8, training_modified=False,
              formal_selection_unchanged=True, scheduling=self.schedule, **extra))

    def run(self) -> None:
        self.local.mkdir(parents=True, exist_ok=True)
        lock = open("/tmp/geniedrive-additional-detection-200k.lock", "a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write(self.root / "controller.json", dict(pid=os.getpid(), hostname=socket.gethostname(),
              started_unix=time.time(), config_sha256=sha256(self.config_path)))
        self.ensure_container()
        try:
            while not (self.root / "STOP").exists():
                snapshots, connection_errors = {}, {}
                for stream in self.streams:
                    try:
                        snapshots[stream["id"]] = self.discover(stream)
                    except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as error:
                        connection_errors[stream["id"]] = str(error)
                picked = choose_job(self.streams, snapshots, self.finished, self.failed, self.schedule)
                write(self.root / "schedule.json", self.schedule)
                if picked is None:
                    if len(self.finished) == len(STEPS) * len(self.streams):
                        self.summary("complete")
                        return
                    self.summary("waiting" if not connection_errors else "connection_blocked",
                                 connection_errors=connection_errors)
                    time.sleep(self.config.get("poll_seconds", 60))
                    continue
                index, step = picked
                stream = self.streams[index]
                self.summary("evaluating", current=dict(stream=stream["id"], step=step),
                             connection_errors=connection_errors)
                try:
                    receipt = self.run_job(stream, step, snapshots[stream["id"]])
                    self.finished.add((stream["id"], step))
                    print(json.dumps(receipt), flush=True)
                except Exception as error:
                    self.failed.add((stream["id"], step))
                    failure = dict(status="failed", stream=stream["id"], step=step,
                                   error=str(error), traceback=traceback.format_exc(), time=time.time())
                    write(self.root / "failures" / f"{stream['id']}_{step:06d}.json", failure)
                    print(json.dumps(failure), flush=True)
                self.summary("following", failed_count=len(self.failed))
            self.summary("stopped_by_request")
        finally:
            # This container belongs exclusively to this watcher, not a training task.
            subprocess.run(["docker", "stop", self.config["container"]], capture_output=True, text=True, timeout=45)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    Watcher(args.config, args.resume).run()


if __name__ == "__main__":
    main()
