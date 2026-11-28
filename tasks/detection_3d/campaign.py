"""Paired, sequential detector campaigns using existing qualified model snapshots."""

import argparse
import fcntl
import gzip
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

# Retain direct-script invocation used by deployed snapshots and detached workers.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tasks.detection_3d.campaign_config import SCHEMA, validate
from tasks.detection_3d.common.source_identity import MODELS as SUPPORTED_MODELS
from tasks.detection_3d.common.source_identity import verify_source_identity

MODELS = ("polarformer", "sparsebev", "streampetr", "bevdet4d", "bevformer_v2")
ARMS = ("gt_only", "gt_virtual")
CANDIDATES = list(range(12000, 200001, 2000))


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


class Campaign:
    def __init__(self, config):
        self.config_path = Path(config).resolve()
        self.config = read(self.config_path)
        self.root = Path(self.config["root"])
        self.qual_root = Path(self.config["qualification_root"])
        self.versioned = "schema" in self.config
        self.arms = ARMS
        if self.versioned:
            self.run_models, self.arms = validate(self.config)
            self.config.setdefault("sampling_policy", "balanced")
            return
        require(tuple(self.config["model_order"]) == MODELS, "Unexpected model order")
        require(set(self.config["nodes"]) == set(ARMS), "Both arms required")
        require(len({n["ip"] for n in self.config["nodes"].values()}) == 2, "Use two distinct nodes")
        require(self.config["workers"] == 2 and self.config["seed"] == 0, "Keep qualified workers/seed")
        self.run_models = tuple(self.config.get("run_models", MODELS))
        require(self.run_models in (MODELS, ("polarformer",)), "Unsupported campaign subset")

    def budget(self, model):
        value = self.config.get("model_budgets", {}).get(model, 200000)
        require(value == 200000 or ((self.versioned or model == "polarformer") and value == 100000), "Unsupported model budget")
        return value

    def require_target(self, model, arm):
        require(model in self.run_models and arm in self.arms, "Model/arm is not enabled in this campaign")

    def plan(self):
        """Pure local preview; no SSH, Docker, claims or output-directory creation."""
        return dict(schema=SCHEMA if self.versioned else "legacy", models=list(self.run_models),
                    arms=list(self.arms), retention=self.config.get("retention", "legacy_best_final"),
                    runs=[dict(model=m, arm=a, output=str(self.output(m, a)), budget=self.budget(m),
                               command=self.command(m, a), validation_interval=2000,
                               selection_candidates=self.candidates(m)) for m in self.run_models for a in self.arms])

    def candidates(self, model):
        return list(range(12000, self.budget(model) + 1, 2000))

    def container(self, model, arm):
        suffix = self.config.get("container_suffix", "200k-20261018")
        return f"detection-five-{model}-{arm.replace('_', '-')}-{suffix}"

    def output(self, model, arm):
        return Path(self.config["nodes"][arm]["output_root"]) / model / arm

    def qualification(self, model):
        return Path(self.config["qualifications"][model])

    def qualification_check(self, model):
        q = read(self.qualification(model) / "qualification.json")
        require(q["status"] == "complete" and q["world_size"] == 8 and q["restored_step"] == 2
                and q["evaluation_samples"] == 16 and q["mixed_validation"]
                and q["comparison"]["model"] == model and q["comparison"]["budget"] == self.budget(model),
                f"Invalid qualification: {model}")
        task = self.root / "code/tasks/detection_3d"
        verify_source_identity(q["comparison"], root=task)
        if self.versioned:
            comparison = q["comparison"]
            require(comparison.get("sampling_policy", "balanced") == self.config["sampling_policy"]
                    and comparison.get("image_geometry", {}).get("name", "scaled") == self.config["image_input"]
                    and comparison["seed"] == self.config["seed"] and comparison["workers"] == self.config["workers"],
                    "Qualification differs from campaign sampling/geometry/seed/workers")
        return q

    def free_devices(self, arm):
        node = self.config["nodes"][arm]
        require(socket.gethostname() == node["hostname"], "Wrong node")
        result = subprocess.check_output(["/opt/hyhal/bin/hy-smi", "--showpids"], text=True)
        require("No KFD PIDs currently running" in result, "Devices occupied")
        memory = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
        require(int(memory["MemAvailable"].split()[0]) > 64 * 1024**2, "Less than 64 GiB available RAM")
        return dict(ip=node["ip"], hostname=socket.gethostname(), checked_unix=time.time())

    def storage_needed(self, model, copies=1):
        q = self.qualification(model) / "checkpoint_000004"
        checkpoint = sum(p.stat().st_size for p in q.iterdir() if p.is_file())
        # Preserve the existing every-2k full-state policy, including all selection candidates.
        return copies * (checkpoint * (self.budget(model) // 2000) + 20 * 2**30)

    def check_storage(self, model, arm):
        path = Path(self.config["nodes"][arm]["output_root"])
        require(path.is_dir(), f"Output root is absent: {path}")
        copies = len(self.arms) if self.config.get("shared_output_filesystem", True) else 1
        needed = self.storage_needed(model, copies)
        free = shutil.disk_usage(path).free
        require(free >= needed, f"Insufficient storage: need {needed / 2**30:.1f} GiB, free {free / 2**30:.1f} GiB")
        return dict(required_bytes=needed, free_bytes=free, full_state_every=2000)

    def docker_command(self, model, arm):
        output_root = Path(self.config["nodes"][arm]["output_root"])
        command = ["docker", "run", "-d", "--name", self.container(model, arm), "--network", "host",
                   "--shm-size", "16g", "--device", "/dev/kfd", "--device", "/dev/dri"]
        for source, target in self.config["read_only_mounts"]:
            command += ["--mount", f"type=bind,src={source},dst={target},readonly"]
        transition = self.config.get("continuations", {}).get(model, {}).get(arm)
        if transition:
            parent = Path(read(transition)["parent_checkpoint"]).parent
            command += ["--mount", f"type=bind,src={parent},dst={parent},readonly"]
        writable = {self.root, output_root}
        for path in sorted(writable):
            command += ["--mount", f"type=bind,src={path},dst={path}"]
        return command + [self.config["image"], "sleep", "infinity"]

    def command(self, model, arm):
        self.require_target(model, arm)
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        command = ["docker", "exec", "-w", str(self.root / "code"),
                "-e", f"GENIEDRIVE_CAMPAIGN_ROOT={self.root}",
                "-e", f"GENIEDRIVE_QUALIFICATION_ROOT={self.qual_root}",
                "-e", f"GENIEDRIVE_CAMPAIGN_ARM={arm}", self.container(model, arm),
                "bash", str(self.root / "runtime.sh"), model,
                "-m", "torch.distributed.run", "--nnodes=1", "--node_rank=0",
                "--master_addr=127.0.0.1", f"--master_port={port}", "--nproc_per_node=8",
                "-m", "tasks.detection_3d.common.benchmark", "--model", model, "--arm", arm,
                "--seed", "0", "--workers", "2", "--infos", self.config["infos"],
                "--pretrained", self.config["pretrained"], "--output", str(self.output(model, arm)),
                "--qualification", str(self.qualification(model))]
        if self.versioned:
            command += ["--budget", str(self.budget(model)), "--image-input", self.config["image_input"],
                        "--sampling-policy", self.config["sampling_policy"]]
        transition = self.config.get("continuations", {}).get(model, {}).get(arm)
        if transition:
            record = read(transition)
            require(record["output"] == str(self.output(model, arm)) and record["arm"] == arm,
                    "Continuation target mismatch")
            command += ["--budget", str(self.budget(model)), "--execution", self.config["execution"],
                        "--schedule-transition-step", str(record["schedule"]["transition_step"]),
                        "--continuation", transition, "--resume", record["parent_checkpoint"]]
        return command

    def complete(self, model, arm):
        run = self.output(model, arm)
        state = read(run / "status.json")
        checkpoint = run / f"checkpoint_{self.budget(model):06d}"
        manifest = read(checkpoint / "manifest.json")
        require(state["stage"] == "complete" and manifest["status"] == "complete"
                and manifest["step"] == self.budget(model) and manifest["world_size"] == 8,
                "Training/evaluation incomplete")
        require(all((checkpoint / p).is_file() and (checkpoint / p).stat().st_size
                    for p in ["full_state.pth", *[f"rank_{r}.pth" for r in range(8)]]), "Incomplete final state")
        require(all(v["unseen"] == 0 for v in manifest["coverage"].values()), "Unseen training anchors")
        selection = read(run / "selection.json")
        candidates = selection["candidates"]
        require(not selection["test_used_for_selection"] and [x["step"] for x in candidates] == self.candidates(model),
                "Selection protocol changed")
        require(selection["selected"] == min(candidates, key=lambda x: (-x["mAP_10class"], x["step"])),
                "Incorrect selected checkpoint")
        for stage, count in [(f"val_{s:06d}", 1620) for s in self.candidates(model)] + [("test", 2754)]:
            metrics = read(run / stage / "detection_metrics.json")
            collection = read(run / stage / "collection.json")
            require(metrics["status"] == "complete" and metrics["samples"] == count
                    and metrics["evaluation_world_size"] == 8, f"Incomplete metrics: {stage}")
            require(collection["status"] == "complete" and collection["world_size"] == 8
                    and collection["missing"] == collection["duplicates"] == 0
                    and collection["indices"] == list(range(count))
                    and len(set(collection["frame_ids"])) == count, f"Incomplete predictions: {stage}")
        return dict(status="complete", result=state, selection=selection["selected"],
                    output=str(run), candidate_count=len(candidates), validated_unix=time.time())

    def retain_results(self, model, arm, result):
        if self.versioned:
            return dict(policy="keep_all", removed_checkpoint_count=0, lossless_archives=0)
        run = self.output(model, arm)
        require(run.resolve().parent.parent == Path(self.config["nodes"][arm]["output_root"]).resolve(),
                "Retention is limited to this campaign's new run")
        keep = {result["selection"]["step"], self.budget(model)}
        lineage = read(run / "continuation.json") if (run / "continuation.json").exists() else None
        removed, archived = [], []
        for step in range(2000, self.budget(model) + 1, 2000):
            folder = run / f"checkpoint_{step:06d}"
            if step in keep:
                continue
            if lineage and step <= lineage["schedule"]["transition_step"]:
                require(not folder.exists(), "Parent checkpoints must remain in the parent run")
                continue
            require(folder.is_dir() and not folder.is_symlink(), "Unexpected checkpoint path")
            manifest = read(folder / "manifest.json")
            require(manifest["status"] == "complete" and manifest["step"] == step, "Incomplete checkpoint")
            removed.append(dict(step=step, manifest=manifest))
        write(run / "retention.json", dict(status="planned", kept_full_state_steps=sorted(keep),
              removed_checkpoints=removed, raw_predictions="lossless gzip for unselected validation candidates"))
        # All candidates and final testing have succeeded; only this run's superseded states are disposable.
        for item in removed:
            shutil.rmtree(run / f"checkpoint_{item['step']:06d}")
        for step in self.candidates(model):
            if step in keep:
                continue
            for rank in range(8):
                path = run / f"val_{step:06d}/rank_{rank}.json"
                require(path.is_file() and not path.is_symlink(), "Unexpected prediction path")
                target = path.with_suffix(".json.gz")
                digest = hashlib.sha256()
                original_size = path.stat().st_size
                with path.open("rb") as source, gzip.open(target, "xb", compresslevel=1) as archive:
                    for block in iter(lambda: source.read(2**20), b""):
                        digest.update(block)
                        archive.write(block)
                archived.append(dict(path=str(path.relative_to(run)), sha256=digest.hexdigest(),
                                     original_bytes=original_size, compressed_bytes=target.stat().st_size))
                path.unlink()
        record = dict(status="complete", kept_full_state_steps=sorted(keep), removed_checkpoints=removed,
                      lossless_prediction_archives=archived, metrics_and_collections_unchanged=True,
                      completed_unix=time.time())
        write(run / "retention.json", record)
        return dict(kept_full_state_steps=sorted(keep), removed_checkpoint_count=len(removed),
                    lossless_archives=len(archived))

    def worker(self, model, arm):
        self.require_target(model, arm)
        tag = f"{model}_{arm}"
        lock = open("/tmp/geniedrive-additional-detection-200k.lock", "a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        started_container = False
        try:
            preflight = self.free_devices(arm)
            self.qualification_check(model)
            storage = self.check_storage(model, arm)
            require(not self.output(model, arm).exists(), "Run already exists; duplicate launch refused")
            command = self.docker_command(model, arm)
            container = subprocess.check_output(command, text=True).strip()
            started_container = True
            write(self.root / f"deployments/{tag}.json", dict(container=container, command=command))
            write(self.root / f"control/{tag}.ready.json", dict(preflight=preflight, storage=storage, pid=os.getpid()))
            release = self.root / f"control/{model}.release.json"
            deadline = time.monotonic() + 600
            while not release.exists():
                require(time.monotonic() < deadline, "Paired launch barrier timed out")
                time.sleep(2)
            time.sleep(max(0, read(release)["start_at"] - time.time()))
            self.free_devices(arm)
            cmd = self.command(model, arm)
            begun = time.time()
            logfile = self.root / f"logs/{tag}.log"
            with logfile.open("x") as stream:
                process = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
                while process.poll() is None:
                    path = self.output(model, arm) / "status.json"
                    if path.exists():
                        try:
                            write(self.root / f"control/{tag}.status.json", read(path))
                        except (OSError, ValueError):
                            pass
                    time.sleep(15)
            write(self.root / f"logs/{tag}.exit.json", dict(command=cmd, returncode=process.returncode,
                  started_unix=begun, finished_unix=time.time(), logfile=str(logfile)))
            require(process.returncode == 0, f"Training/evaluation failed; see {logfile}")
            result = self.complete(model, arm)
            result["retention"] = self.retain_results(model, arm, result)
            write(self.root / f"control/{tag}.done.json", result)
        except Exception as error:
            write(self.root / f"control/{tag}.failed.json", dict(error=str(error), time=time.time(),
                  traceback=traceback.format_exc(), automatic_retries=False))
            raise
        finally:
            if started_container:
                # This worker owns this uniquely named container; no other arm is stopped.
                subprocess.run(["docker", "stop", "-t", "10", self.container(model, arm)], check=False)

    def detach(self, mode, model=None, arm=None, handoff=None):
        if mode == "worker":
            self.require_target(model, arm)
        tag = f"{model}_{arm}" if mode == "worker" else "coordinator"
        if handoff:
            require(mode == "coordinator", "Only coordinators accept campaign handoffs")
            tag += "-after-polarformer100k"
        claim = self.root / f"control/{tag}.launch.json"
        with claim.open("x") as stream:
            json.dump(dict(state="claimed", time=time.time()), stream)
        cmd = [sys.executable, str(self.root / "code/tasks/detection_3d/campaign.py"), mode,
               "--config", str(self.config_path)]
        if model:
            cmd += ["--model", model, "--arm", arm]
        if handoff:
            cmd += ["--handoff", str(handoff)]
        with (self.root / f"logs/{tag}.controller.log").open("x") as stream:
            process = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                       start_new_session=True, close_fds=True)
        write(claim, dict(state="spawned", pid=process.pid, command=cmd, started_unix=time.time()))
        return dict(tag=tag, pid=process.pid)

    def remote(self, arm, *args):
        require(arm in self.arms, "Arm is not enabled in this campaign")
        cmd = ["python3", str(self.root / "code/tasks/detection_3d/campaign.py"), *args,
               "--config", str(self.config_path), "--arm", arm]
        node = self.config["nodes"][arm]
        if socket.gethostname() != node["hostname"]:
            import shlex

            cmd = ["ssh", "-n", "-oBatchMode=yes", "-oConnectTimeout=15", "-p", "36000",
                   f"root@{node['ip']}", shlex.join(cmd)]
        return subprocess.run(cmd, check=True, timeout=90, capture_output=True, text=True)

    def wait_handoff(self, path):
        record = read(path)
        require(record["schema"] == "polarformer-campaign-handoff-v1"
                and record["parent_root"] == str(self.root)
                and record["model"] == "polarformer", "Invalid campaign handoff")
        child = Campaign(record["child_config"])
        require(child.run_models == ("polarformer",) and child.budget("polarformer") == 100000
                and child.root != self.root
                and {a: n["ip"] for a, n in child.config["nodes"].items()}
                == {a: n["ip"] for a, n in self.config["nodes"].items()}, "Unexpected continuation campaign")
        while True:
            child.check_failure("polarformer")
            status = child.root / "campaign_status.json"
            if status.exists():
                state = read(status)
                require(state["stage"] != "blocked", f"Continuation blocked: {status}")
                if state["stage"] == "complete":
                    for arm in ARMS:
                        done = read(child.root / f"control/polarformer_{arm}.done.json")
                        exit_record = read(child.root / f"logs/polarformer_{arm}.exit.json")
                        require(done["status"] == "complete" and done["candidate_count"] == 45
                                and exit_record["returncode"] == 0, "Incomplete continuation result")
                    return
            write(self.root / "campaign_status.json", dict(stage="waiting_continuation", model="polarformer",
                  budget=100000, child_root=str(child.root), next_model="sparsebev", time=time.time()))
            time.sleep(30)

    def coordinate(self, handoff=None):
        lock = open(self.root / "control/coordinator.lock", "a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            models = self.run_models
            if handoff:
                require(models == MODELS, "Only the original full campaign can accept this handoff")
                self.wait_handoff(handoff)
                models = MODELS[1:]
            for model in models:
                self.qualification_check(model)
            for model in models:
                number = models.index(model) + 1
                while True:
                    try:
                        for arm in self.arms:
                            self.remote(arm, "available", "--model", model)
                        break
                    except subprocess.CalledProcessError as error:
                        write(self.root / "campaign_status.json", dict(stage="waiting_resources", batch=number,
                              model=model, error=error.stderr[-2000:], time=time.time()))
                        time.sleep(60)
                write(self.root / "campaign_status.json", dict(stage="launching", batch=number,
                      model=model, time=time.time()))
                for arm in self.arms:
                    self.remote(arm, "spawn", "--model", model)
                deadline = time.monotonic() + 600
                while not all((self.root / f"control/{model}_{arm}.ready.json").exists() for arm in self.arms):
                    self.check_failure(model)
                    require(time.monotonic() < deadline, "Paired readiness timed out")
                    time.sleep(2)
                write(self.root / f"control/{model}.release.json", dict(start_at=time.time() + 10, paired=len(self.arms) == 2))
                write(self.root / "campaign_status.json", dict(stage="running", batch=number, model=model,
                      next_model=models[number] if model != models[-1] else None, time=time.time()))
                while not all((self.root / f"control/{model}_{arm}.done.json").exists() for arm in self.arms):
                    self.check_failure(model)
                    time.sleep(30)
                for arm in self.arms:
                    require(read(self.root / f"logs/{model}_{arm}.exit.json")["returncode"] == 0, "Nonzero exit")
            write(self.root / "campaign_status.json", dict(stage="complete", models=models, time=time.time()))
        except Exception as error:
            write(self.root / "campaign_status.json", dict(stage="blocked", error=str(error),
                  traceback=traceback.format_exc(), time=time.time(), automatic_retries=False))
            raise

    def check_failure(self, model):
        for arm in self.arms:
            path = self.root / f"control/{model}_{arm}.failed.json"
            require(not path.exists(), f"Worker failed: {path}; see its evidence; no automatic retry")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "available", "spawn", "worker", "launch", "coordinator"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model", choices=SUPPORTED_MODELS)
    parser.add_argument("--arm", choices=ARMS, default="gt_only")
    parser.add_argument("--handoff", type=Path)
    args = parser.parse_args()
    campaign = Campaign(args.config)
    if args.mode == "plan":
        print(json.dumps(campaign.plan(), indent=2))
    elif args.mode == "available":
        campaign.require_target(args.model, args.arm)
        print(json.dumps(dict(node=campaign.free_devices(args.arm),
                              storage=campaign.check_storage(args.model, args.arm))))
    elif args.mode == "spawn":
        print(json.dumps(campaign.detach("worker", args.model, args.arm)))
    elif args.mode == "worker":
        campaign.worker(args.model, args.arm)
    elif args.mode == "launch":
        for model in campaign.run_models:
            campaign.qualification_check(model)
        print(json.dumps(campaign.detach("coordinator", handoff=args.handoff)))
    else:
        campaign.coordinate(args.handoff)


if __name__ == "__main__":
    main()
