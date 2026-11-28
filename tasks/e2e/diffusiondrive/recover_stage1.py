"""One authorized full-state recovery, then the qualified best-parent Stage2.

Keep failed commands immutable. Publish links to successful continuation exits
so the existing complete-Stage1 selector sees one contiguous validation grid.
"""

import argparse
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def publish_exit(operational, original, phase):
    receipt = operational / "logs" / f"{phase}.exit.json"
    if read(receipt)["returncode"] != 0:
        raise ValueError("Cannot publish a failed continuation")
    target = original / "logs" / receipt.name
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    target.symlink_to(receipt)


def run(args):
    arm = "gt_only"
    source, root = args.source, args.root
    operational = root / "execution" / arm
    original = source / "execution" / arm
    launch = root.parent / "launch" / root.name / arm / "formal"
    launch.mkdir(parents=True, exist_ok=False)
    lock = Path("/tmp/geniedrive-e2e-fresh-20261108.lock").open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        occupancy = subprocess.check_output(["/opt/hyhal/bin/hy-smi", "--showpids"], text=True)
        if "No KFD PIDs currently running!" not in occupancy:
            raise RuntimeError("Node occupied; no recovery launched")
        # Model imports may initialize a device context; probe before importing.
        from mmcv import Config
        from qualify import check_bundle, command
        from two_stage_run import evaluate, select_stage1_checkpoint

        specification = read(root / "recovery_protocol.json")
        if digest(source / "protocol.json") != specification["source_protocol_sha256"]:
            raise ValueError("Frozen source protocol changed")
        if digest(args.runtime / "runtime_manifest.json") != specification["runtime_manifest_sha256"]:
            raise ValueError("Recovery runtime manifest changed")
        for name, expected in read(args.runtime / "runtime_manifest.json")["files"].items():
            if digest(args.runtime / name) != expected:
                raise ValueError(f"Runtime changed: {name}")
        protocol = read(source / "protocol.json")
        for name, expected in protocol["info_hashes"].items():
            if digest(args.infos / name) != expected:
                raise ValueError(f"Frozen input changed: {name}")
        gate = read(source / "qualification/initial/gt_only/ready.json")
        if gate["status"] != "passed" or gate["protocol_sha256"] != digest(source / "protocol.json"):
            raise ValueError("Source qualification missing")
        item = next(row for row in protocol["runs"] if row["arm"] == arm and row["stage"] == 1)
        config = Path(item["config"])
        if digest(config) != protocol["configs"][config.name]:
            raise ValueError("Frozen Stage1 config changed")
        cfg = Config.fromfile(str(config))
        work = Path(item["work_dir"])
        previous = work / f"full_iter_{args.resume_step:06d}"
        check_bundle(previous, 8, args.resume_step)
        if args.resume_step != specification["resume_step"] or cfg.runner.max_iters != 100000:
            raise ValueError("Recovery step or horizon differs")
        if cfg.fp16.loss_scale != 32.0:
            raise ValueError("Do not silently change fixed loss scale")
        for stop in range(args.resume_step + 2000, 100001, 2000):
            if (work / f"full_iter_{stop:06d}").exists() or (source / "evaluation" / arm / f"stage1_val_{stop:06d}").exists():
                raise FileExistsError(f"Continuation output already exists: {stop}")
        imports = cfg.get("custom_imports", dict(imports=[], allow_failed_imports=False))
        imports["imports"] = list(imports["imports"]) + ["gradient_diagnostics"]
        cfg.custom_imports = imports
        index = next(i for i, hook in enumerate(cfg.custom_hooks) if hook["type"] == "FullStateCheckpointHook")
        cfg.custom_hooks.insert(index, dict(type="NonfiniteGradientDiagnosticHook", priority="NORMAL",
                                          output_dir=str(root / "gradient_diagnostics")))
        write(launch / "command.json", dict(argv=sys.argv, pid=os.getpid(), started=time.time()))
        write(launch / "status.json", dict(status="running", phase="stage1_recovery", pid=os.getpid()))
        pointer = original / "successor.json"
        if pointer.exists():
            raise FileExistsError("GT-only already has an active successor")
        write(pointer, dict(active_root=str(root), launch_model=root.name, source_root=str(source),
                            recovery_protocol=str(root / "recovery_protocol.json")))
        for stop in range(args.resume_step + 2000, 100001, 2000):
            train = copy.deepcopy(cfg)
            train.resume_from = str(previous / "manifest.json")
            train.custom_hooks[-1]["stop_after"] = stop
            path = operational / f"stage1_to_{stop:06d}.py"
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                raise FileExistsError(path)
            train.dump(str(path))
            phase = f"stage1_train_to_{stop:06d}"
            command(operational, args.runtime, phase,
                    [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=8",
                     "--master_port=29881", "tools/train.py", str(path), "--launcher", "pytorch",
                     "--no-validate", "--deterministic", "--seed", "0", "--work-dir", str(work)])
            previous = work / f"full_iter_{stop:06d}"
            check_bundle(previous, 8, stop)
            if stop == 100000:
                publish_exit(operational, original, phase)
            phase = f"stage1_val_{stop:06d}"
            evaluate(args, cfg, previous / "model.pth", source / "evaluation" / arm / phase,
                     operational, phase, 1)
            publish_exit(operational, original, phase)
        selected = select_stage1_checkpoint(source, arm)
        write(root / "stage1_completed.json", dict(status="complete", selected=selected,
              original_root=str(source), preserved_failed_attempt=str(original / "logs/stage1_train_to_084000.exit.json")))
        if (args.stage2_root / "execution" / arm).exists():
            raise FileExistsError("Stage2 has an existing attempt; refusing duplicate")
        write(pointer, dict(active_root=str(args.stage2_root), launch_model=root.name,
                            stage1_recovery_root=str(root), selected_stage1_step=selected["selected_step"]))
        write(launch / "status.json", dict(status="running", phase="stage2_best_parent", pid=os.getpid()))
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join([str(args.stage2_runtime)] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p and p != str(args.runtime)])
        command(operational, args.stage2_runtime, "stage2_best_parent",
                [sys.executable, str(args.stage2_runtime / "two_stage_run.py"), "run",
                 "--root", str(args.stage2_root), "--runtime", str(args.stage2_runtime),
                 "--infos", str(args.infos), "--datasets", str(args.datasets), "--arm", arm], env)
        write(launch / "status.json", dict(status="complete", finished=time.time()))
        write(launch / "exit.json", dict(returncode=0, finished=time.time()))
    except Exception as error:
        value = dict(status="failed", error=str(error), traceback=traceback.format_exc(), failed=time.time())
        write(launch / "failure.json", value)
        write(launch / "status.json", value)
        write(launch / "exit.json", dict(returncode=1, finished=time.time()))
        raise
    finally:
        lock.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "root", "runtime", "infos", "datasets", "stage2-root", "stage2-runtime"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--resume-step", type=int, required=True)
    run(parser.parse_args())
