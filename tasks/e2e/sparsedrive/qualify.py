"""Real accelerator qualification, isolated from all formal checkpoints."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

from configure import make_config


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def command(root, runtime, name, argv, env=None):
    log = root / "logs" / f"{name}.log"
    receipt = log.with_suffix(".exit.json")
    if log.exists() or receipt.exists():
        raise FileExistsError(f"Refusing duplicate/unresolved command: {log}")
    log.parent.mkdir(parents=True, exist_ok=True)
    write(root / "status.json", dict(status="running", phase=name, log=str(log)))
    with log.open("x") as stream:
        child = subprocess.Popen(argv, cwd=runtime, env=env, stdout=stream, stderr=subprocess.STDOUT)
        write(log.with_suffix(".command.json"), dict(argv=argv, pid=child.pid, cwd=str(runtime)))
        result = child.wait()
    write(receipt, dict(returncode=result, argv=argv))
    if result:
        raise RuntimeError(f"{name} exited {result}; evidence: {log}")


def check_bundle(path, world, step):
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest["status"] != "complete" or manifest["world_size"] != world or manifest["completed_iters"] != step:
        raise ValueError(f"Incomplete full-state bundle: {path}")
    for name in ["model.pth"] + [f"rank_{rank}.pth" for rank in range(world)]:
        if not (path / name).is_file() or (path / name).stat().st_size == 0:
            raise ValueError(f"Missing checkpoint member: {path / name}")


def qualify(args):
    import torch
    from projects.mmdet3d_plugin.ops import deformable_aggregation_ext
    if not torch.cuda.is_available() or torch.cuda.device_count() < args.world_size or deformable_aggregation_ext is None:
        raise RuntimeError("Real accelerator and native aggregation extension are mandatory")
    output = args.root / "qualification" / args.attempt / args.arm
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    write(output / "environment.json", dict(torch=torch.__version__, hip=torch.version.hip,
        devices=torch.cuda.device_count(), native_extension=deformable_aggregation_ext.__file__))
    previous = None
    for stage in (1, 2):
        cfg = make_config(args.runtime, args.root, args.infos, args.datasets,
                          args.arm, stage, 8, args.backbone, previous, world_size=args.world_size)
        work = output / f"stage{stage}"
        cfg.work_dir = str(work)
        for split in ("train", "val", "test"):
            cfg.data[split].work_dir = str(work)
        # Keep the formal per-rank batch (8 / 6) even for a one-node smoke.
        cfg.log_config.interval = 1
        cfg.custom_hooks[-1].update(interval=2, stop_after=2, checkpoint_iters=[2, 3])
        path = output / f"stage{stage}.py"
        cfg.dump(str(path))
        prefix = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={args.world_size}",
                  "--master_port=29871", "tools/train.py"]
        command(output, args.runtime, f"stage{stage}_initial", prefix + [str(path), "--launcher", "pytorch",
                "--deterministic", "--no-validate", "--seed", "0", "--work-dir", str(work)])
        check_bundle(work / "full_iter_000002", args.world_size, 2)
        cfg.resume_from = str(work / "full_iter_000002/manifest.json")
        cfg.custom_hooks[-1]["stop_after"] = 3
        resumed = output / f"stage{stage}_resume.py"
        cfg.dump(str(resumed))
        command(output, args.runtime, f"stage{stage}_resume", prefix + [str(resumed), "--launcher", "pytorch",
                "--deterministic", "--no-validate", "--seed", "0", "--work-dir", str(work)])
        check_bundle(work / "full_iter_000003", args.world_size, 3)
        for rank in range(args.world_size):
            restored = json.loads((work / f"resume_rank_{rank}.json").read_text())
            if restored["status"] != "restored" or restored["resumed_at_iter"] != 2:
                raise ValueError("Full-state resume was not proved")
        previous = work / "full_iter_000003/model.pth"
    command(output, args.runtime, "prediction", [sys.executable, str(args.runtime / "smoke_predict.py"),
        "--config", str(output / "stage2.py"), "--checkpoint", str(previous),
        "--output", str(output / "prediction.json")])
    write(output / "receipt.json", dict(status="passed", arm=args.arm, world_size=args.world_size,
        stage1_steps=3, stage2_steps=3, per_rank_batch=[8, 6], stage_transition=True,
        restored_steps=[2, 2], map_free=True, formal_training_started=False,
        scope="finite-step accelerator qualification, not quality or convergence"))
    write(output / "status.json", dict(status="complete", phase="qualification"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("root", "runtime", "infos", "datasets", "backbone"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--arm", required=True, choices=("gt_only", "gt_virtual"))
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--attempt", required=True)
    args = parser.parse_args()
    try:
        qualify(args)
    except Exception as error:
        write(args.root / "qualification" / args.attempt / args.arm / "failure.json",
              dict(error=str(error), traceback=traceback.format_exc()))
        raise
