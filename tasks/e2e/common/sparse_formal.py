"""Reuse the established two-stage coordinator without substituting a planner."""
import json
import copy
import os
import shutil
import sys
from pathlib import Path

import _two_stage_run as runner
from configure import MODEL, validate


def bind_stage1_parent(cfg, checkpoint):
    hooks = [h for h in cfg.custom_hooks if h.get("type") == "SparseFormalContractHook"]
    if len(hooks) != 1:
        raise ValueError("Exactly one stage-transfer contract is required")
    cfg.load_from = str(checkpoint)
    cfg.resume_from = None
    hooks[0]["stage1_checkpoint"] = cfg.load_from
    for hook in cfg.custom_hooks:
        if hook.get("type") == "ImageProtocolContractHook":
            hook["parent"] = cfg.load_from
    validate(cfg, 2, cfg.load_from)


_prepare = runner.prepare
_qualify = runner.qualify


def qualify(args):
    source = os.environ.get("SPARSE_STAGE1_QUALIFICATION_SOURCE")
    if source:
        reuse_stage1(args, Path(source) / args.arm)
    else:
        _qualify(args)
    output = args.root / "qualification" / args.attempt / args.arm
    for stage, batch in ((1, 8), (2, 6)):
        for rank in range(8):
            record = json.loads((output / f"stage{stage}" / f"audit_000003_rank_{rank}.json").read_text())
            if record["image_shape"] != [batch, 4, 3, 704, 1280]:
                raise ValueError("Native eight-rank training image geometry was not confirmed")
            if MODEL == "momad" and stage == 2 and "head.motion_plan_head" not in record["temporal_modules"]:
                raise ValueError("MomAD momentum is absent from the full recovery state")


def reuse_stage1(args, source):
    """Recheck only changed Stage2 geometry; reuse unchanged real Stage1 evidence."""
    from mmcv import Config
    from configure import make_config
    from qualify import check_bundle, command

    out = args.root / "qualification" / args.attempt / args.arm
    previous = source / "stage1/full_iter_000003/model.pth"
    check_bundle(previous.parent, 8, 3)
    for phase in ("stage1_initial", "stage1_resume"):
        if json.loads((source / "logs" / (phase + ".exit.json")).read_text())["returncode"] != 0:
            raise ValueError("Cannot reuse failed Stage1 training")
    before = Config.fromfile(str(source / "stage1.py"))
    after = make_config(args.runtime, args.root, args.infos, args.datasets, args.arm, 1, 8, args.backbone)
    for key in ("model", "data", "optimizer", "optimizer_config", "lr_config", "fp16"):
        left, right = copy.deepcopy(after[key]), copy.deepcopy(before[key])
        if key == "model":
            for a, b, name in ((left.img_backbone, right.img_backbone, "pretrained"),
                               (left.head.det_head.instance_bank, right.head.det_head.instance_bank, "anchor")):
                if runner.digest(a[name]) != runner.digest(b[name]):
                    raise ValueError("Stage1 initialization asset changed")
                a[name] = b[name]
        if key == "data":
            for split in ("train", "val", "test"):
                left[split].work_dir = right[split].work_dir
        if left != right:
            raise ValueError(f"Stage1 configuration changed: {key}")
    old_runtime = Path(json.loads((source / "logs/stage1_initial.command.json").read_text())["cwd"])
    old = json.loads((old_runtime / "runtime_manifest.json").read_text())["files"]
    new = json.loads((args.runtime / "runtime_manifest.json").read_text())["files"]
    changed = {name for name in set(old) | set(new) if old.get(name) != new.get(name)}
    if changed - {"configure.py", "formal.py"}:
        raise ValueError(f"Stage1 model/data code changed: {changed}")
    for rank in range(8):
        state = json.loads((source / "stage1" / f"resume_rank_{rank}.json").read_text())
        if state["status"] != "restored" or state["resumed_at_iter"] != 2:
            raise ValueError("Stage1 eight-rank restoration is incomplete")
    out.mkdir(parents=True, exist_ok=False)
    (out / "stage1").symlink_to(source / "stage1", target_is_directory=True)
    shutil.copy2(source / "stage1.py", out / "stage1.py")
    runner.write(out / "stage1_reuse.json", dict(source=str(source), changed=sorted(changed),
                 unchanged_model_data_optimizer=True))
    cfg = make_config(args.runtime, args.root, args.infos, args.datasets, args.arm, 2, 8, args.backbone, previous)
    cfg.work_dir = str(out / "stage2")
    for split in ("train", "val", "test"):
        cfg.data[split].work_dir = cfg.work_dir
    cfg.log_config.interval = 1
    cfg.custom_hooks[-1].update(interval=2, stop_after=2, checkpoint_iters=[2, 3])
    prefix = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=8",
              "--master_port=29871", "tools/train.py"]
    for phase, stop in (("initial", 2), ("resume", 3)):
        cfg.custom_hooks[-1]["stop_after"] = stop
        cfg.resume_from = str(out / "stage2/full_iter_000002/manifest.json") if stop == 3 else None
        path = out / ("stage2.py" if stop == 2 else "stage2_resume.py")
        cfg.dump(str(path))
        command(out, args.runtime, f"stage2_{phase}", prefix + [str(path), "--launcher", "pytorch",
                "--deterministic", "--no-validate", "--seed", "0", "--work-dir", cfg.work_dir])
        check_bundle(out / "stage2" / f"full_iter_{stop:06d}", 8, stop)
    for rank in range(8):
        state = json.loads((out / "stage2" / f"resume_rank_{rank}.json").read_text())
        if state["status"] != "restored" or state["resumed_at_iter"] != 2:
            raise ValueError("Stage2 eight-rank restoration is incomplete")


def prepare(args):
    _prepare(args)
    path = args.root / "protocol.json"
    protocol = json.loads(path.read_text())
    protocol["model"] = {"sparsedrive": "SparseDrive-S map-free", "momad": "MomAD map-free"}[MODEL]
    protocol["native_planner"] = True
    protocol["qualification_scope"] = "new native-image runtime: both stages, eight-rank save/resume and val"
    runner.write(path, protocol)


runner.prepare = prepare
runner.bind_stage1_parent = bind_stage1_parent
runner.qualify = qualify

if __name__ == "__main__":
    runner.main()
