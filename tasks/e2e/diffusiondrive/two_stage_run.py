"""Isolated two-stage training with full-state boundaries and periodic validation."""
import argparse
import copy
import fcntl
import hashlib
import json
import math
import os
import pickle
import shutil
import sys
import traceback
from pathlib import Path

from configure import BUDGETS, make_config, validate
from e2e_image_protocol import image_spec, runtime_protocol
from qualify import check_bundle, command, qualify, write

STAGE1_SELECTION = "maximum Stage1 validation mAP_10class; earlier step wins ties; test excluded"


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def check_coverage(destination, count):
    collection = json.loads((destination / "rank_audit/collection.json").read_text())
    if (collection["status"] != "complete" or collection["world_size"] != 8
            or collection["ordered_indices"] != list(range(count))
            or len(set(collection["sample_tokens"])) != count):
        raise ValueError("Incomplete eight-rank coverage")
    indices, tokens = [], []
    for rank in range(8):
        part = json.loads((destination / "rank_audit" / f"rank_{rank}.json").read_text())
        if part["status"] != "complete" or part["world_size"] != 8 or part["rank"] != rank:
            raise ValueError("Invalid rank receipt")
        indices.extend(part["indices"])
        tokens.extend(part["sample_tokens"])
    if indices != collection["ordered_indices"] or tokens != collection["sample_tokens"]:
        raise ValueError("Rank and merged predictions differ")
    return tokens


def select_stage1_checkpoint(root: Path, arm: str, early_stop: dict | None = None) -> dict:
    """Select only from this arm's completed, successful Stage1 validation grid."""
    if arm not in ("gt_only", "gt_virtual"):
        raise ValueError("Unknown Stage1 arm")
    protocol = json.loads((root / "protocol.json").read_text())
    steps = protocol["budgets"]["1"]
    planned_steps = steps
    interval = protocol["validation_every"]
    if early_stop is not None:
        steps = early_stop.get("completed_step")
        if (early_stop.get("arm") != arm or type(steps) is not int
                or not 0 < steps < planned_steps or steps % interval
                or not isinstance(early_stop.get("reason"), str) or not early_stop["reason"].strip()):
            raise ValueError("Invalid explicit Stage1 early-stop policy")
    work = root / "runs" / f"{arm}_stage1_seed0"
    check_bundle(work / f"full_iter_{steps:06d}", 8, steps)
    logs = root / "execution" / arm / "logs"
    final_exit = json.loads((logs / f"stage1_train_to_{steps:06d}.exit.json").read_text())
    if final_exit["returncode"] != 0:
        raise ValueError("Stage1 training has not completed successfully")
    candidates = []
    for step in range(interval, steps + 1, interval):
        phase = f"stage1_val_{step:06d}"
        destination = root / "evaluation" / arm / phase
        metrics = json.loads((destination / "detection_metrics.json").read_text())
        receipt = json.loads((destination / "receipt.json").read_text())
        exit_record = json.loads((logs / (phase + ".exit.json")).read_text())
        checkpoint = work / f"full_iter_{step:06d}" / "model.pth"
        score = float(metrics["mAP_10class"])
        if (not math.isfinite(score) or not 0 <= score <= 1 or metrics.get("samples") != 340
                or exit_record["returncode"] != 0 or receipt["status"] != "complete"
                or receipt["stage"] != 1 or receipt["split"] != "val"
                or receipt["world_size"] != 8 or receipt["samples"] != 340
                or Path(receipt["checkpoint"]).resolve() != checkpoint.resolve()):
            raise ValueError(f"Invalid Stage1 candidate: {phase}")
        candidates.append(dict(step=step, mAP=score, checkpoint=str(checkpoint),
                               checkpoint_sha256=receipt["checkpoint_sha256"]))
    if not candidates:
        raise ValueError("No Stage1 validation candidates")
    selected = min(candidates, key=lambda row: (-row["mAP"], row["step"]))
    check_bundle(Path(selected["checkpoint"]).parent, 8, selected["step"])
    if digest(selected["checkpoint"]) != selected["checkpoint_sha256"]:
        raise ValueError("Selected Stage1 checkpoint changed since validation")
    check_coverage(root / "evaluation" / arm / f"stage1_val_{selected['step']:06d}", 340)
    return dict(status="complete", arm=arm, selected_step=selected["step"], **selected,
                criterion=STAGE1_SELECTION, candidates=candidates, evaluation_world_size=8,
                test_used_for_selection=False, source_root=str(root),
                stage1_planned_steps=planned_steps, stage1_completed_boundary=steps,
                stage1_budget_complete=steps == planned_steps, early_stop=early_stop)


def bind_stage1_parent(cfg, checkpoint: Path) -> None:
    hooks = [hook for hook in cfg.custom_hooks if hook.get("type") == "DiffusionDriveTwoStageContractHook"]
    if len(hooks) != 1:
        raise ValueError("Exactly one two-stage contract hook is required")
    cfg.load_from = str(checkpoint)
    hooks[0]["stage1_checkpoint"] = cfg.load_from
    cfg.resume_from = None
    validate(cfg, 2, cfg.load_from)


def check_branch_source(source: Path, runtime: Path, attempt: str) -> dict:
    """Reuse model qualification only for an orchestration-only revision."""
    protocol = json.loads((source / "protocol.json").read_text())
    for arm in ("gt_only", "gt_virtual"):
        gate = json.loads((source / "qualification" / attempt / arm / "ready.json").read_text())
        if gate["status"] != "passed" or gate["protocol_sha256"] != digest(source / "protocol.json"):
            raise ValueError("Source paired qualifications are incomplete or changed")
    source_runtime = Path(json.loads((source / "execution/gt_virtual/logs/stage1_train_to_002000.command.json").read_text())["cwd"])
    if digest(source_runtime / "runtime_manifest.json") != protocol["runtime_manifest_sha256"]:
        raise ValueError("Source runtime manifest changed")
    old = json.loads((source_runtime / "runtime_manifest.json").read_text())["files"]
    new = json.loads((runtime / "runtime_manifest.json").read_text())["files"]
    changed = sorted(name for name in old.keys() | new.keys() if old.get(name) != new.get(name))
    if changed != ["two_stage_run.py"]:
        raise ValueError(f"Only the stage-selection coordinator may change: {changed}")
    return dict(source_root=str(source), source_protocol_sha256=digest(source / "protocol.json"),
                source_runtime=str(source_runtime), qualification_attempt=attempt,
                changed_runtime_files=changed, model_training_evaluation_code_unchanged=True)


def prepare_stage2_branch(args) -> None:
    """Keep a wrong-parent Stage2 attempt immutable and start a separate branch."""
    from mmcv import Config
    source = args.stage1_source_root
    if source is None or source.resolve() == args.root.resolve():
        raise ValueError("A separate Stage1 source root is required")
    if (args.root / "protocol.json").exists():
        raise FileExistsError("Stage2 branch already configured")
    reuse = check_branch_source(source, args.runtime, args.attempt)
    protocol = json.loads((source / "protocol.json").read_text())
    early_stop = None
    if args.stage1_stop_step is not None:
        if (args.arm not in ("gt_only", "gt_virtual") or not args.stage1_stop_reason
                or not args.stage1_stop_reason.strip()
                or not 0 < args.stage1_stop_step < protocol["budgets"]["1"]
                or args.stage1_stop_step % protocol["validation_every"]):
            raise ValueError("Stage1 early stop requires one arm, a completed boundary and an explicit reason")
        early_stop = dict(arm=args.arm, completed_step=args.stage1_stop_step,
                          reason=args.stage1_stop_reason)
    elif args.stage1_stop_reason:
        raise ValueError("Stage1 stop reason requires a stop step")
    configs = args.root / "configs"
    configs.mkdir(parents=True, exist_ok=False)
    runs = []
    for item in protocol["runs"]:
        if item["stage"] != 2 or (args.arm is not None and item["arm"] != args.arm):
            continue
        path = Path(item["config"])
        if digest(path) != protocol["configs"][path.name]:
            raise ValueError("Source config changed")
        cfg = Config.fromfile(str(path))
        work = args.root / "runs" / f"{item['arm']}_stage2_seed0"
        cfg.work_dir, cfg.resume_from = str(work), None
        for split in ("train", "val", "test"):
            cfg.data[split].work_dir = str(work)
        target = configs / path.name
        cfg.dump(str(target))
        runs.append(dict(arm=item["arm"], stage=2, steps=item["steps"], config=str(target), work_dir=str(work)))
    protocol.update(stage1_selection=STAGE1_SELECTION, stage1_source_root=str(source),
                    qualification_reuse=reuse, initialization="Own best validation Stage1; new Stage2 optimizer/scheduler/RNG",
                    runs=runs, runtime_manifest_sha256=digest(args.runtime / "runtime_manifest.json"),
                    configs={p.name: digest(p) for p in configs.glob("*.py")},
                    parent_resolution="Best completed Stage1 validation; before any Stage2 command",
                    stage1_early_stop=early_stop)
    write(args.root / "protocol.json", protocol)


def prepare(args):
    from fit_anchors import fit
    root = args.root
    if (root / "protocol.json").exists():
        raise FileExistsError("Protocol already frozen")
    counts = {}
    for name, expected in (("gt_train", 10368), ("mixed_train", 53379), ("gt_val", 340), ("gt_test", 578)):
        with (args.infos / (name + ".pkl")).open("rb") as stream:
            rows = pickle.load(stream)["infos"]
        if len(rows) != expected:
            raise ValueError(f"Frozen split changed: {name}")
        for row in (rows[0], rows[-1]):
            paths = [row["lidar_path"], *(camera["data_path"] for camera in row["cams"].values())]
            if len(paths) != 5 or any(not Path(path).is_file() for path in paths):
                raise ValueError("Dataset files are unavailable")
        counts[name] = len(rows)
    assets = root / "assets"
    assets.mkdir(exist_ok=True)
    if not digest(args.backbone).startswith("19c8e357"):
        raise ValueError("Only the pinned ImageNet ResNet50 is permitted")
    backbone = assets / "resnet50-19c8e357.pth"
    shutil.copy2(args.backbone, backbone)
    configs = root / "configs"
    configs.mkdir(exist_ok=False)
    runs = []
    for arm in ("gt_only", "gt_virtual"):
        name = "gt_train.pkl" if arm == "gt_only" else "mixed_train.pkl"
        target = root / "anchors" / arm
        source = args.reuse_anchors / arm if args.reuse_anchors else None
        if source is not None and (source / "receipt.json").is_file():
            receipt = json.loads((source / "receipt.json").read_text())
            if receipt["input_sha256"] != digest(args.infos / name):
                raise ValueError("Cached train-only anchors use different infos")
            for file, expected in receipt["files"].items():
                if digest(source / file) != expected:
                    raise ValueError("Cached anchor changed")
            shutil.copytree(source, target)
        else:
            fit(args.infos / name, target)
        stage1 = root / "runs" / f"{arm}_stage1_seed0/full_iter_100000/model.pth"
        for stage, steps in BUDGETS.items():
            cfg = make_config(args.runtime, root, args.infos, args.datasets, arm, stage, steps, backbone, stage1)
            path = configs / f"{arm}_stage{stage}_seed0.py"
            cfg.dump(str(path))
            runs.append(dict(arm=arm, stage=stage, steps=steps, config=str(path), work_dir=cfg.work_dir))
    write(root / "protocol.json", dict(
        status="configured_not_launched", model="DiffusionDrive map-free two-stage", seeds=[0],
        world_size=8, batch_by_stage={"1": 64, "2": 48}, budgets=BUDGETS, counts=counts,
        sampler="pooled_random_group_permutations; chronological within groups; no fixed domain quota",
        mixed_expected_fractions=dict(gt=10368/53379, virtual=43011/53379),
        initialization="ImageNet only; each arm trains its own Stage1; Stage2 resets optimizer/scheduler",
        stage1_selection=STAGE1_SELECTION, validation_every=2000,
        evaluation="eight ranks, same frozen GT val/test, Stage1 detection and Stage2 planning",
        selection="minimum Stage2 validation average prefix-L2; earlier step wins ties; test once",
        checkpoint_policy="full state every 2000; preserve all new bundles and existing experiments",
        image_protocol=runtime_protocol(), model_input_wh=image_spec(runtime_protocol())["model_size"],
        source_image_wh=[1280, 704], ego_status="zero fallback, not measured CAN",
        backbone_sha256=digest(backbone), runtime_manifest_sha256=digest(args.runtime / "runtime_manifest.json"),
        info_hashes={p.name: digest(p) for p in args.infos.glob("*.pkl") if p.name in
                     ("gt_train.pkl", "mixed_train.pkl", "gt_val.pkl", "gt_test.pkl")},
        configs={p.name: digest(p) for p in configs.glob("*.py")}, runs=runs,
        official_nuscenes_result=False))


def evaluate(args, cfg, checkpoint, destination, operational, phase, stage, split="val"):
    if destination.exists():
        raise FileExistsError(f"Evaluation attempt already exists: {destination}")
    destination.mkdir(parents=True)
    evaluation = copy.deepcopy(cfg)
    evaluation.data.test = copy.deepcopy(cfg.data.val if split == "val" else cfg.data.test)
    evaluation.eval_config = copy.deepcopy(evaluation.data.test.eval_config)
    evaluation.data.samples_per_gpu, evaluation.data.workers_per_gpu = 1, 0
    evaluation.work_dir = str(destination)
    evaluation.data.test.work_dir = str(destination)
    # Stage1 metrics use the existing custom-data evaluator, not official nuScenes scene lists.
    if stage == 1:
        evaluation.evaluation.eval_mode.with_det = False
    config = destination / "config.py"
    evaluation.dump(str(config))
    env = dict(os.environ, DD_TWO_STAGE=str(stage), E2E_EVAL_AUDIT_DIR=str(destination / "rank_audit"),
               DD_PLANNING_METRICS_FILE=str(destination / "planning_metrics.json"))
    command(operational, args.runtime, phase, [sys.executable, "-m", "torch.distributed.run",
            "--nproc_per_node=8", "--master_port=29882", "two_stage_evaluate.py", str(config), str(checkpoint),
            "--launcher", "pytorch", "--deterministic", "--seed", "0", "--eval", "bbox",
            "--out", str(destination / "predictions.pkl")], env)
    count, eligible = (340, 220) if split == "val" else (578, 374)
    tokens = check_coverage(destination, count)
    if stage == 2:
        metrics = json.loads((destination / "planning_metrics.json").read_text())
        if (metrics["status"] != "complete" or metrics["predictions"] != count
                or metrics["eligible_samples"] != eligible or not math.isfinite(metrics["metrics"]["L2"]["average"])):
            raise ValueError("Invalid planning metrics")
    else:
        from detection_metrics.evaluation import evaluate as detection_evaluate
        with Path(evaluation.data.test.ann_file).open("rb") as stream:
            infos = pickle.load(stream)["infos"]
        with (destination / "predictions.pkl").open("rb") as stream:
            results = pickle.load(stream)
        values = {}
        for token, item in zip(tokens, results):
            item = item["img_bbox"]
            boxes = item["boxes_3d"]
            if hasattr(boxes, "gravity_center"):
                boxes = boxes.tensor.clone()
                raise ValueError("Expected native SparseBox3D center-based decoded tensor")
            values[token] = dict(boxes=boxes.numpy(), scores=item["scores_3d"].numpy(),
                                 labels=item["labels_3d"].numpy())
        metrics = detection_evaluate(infos, values)
        write(destination / "detection_metrics.json", metrics)
    write(destination / "receipt.json", dict(status="complete", stage=stage, split=split,
          world_size=8, samples=count, checkpoint=str(checkpoint), checkpoint_sha256=digest(checkpoint)))
    return metrics


def reuse_training(args, source, out):
    """Reuse successful train/resume only when changes are confined to evaluation."""
    receipt = json.loads((source / "receipt.json").read_text())
    if receipt["status"] != "passed" or receipt["world_size"] != 8 or receipt["arm"] != args.arm:
        raise ValueError("Successful paired-arm training receipt required")
    old_runtime = Path(json.loads((source / "logs/stage1_initial.command.json").read_text())["cwd"])
    old = json.loads((old_runtime / "runtime_manifest.json").read_text())["files"]
    new = json.loads((args.runtime / "runtime_manifest.json").read_text())["files"]
    changed = {name for name in old.keys() | new.keys() if old.get(name) != new.get(name)}
    if changed - {"two_stage_run.py", "two_stage_evaluate.py", "evaluation_compat.py"}:
        raise ValueError("Training code changed; cannot reuse training qualification")
    parent = json.loads((source.parents[2] / "protocol.json").read_text())
    current = json.loads((args.root / "protocol.json").read_text())
    for key in ("info_hashes", "backbone_sha256", "image_protocol", "batch_by_stage", "budgets", "sampler"):
        if parent[key] != current[key]:
            raise ValueError(f"Training protocol changed: {key}")
    for stage in (1, 2):
        check_bundle(source / f"stage{stage}/full_iter_000003", 8, 3)
        for phase in ("initial", "resume"):
            path = source / "logs" / f"stage{stage}_{phase}.exit.json"
            if json.loads(path.read_text())["returncode"] != 0:
                raise ValueError("Training qualification failed")
        for rank in range(8):
            state = json.loads((source / f"stage{stage}/resume_rank_{rank}.json").read_text())
            if state["status"] != "restored" or state["resumed_at_iter"] != 2:
                raise ValueError("Missing eight-rank restoration evidence")
    out.mkdir(parents=True, exist_ok=False)
    write(out / "training_reuse.json", dict(source=str(source), changed_runtime_files=sorted(changed),
          training_receipt_sha256=digest(source / "receipt.json"), protocol_sha256=digest(source.parents[2] / "protocol.json"),
          stages=[1, 2], world_size=8, evaluation_only_change=True))


def qualification(args):
    from mmcv import Config
    args.backbone = args.root / "assets/resnet50-19c8e357.pth"
    args.world_size = 8
    out = args.root / "qualification" / args.attempt / args.arm
    reused = getattr(args, "reuse_training", None)
    if reused:
        reuse_training(args, reused, out)
    elif args.reuse_stage1:
        source = args.root / "qualification" / args.reuse_stage1 / args.arm
        check_bundle(source / "stage1/full_iter_000003", 8, 3)
        for phase in ("stage1_initial", "stage1_resume"):
            if json.loads((source / "logs" / (phase + ".exit.json")).read_text())["returncode"] != 0:
                raise ValueError("Cannot reuse failed Stage1 qualification")
        for rank in range(8):
            state = json.loads((source / "stage1" / f"resume_rank_{rank}.json").read_text())
            if state["status"] != "restored" or state["resumed_at_iter"] != 2:
                raise ValueError("Stage1 recovery evidence is missing")
        out.mkdir(parents=True, exist_ok=False)
        old_runtime = Path(json.loads((source / "logs/stage1_initial.command.json").read_text())["cwd"])
        old_manifest = json.loads((old_runtime / "runtime_manifest.json").read_text())
        new_manifest = json.loads((args.runtime / "runtime_manifest.json").read_text())
        changed = {name for name in set(old_manifest["files"]) | set(new_manifest["files"])
                   if old_manifest["files"].get(name) != new_manifest["files"].get(name)}
        if changed - {"configure.py", "two_stage_run.py"}:
            raise ValueError("Model or data code changed; Stage1 cannot be reused")
        check = make_config(args.runtime, args.root, args.infos, args.datasets,
                            args.arm, 1, 8, args.backbone)
        before = Config.fromfile(str(source / "stage1.py"))
        for key in ("model", "data", "optimizer", "lr_config", "fp16"):
            left, right = copy.deepcopy(check[key]), copy.deepcopy(before[key])
            if key == "data":
                for split in ("train", "val", "test"):
                    left[split].work_dir = right[split].work_dir
            if left != right:
                raise ValueError(f"Stage1 configuration changed: {key}")
        shutil.copy2(source / "stage1.py", out / "stage1.py")
        previous = source / "stage1/full_iter_000003/model.pth"
        cfg = make_config(args.runtime, args.root, args.infos, args.datasets,
                          args.arm, 2, 8, args.backbone, previous)
        cfg.work_dir = str(out / "stage2")
        for split in ("train", "val", "test"):
            cfg.data[split].work_dir = cfg.work_dir
        cfg.log_config.interval = 1
        cfg.custom_hooks[-1].update(interval=2, stop_after=2, checkpoint_iters=[2, 3])
        cfg.dump(str(out / "stage2.py"))
        prefix = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=8",
                  "--master_port=29871", "tools/train.py"]
        command(out, args.runtime, "stage2_initial", prefix + [str(out / "stage2.py"),
                "--launcher", "pytorch", "--deterministic", "--no-validate", "--seed", "0"])
        check_bundle(out / "stage2/full_iter_000002", 8, 2)
        cfg.resume_from = str(out / "stage2/full_iter_000002/manifest.json")
        cfg.custom_hooks[-1]["stop_after"] = 3
        cfg.dump(str(out / "stage2_resume.py"))
        command(out, args.runtime, "stage2_resume", prefix + [str(out / "stage2_resume.py"),
                "--launcher", "pytorch", "--deterministic", "--no-validate", "--seed", "0"])
        check_bundle(out / "stage2/full_iter_000003", 8, 3)
        for rank in range(8):
            state = json.loads((out / "stage2" / f"resume_rank_{rank}.json").read_text())
            if state["status"] != "restored" or state["resumed_at_iter"] != 2:
                raise ValueError("Stage2 recovery evidence is missing")
        write(out / "stage1_reuse.json", dict(source=str(source), changed_runtime_files=sorted(changed),
              unchanged_stage1_config=True, parent=str(previous), parent_sha256=digest(previous)))
    else:
        qualify(args)
    trained = reused or out
    cfg = Config.fromfile(str(trained / "stage2.py"))
    # A real eight-rank validation also exercises the map-free inference path and collector.
    evaluate(args, cfg, trained / "stage2/full_iter_000003/model.pth", out / "validation", out,
             "validation", 2)
    cfg1 = Config.fromfile(str(trained / "stage1.py"))
    stage1_model = (args.root / "qualification" / args.reuse_stage1 / args.arm if args.reuse_stage1 else trained)
    evaluate(args, cfg1, stage1_model / "stage1/full_iter_000003/model.pth", out / "detection_validation", out,
             "detection_validation", 1)
    write(out / "ready.json", dict(status="passed", arm=args.arm, eight_rank_train_resume_eval=True,
          runtime_manifest_sha256=digest(args.runtime / "runtime_manifest.json"),
          protocol_sha256=digest(args.root / "protocol.json")))


def run(args):
    from mmcv import Config
    root, runtime = args.root, args.runtime
    operational = root / "execution" / args.arm
    operational.mkdir(parents=True, exist_ok=True)
    with (operational / "coordinator.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = json.loads((root / "protocol.json").read_text())
        source = Path(protocol.get("stage1_source_root", root))
        if "stage1_source_root" in protocol:
            reuse = check_branch_source(source, runtime, args.attempt)
            if reuse != protocol["qualification_reuse"]:
                raise ValueError("Stage1 source or qualification changed")
            parent = json.loads((source / "protocol.json").read_text())
            for key in ("budgets", "batch_by_stage", "sampler", "image_protocol", "info_hashes"):
                if protocol[key] != parent[key]:
                    raise ValueError(f"Stage2 branch changed frozen setting: {key}")
        else:
            for arm in ("gt_only", "gt_virtual"):
                gate = json.loads((root / "qualification" / args.attempt / arm / "ready.json").read_text())
                if gate["status"] != "passed" or gate["protocol_sha256"] != digest(root / "protocol.json"):
                    raise ValueError("Both paired qualifications must pass before formal training")
        if protocol["stage1_selection"] != STAGE1_SELECTION:
            raise ValueError("Best-Stage1 selection requires a new frozen protocol")
        if protocol["runtime_manifest_sha256"] != digest(runtime / "runtime_manifest.json"):
            raise ValueError("Runtime changed")
        manifest = json.loads((runtime / "runtime_manifest.json").read_text())
        for name, expected in manifest["files"].items():
            if digest(runtime / name) != expected:
                raise ValueError(f"Runtime file changed: {name}")
        for name, expected in protocol["configs"].items():
            if digest(root / "configs" / name) != expected:
                raise ValueError("Frozen config changed")
        for name, expected in protocol["info_hashes"].items():
            if digest(args.infos / name) != expected:
                raise ValueError("Frozen input changed")
        stage2_candidates = []
        for item in (row for row in protocol["runs"] if row["arm"] == args.arm):
            stage, steps, work = item["stage"], item["steps"], Path(item["work_dir"])
            cfg = Config.fromfile(item["config"])
            if stage == 2:
                selected_stage1 = select_stage1_checkpoint(source, args.arm, protocol.get("stage1_early_stop"))
                bind_stage1_parent(cfg, Path(selected_stage1["checkpoint"]))
                write(root / "evaluation" / args.arm / "stage1_selection.json", selected_stage1)
                write(operational / "stage_transition.json", dict(status="verified", parent=cfg.load_from,
                      parent_sha256=selected_stage1["checkpoint_sha256"], selected_step=selected_stage1["step"],
                      selection_criterion=STAGE1_SELECTION, test_used_for_selection=False,
                      optimizer_reset=True, scheduler_reset=True, stage2_start_iter=0,
                      stage1_early_stop=selected_stage1["early_stop"],
                      stage1_completed_boundary=selected_stage1["stage1_completed_boundary"]))
            else:
                validate(cfg, stage)
            previous = None
            for stop in range(2000, steps + 1, 2000):
                train = copy.deepcopy(cfg)
                train.custom_hooks[-1]["stop_after"] = stop
                train.resume_from = str(previous / "manifest.json") if previous else None
                path = operational / f"stage{stage}_to_{stop:06d}.py"
                if path.exists():
                    raise FileExistsError("Unresolved prior attempt; do not automatically retry")
                train.dump(str(path))
                command(operational, runtime, f"stage{stage}_train_to_{stop:06d}",
                    [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=8", "--master_port=29881",
                     "tools/train.py", str(path), "--launcher", "pytorch", "--no-validate", "--deterministic",
                     "--seed", "0", "--work-dir", str(work)])
                previous = work / f"full_iter_{stop:06d}"
                check_bundle(previous, 8, stop)
                phase = f"stage{stage}_val_{stop:06d}"
                metrics = evaluate(args, cfg, previous / "model.pth", root / "evaluation" / args.arm / phase,
                                   operational, phase, stage)
                if stage == 2:
                    stage2_candidates.append(dict(step=stop, l2=metrics["metrics"]["L2"]["average"],
                                                  checkpoint=str(previous / "model.pth")))
        selected = min(stage2_candidates, key=lambda row: (row["l2"], row["step"]))
        write(root / "evaluation" / args.arm / "selection.json", dict(status="complete", **selected,
              candidates=stage2_candidates, test_used_for_selection=False))
        evaluate(args, cfg, Path(selected["checkpoint"]), root / "evaluation" / args.arm / "test",
                 operational, "stage2_test", 2, "test")
        write(operational / "status.json", dict(status="complete", phase="test_complete", arm=args.arm))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "prepare-stage2-branch", "qualify", "run"))
    for name in ("root", "runtime", "infos", "datasets"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--backbone", type=Path)
    parser.add_argument("--reuse-anchors", type=Path)
    parser.add_argument("--arm", choices=("gt_only", "gt_virtual"))
    parser.add_argument("--attempt", default="initial")
    parser.add_argument("--reuse-stage1")
    parser.add_argument("--reuse-training", type=Path)
    parser.add_argument("--stage1-source-root", type=Path)
    parser.add_argument("--stage1-stop-step", type=int)
    parser.add_argument("--stage1-stop-reason")
    args = parser.parse_args()
    try:
        {"prepare": prepare, "prepare-stage2-branch": prepare_stage2_branch,
         "qualify": qualification, "run": run}[args.action](args)
    except Exception as error:
        write(args.root / "failures" / f"{args.action}_{args.arm}_{args.attempt}.json", dict(
            error=str(error), traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
