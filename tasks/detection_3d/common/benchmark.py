"""Isolated five-phase temporal runner; legacy experiment entrypoints are unchanged."""

import argparse
import datetime
import importlib.metadata
import json
import os
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from .experiment import (
    BUDGETS,
    SAVE_INTERVAL,
    candidate_steps,
    coverage_report,
    merge_predictions,
    require_candidate,
    resumed_lr_scale,
)
from .image_geometry import ImageGeometry
from .model_profiles import PROFILES, profile
from .periodic_validation import preserve_training_state, validation_due
from .prepare import digest
from .runner_data import TemporalUpdates, adapter_for, evaluation_infos, identity, to_device, worker_init
from .schema import FORMAT, HistoryPolicy
from .source_identity import SCHEMA as SOURCE_SCHEMA
from .source_identity import code_hashes, verify_runtime_sources
from .temporal import TemporalIndex


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def validate_infos(root):
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("format") != FORMAT or manifest.get("status") != "complete" or manifest["phases"] != list(range(5)):
        raise ValueError("Complete five-phase infos required")
    for name, metadata in manifest["files"].items():
        path = (root / name).resolve()
        if path.parent != root.resolve() or digest(path) != metadata["sha256"]:
            raise ValueError(f"Changed infos file: {name}")
    return manifest


def build(name, pretrained, frames, device, geometry=None, *, height_stage="fusion", height_parent=None, height_recipe=None):
    if name == "bevheight_plus":
        from ..bevheight_plus.runtime import build as build_height

        return build_height(pretrained, device, geometry, stage=height_stage, parent=height_parent,
                            parent_ema=bool(height_recipe))
    if name in PROFILES:
        from .upstream_runtime import build as build_native

        return build_native(name, pretrained, device, geometry)
    if name == "bevdepth":
        from tasks.detection_3d.bevdepth.model import build_model

        model = build_model(pretrained, num_frames=frames, geometry=geometry).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-5, weight_decay=1e-7)
    else:
        from tasks.detection_3d.bevformer.bootstrap import model_config, register

        register()
        from mmcv.runner import build_optimizer
        from mmdet3d.models import build_model

        cfg = model_config(pretrained, image_scale=float(geometry.affine[0, 0]) if geometry else .625)
        cfg.queue_length = frames
        model = build_model(cfg.model)
        model.init_weights()
        model.to(device)
        optimizer = build_optimizer(model, dict(type="AdamW", lr=2e-4, weight_decay=.01,
                                                paramwise_cfg=dict(custom_keys={"img_backbone": dict(lr_mult=.1)})))
    return model, optimizer


def rng_state(coverage):
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(), coverage=coverage)


def restore_rng(saved):
    random.setstate(saved["python"])
    np.random.set_state(saved["numpy"])
    torch.set_rng_state(saved["torch"])
    torch.cuda.set_rng_state(saved["cuda"])


def snapshot(run, model, optimizer, step, rank, world, protocol, coverage, device, height_training=None):
    merged = {}
    for domain, values in sorted(coverage.items()):
        values = torch.tensor(values, device=device)
        dist.all_reduce(values)
        merged[domain] = values.cpu().numpy()
    report = coverage_report(merged, step, world, protocol["mixed"],
                             protocol.get("sampling_policy", "balanced"), protocol["seed"],
                             protocol.get("sampling_transition"))
    final = run / f"checkpoint_{step:06d}"
    temporary = final.with_name(final.name + ".incomplete")
    if rank == 0:
        temporary.mkdir(exist_ok=False)
    dist.barrier()
    rank_state = rng_state(coverage)
    if height_training:
        rank_state["height_ema_buffers"] = height_training.rank_state()
    torch.save(rank_state, temporary / f"rank_{rank}.pth")
    if rank == 0:
        state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), step=step, protocol=protocol)
        if height_training:
            state["height_training"] = height_training.state_dict()
        torch.save(state, temporary / "full_state.pth")
    dist.barrier()
    if rank == 0:
        write_json(temporary / "manifest.json", dict(status="complete", step=step, world_size=world, coverage=report,
                                                     full_state_sha256=digest(temporary / "full_state.pth")))
        temporary.rename(final)
        write_json(run / "coverage.json", dict(step=step, domains=report))
    dist.barrier()


def predict(name, model, batch):
    if name in PROFILES:
        return model.predict(batch)
    if name == "bevdepth":
        outputs = model(batch["images"], batch["mats"])
        boxes, scores, labels = model.get_bboxes(outputs, [{}])[0]
    else:
        from tasks.detection_3d.bevformer.temporal_adapter import predict_fixed_window

        result = predict_fixed_window(model, batch)[0]["pts_bbox"]
        boxes3d = result["boxes_3d"]
        boxes = torch.cat([boxes3d.gravity_center, boxes3d.tensor[:, 3:]], dim=1)
        scores, labels = result["scores_3d"], result["labels_3d"]
    return dict(boxes=boxes.cpu().tolist(), scores=scores.cpu().tolist(), labels=labels.cpu().tolist())


def run_evaluation(name, model, infos, policy, split, output, rank, world, device, checkpoint_hash, limit=None, geometry=None):
    from .evaluation import evaluate

    identity = dict(checkpoint_sha256=checkpoint_hash, infos_sha256=digest(infos / "manifest.json"),
                    evaluation="fixed_window", split=split, limit=limit, world_size=world)
    if geometry and geometry.name != "scaled":
        identity["image_geometry"] = geometry.contract()
    metrics_path = output / "detection_metrics.json"
    if rank == 0:
        if output.exists():
            if not metrics_path.exists() or json.loads((output / "identity.json").read_text()) != identity:
                raise ValueError(f"Incomplete or mismatched evaluation directory: {output}")
        else:
            output.mkdir()
            write_json(output / "identity.json", identity)
    dist.barrier()
    index = TemporalIndex(infos, "gt", split, policy=policy)
    if limit:
        index.anchors = index.anchors[:limit]
    frame_ids = [a.frame_id for a in index.anchors]
    adapter = adapter_for(name, policy, training=False, geometry=geometry)
    model.eval()
    if not metrics_path.exists():
        predictions, indices = {}, list(range(rank, len(index), world))
        with torch.no_grad():
            for i in indices:
                sample = index[i]
                predictions[sample.current.frame_id] = predict(name, model, to_device(adapter.encode(sample), device))
        write_json(output / f"rank_{rank}.json", dict(status="complete", rank=rank, world_size=world,
                                                     indices=indices, predictions=predictions))
    dist.barrier()
    metrics = None
    if rank == 0:
        records = [json.loads((output / f"rank_{r}.json").read_text()) for r in range(world)]
        merged = merge_predictions(records, frame_ids)
        if metrics_path.exists():
            metrics = json.loads(metrics_path.read_text())
            if metrics["status"] != "complete" or metrics["samples"] != len(frame_ids):
                raise ValueError("Invalid saved evaluation result")
        else:
            truth = TemporalIndex(infos, "gt", split, policy=policy, allow_targets=True)
            truth.anchors = index.anchors
            metrics = evaluate(evaluation_infos(truth), merged)
            metrics.update(evaluation_world_size=world, temporal_sharding="independent fixed windows",
                           phases=list(range(5)), velocity_policy="same-phase finite difference; unavailable zero")
            write_json(output / "collection.json", dict(status="complete", world_size=world, indices=list(range(len(index))),
                                                        frame_ids=frame_ids, missing=0, duplicates=0))
            write_json(metrics_path, metrics)
    dist.barrier()
    return metrics


def history_response(name, model, infos, policy, rank, device, geometry=None):
    """Small real-input check: historical images must affect the fused BEV feature."""
    if name in PROFILES and len(policy.offsets_us) == 1:
        return dict(status="not_applicable", reason="Declared single-frame detector", offsets_us=[0])
    index = TemporalIndex(infos, "gt", "val", policy=policy)
    sample = next((index[i] for i in range(rank, len(index)) if all(index[i].valid_history)), None)
    if sample is None:
        raise ValueError("History response requires a complete real window")
    batch = to_device(adapter_for(name, policy, training=False, geometry=geometry).encode(sample), device)
    model.eval()

    def feature(images):
        if name in PROFILES:
            return model.history_feature(dict(batch, images=images))
        if name == "bevdepth":
            return model.backbone(images, batch["mats"])
        previous = None
        for i in range(images.shape[1] - 1):
            meta = [batch["img_metas"][0][i]]
            features = model.extract_feat(img=images[:, i], img_metas=meta)
            previous = model.pts_bbox_head(features, meta, previous, only_bev=True)
        return previous

    key = "images" if name == "bevdepth" or name in PROFILES else "img"
    with torch.no_grad():
        normal = feature(batch[key])
        changed = batch[key].clone()
        if name == "bevdepth":
            changed[:, 1:] = 0
        else:
            changed[:, :-1] = 0
        control = feature(changed)
        difference = (normal.float() - control.float()).abs().max()
    if not torch.isfinite(difference) or difference.item() <= 1e-7:
        raise ValueError("Historical images did not measurably change BEV features")
    return dict(status="complete", frame_id=sample.current.frame_id, max_abs_feature_delta=float(difference),
                timestamps_us=[f.timestamp_us for f in sample.frames], current_image_unchanged=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("infos", "output", "pretrained"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--model", choices=tuple(BUDGETS), required=True)
    parser.add_argument("--arm", choices=("gt_only", "gt_virtual"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--sampling-policy", choices=("balanced", "dataset_proportional"), default="balanced")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-steps", type=int, default=4)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--qualification", type=Path)
    parser.add_argument("--budget", type=int, choices=(50000, 100000, 200000))
    parser.add_argument("--image-input", choices=("scaled", "original"), default="scaled")
    parser.add_argument("--execution", choices=("legacy", "polarformer_grouped_v1"), default="legacy")
    parser.add_argument("--schedule-transition-step", type=int)
    parser.add_argument("--sampling-continuation", type=Path)
    continuation_flags = parser.add_mutually_exclusive_group()
    continuation_flags.add_argument("--continuation", type=Path)
    parser.add_argument("--sparsebev-repair", choices=("lr",))
    continuation_flags.add_argument("--sparsebev-continuation", type=Path)
    parser.add_argument("--bevdepth-decode-repair", action="store_true")
    parser.add_argument("--height-stage", choices=("depth", "fusion"), default="fusion")
    parser.add_argument("--height-parent", type=Path)
    parser.add_argument("--height-parent-selection", type=Path)
    parser.add_argument("--height-recipe", choices=("mixed100k_v1",))
    parser.add_argument("--height-efficiency", action="store_true")
    continuation_flags.add_argument("--height-continuation", type=Path)
    parser.add_argument("--height-prediction-repair", action="store_true")
    continuation_flags.add_argument("--height-prediction-continuation", type=Path)
    continuation_flags.add_argument("--bevdepth-decode-continuation", type=Path)
    args = parser.parse_args()
    if args.height_parent_selection and (args.model != "bevheight_plus" or args.height_stage != "fusion"
                                         or not args.height_parent or not args.height_recipe):
        raise ValueError("Selected depth parent requires an explicit BEVHeight++ fusion recipe")
    if args.height_efficiency and not args.height_recipe:
        raise ValueError("Height efficiency requires the explicit height-family recipe")
    if args.height_continuation and (not args.height_efficiency or not args.resume or args.smoke):
        raise ValueError("Height continuation requires a qualified full-state parent")
    if args.model in ("bevheight", "bevheight_plus") and not args.smoke and not args.height_recipe:
        raise ValueError("Formal height training requires an explicit qualified recipe")
    if args.height_recipe and (args.model not in ("bevheight", "bevheight_plus")
                              or args.image_input != "original" or args.sampling_policy != "balanced"
                              or args.seed != 0 or args.execution != "legacy" or args.schedule_transition_step is not None):
        raise ValueError("Height recipe requires seed0/original/balanced GT-only or Mixed")
    if args.model != "bevheight_plus" and (args.height_parent or args.height_stage != "fusion"):
        raise ValueError("Height stages belong only to BEVHeight++")
    if args.model == "bevheight_plus" and ((args.height_stage == "fusion") != (args.height_parent is not None)):
        raise ValueError("Fusion requires a depth-stage parent; depth stage must not load a parent")
    rank, world, local = (int(os.environ[k]) for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK"))
    if world != 8 and not (args.smoke and world == 1):
        raise ValueError("Formal training requires eight ranks; smoke permits one or eight")
    if args.workers < 0 or args.seed < 0 or not 2 <= args.smoke_steps <= 20:
        raise ValueError("Invalid workers, seed or bounded smoke length")
    policy = profile(args.model).policy() if args.model in PROFILES else HistoryPolicy()
    budget = args.budget or BUDGETS[args.model]
    height_config = None
    if args.height_recipe:
        from ..bevheight_plus.training import (
            HeightTraining,
            lr_factor,
            qualification_comparison,
            qualification_covers_arm,
            recipe,
            validate_parent,
        )

        height_config = recipe(args.model, args.height_stage, budget)
        if args.height_parent_selection:
            height_config["parent_weights"] = "best_validation_depth_ema"
    elif budget != BUDGETS[args.model] and budget != 100000:
        raise ValueError("Unsupported training budget for this model")
    if (args.execution != "legacy" or args.continuation
            or args.schedule_transition_step is not None) and args.model != "polarformer":
        raise ValueError("This continuation is scoped to PolarFormer")
    geometry = ImageGeometry(args.image_input)
    schedule = None
    if args.schedule_transition_step is not None:
        schedule = dict(kind="continuous_cosine", transition_step=args.schedule_transition_step, original_budget=200000)
        resumed_lr_scale(args.schedule_transition_step, budget, schedule)
    if args.continuation and (args.resume is None or schedule is None or args.smoke):
        raise ValueError("Formal continuation requires an explicit parent checkpoint and schedule")
    if args.sparsebev_repair:
        from ..sparsebev.repair import REPAIR, validate_execution

        validate_execution(args.model, budget, args.image_input,
                           profile("sparsebev").root() / "models/sparsebev_sampling.py")
        if args.execution != "legacy" or schedule or args.continuation:
            raise ValueError("SparseBEV repair cannot change execution or scheduler")
    if args.sparsebev_continuation and (not args.sparsebev_repair or not args.resume or args.smoke):
        raise ValueError("SparseBEV continuation requires an explicit qualified parent")
    if args.bevdepth_decode_repair and args.model != "bevdepth":
        raise ValueError("Dimension decode repair is scoped to BEVDepth")
    if args.bevdepth_decode_continuation and (not args.bevdepth_decode_repair or not args.resume or args.smoke):
        raise ValueError("BEVDepth continuation requires an explicit qualified parent")
    if args.height_prediction_repair and args.model != "bevheight_plus":
        raise ValueError("Height prediction repair is scoped to BEVHeight++")
    if args.height_prediction_continuation and (not args.height_prediction_repair or not args.resume or args.smoke):
        raise ValueError("Height prediction continuation requires a qualified full-state parent")
    migration_name, migration_path = next(((name, path) for name, path in (
        ("polarformer_budget_v1", args.continuation),
        ("sparsebev_lr_v1", args.sparsebev_continuation),
        ("bevdepth_decode_v1", args.bevdepth_decode_continuation),
        ("height_efficiency_v1", args.height_continuation),
        ("height_prediction_v1", args.height_prediction_continuation),
    ) if path is not None), (None, None))
    external_parent = migration_path is not None
    sampling_record = None
    if args.sampling_continuation:
        from .sampling_transition import contract

        if migration_path or args.smoke or not args.resume or args.sampling_policy != "balanced":
            raise ValueError("Sampling continuation requires an isolated qualified balanced resume")
        sampling_record = json.loads(args.sampling_continuation.read_text())
        external_parent = args.resume.resolve().parent != args.output.resolve()
    source_features = [name for name, enabled in (
        ("sparsebev_lr_v1", args.sparsebev_repair),
        ("bevdepth_decode_v1", args.bevdepth_decode_repair),
        ("polarformer_grouped_v1", args.execution == "polarformer_grouped_v1"),
        ("polarformer_budget_v1", args.continuation or schedule),
    ) if enabled]
    manifest = validate_infos(args.infos) if rank == 0 else json.loads((args.infos / "manifest.json").read_text())
    protocol = dict(version="temporal-detection-run-v1", model=args.model, mixed=args.arm == "gt_virtual",
                    arm=args.arm, budget=budget, seed=args.seed, world_size=world,
                    global_batch=world, per_rank_batch=1, precision="fp32", workers=args.workers,
                    offsets_us=list(policy.offsets_us), missing_history=policy.missing, missing_velocity="zero",
                    sampling="domain-wise permutation cycle", augmentation_rng="seed/rank/update isolated",
                    evaluation="fixed_window", validation_steps=candidate_steps(budget),
                    test_used_for_selection=False, infos_sha256=digest(args.infos / "manifest.json"),
                    pretrained_sha256=digest(args.pretrained), qualification=args.smoke,
                    source_identity_schema=SOURCE_SCHEMA, source_features=source_features,
                    code_sha256=code_hashes(args.model, features=source_features))
    if args.sampling_policy != "balanced":
        protocol["sampling_policy"] = args.sampling_policy
        protocol["sampling"] = "merged dataset permutation cycle; no fixed per-batch domain quota"
        protocol["sampling_domain_sizes"] = {
            d: manifest["domains"][d]["counts"]["train"] for d in ("gt", "virtual")}
    if sampling_record is not None:
        protocol["sampling_transition"] = contract(sampling_record)
    if geometry.name != "scaled":
        protocol["image_geometry"] = geometry.contract()
    if args.execution != "legacy":
        protocol["execution"] = args.execution
    if args.height_efficiency:
        protocol["height_execution"] = dict(version="height_efficiency_v1", compact_current_until=10000,
                                            grouped_loss_logging=True, pin_memory=True, prefetch_factor=2)
        if args.model == "bevheight":
            protocol["height_execution"].update(grouped_loss_normalization=True,
                                                prediction_dimensions="zero_only_fp32_tiny")
    if schedule is not None:
        protocol["schedule"] = schedule
    if args.sparsebev_repair:
        protocol["sparsebev_repair"] = dict(REPAIR)
    if args.bevdepth_decode_repair:
        from ..bevdepth.decode_repair import REPAIR as DECODE_REPAIR

        protocol["bevdepth_decode_repair"] = dict(DECODE_REPAIR)
    if args.height_prediction_repair:
        from ..bevheight_plus.training import PREDICTION_REPAIR

        protocol["height_prediction_repair"] = dict(PREDICTION_REPAIR)
    if args.model in PROFILES:
        from .models import verify_source
        from .upstream_runtime import configuration

        verify_source(args.model)
        protocol["native_recipe"] = configuration(args.model, geometry)
        protocol["native_recipe"]["profile"]["training_budget"] = budget
    if args.model == "bevheight_plus":
        from ..bevheight_plus.runtime import configuration as height_configuration

        protocol["height_stage"] = args.height_stage
        protocol["native_recipe"] = height_configuration(geometry, args.height_stage)
        protocol["height_parent_sha256"] = digest(args.height_parent) if args.height_parent else None
        if args.height_parent_selection:
            protocol["height_parent_selection"] = json.loads(args.height_parent_selection.read_text())
        if args.height_parent:
            parent_manifest = json.loads((args.height_parent.parent / "manifest.json").read_text())
            if (parent_manifest["status"] != "complete" or parent_manifest["world_size"] != world
                    or parent_manifest["full_state_sha256"] != protocol["height_parent_sha256"]):
                raise ValueError("Incomplete or changed depth-stage parent")
            parent_protocol = torch.load(args.height_parent, map_location="cpu", weights_only=False)["protocol"]
            for key in ("model", "mixed", "seed", "world_size", "infos_sha256", "pretrained_sha256", "image_geometry"):
                if parent_protocol.get(key) != protocol.get(key):
                    raise ValueError(f"Depth/fusion protocol mismatch: {key}")
    if height_config:
        protocol["height_training"] = height_config
        native = protocol["native_recipe"]
        native["optimizer"].update(lr=height_config["base_lr"], weight_decay=height_config["weight_decay"])
        native["ema"] = height_config["ema"]
        native["profile"].update(training_budget=budget, formal_ready=True,
                                  temporal_activation="after 10000 stage-local updates" if height_config["ema"] else "single frame")
        if args.height_parent:
            parent_state = torch.load(args.height_parent, map_location="cpu", weights_only=False)
            validate_parent(parent_state, protocol, smoke=args.smoke)
            del parent_state
    if not args.smoke:
        if not args.qualification:
            raise ValueError("A completed resumed eight-rank qualification is required")
        qualified = json.loads((args.qualification / "qualification.json").read_text())
        comparison = (qualification_comparison(protocol) if height_config else
                      {k: v for k, v in protocol.items() if k not in ("qualification", "arm", "mixed", "sampling_transition")})
        arm_qualified = (qualification_covers_arm(qualified, args.arm) if height_config
                         else qualified["mixed_validation"])
        if (qualified["status"] != "complete" or not qualified["restored_step"] or not arm_qualified
                or qualified["comparison"] != comparison):
            raise ValueError("Qualification does not match this model/data/protocol")
        if height_config and not qualified.get("height_recipe_verified"):
            raise ValueError("Missing EMA/temporal/restore recipe verification")
    run = args.output.resolve()
    for source in (args.infos.resolve(), args.pretrained.resolve().parent):
        if run == source or source in run.parents or run in source.parents:
            raise ValueError("Run output must be separate from inputs")
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=30))
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    if rank == 0:
        if args.resume and not external_parent and args.resume.resolve().parent != run:
            raise ValueError("Resume must use the same run directory")
        run.mkdir(parents=True, exist_ok=bool(args.resume) and not external_parent)
    dist.barrier()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    model, optimizer = build(args.model, args.pretrained, len(policy.offsets_us), device, geometry,
                             height_stage=args.height_stage, height_parent=args.height_parent, height_recipe=args.height_recipe)
    if args.height_efficiency and args.model == "bevheight":
        model.positive_dimensions = True
        model.grouped_loss_normalization = True
    height_training = HeightTraining(model, optimizer, height_config) if height_config else None
    runtime_sources = verify_runtime_sources(args.model, sys.modules)
    if rank == 0:
        write_json(run / "runtime_sources.json", dict(schema=SOURCE_SCHEMA, modules=runtime_sources))
    if args.bevdepth_decode_repair:
        from ..bevdepth.decode_repair import apply_repair as apply_decode_repair

        apply_decode_repair(model)
    if args.height_prediction_repair:
        model.repair_zero_dimensions = True
    if args.sparsebev_repair:
        from ..sparsebev.repair import apply_repair

        apply_repair(model, optimizer)
    efficient = args.execution == "polarformer_grouped_v1" or args.height_efficiency
    if efficient:
        from .efficiency import coalesce_adamw_groups, local_loss

        base_lrs = {id(p): group["lr"] for group in optimizer.param_groups for p in group["params"]}
        if not args.continuation and not args.height_efficiency:
            coalesce_adamw_groups(optimizer)
    initial_lrs = [g["lr"] for g in optimizer.param_groups]
    wrapped = DistributedDataParallel(model, device_ids=[local], find_unused_parameters=args.model != "bevdepth")
    coverage = {d: np.zeros(manifest["domains"][d]["counts"]["train"], dtype=np.int64)
                for d in (("gt", "virtual") if protocol["mixed"] else ("gt",))}
    start = 0
    random.seed(args.seed + rank + 100)
    np.random.seed(args.seed + rank + 100)
    torch.manual_seed(args.seed + rank + 100)
    torch.cuda.manual_seed_all(args.seed + rank + 100)
    if args.resume:
        receipt = json.loads((args.resume / "manifest.json").read_text())
        if receipt["status"] != "complete" or receipt["world_size"] != world:
            raise ValueError("Incomplete checkpoint")
        # Only this runner's locally created, explicitly selected full state is deserialized.
        state = torch.load(args.resume / "full_state.pth", map_location="cpu", weights_only=False)
        if sampling_record is not None and external_parent:
            from .sampling_transition import validate_parent

            validate_parent(state, args.resume, run, protocol, sampling_record)
            if rank == 0:
                write_json(run / "continuation.json", sampling_record)
        elif external_parent:
            transition = json.loads(migration_path.read_text())
            if args.height_prediction_continuation:
                from ..bevheight_plus.training import validate_prediction_continuation

                validate_prediction_continuation(state, args.resume, run, protocol, transition)
            elif args.height_continuation:
                from ..bevheight_plus.efficiency import validate_continuation

                validate_continuation(state, args.resume, run, protocol, transition)
            else:
                from ..migrations import validate_migration

                validate_migration(migration_name, state, args.resume, run, protocol, transition)
            if rank == 0:
                write_json(run / "continuation.json", transition)
        elif state["protocol"] != protocol:
            raise ValueError("Resume changed the frozen protocol")
        start = state["step"]
        if not external_parent and start != max(int(p.name.split("_")[-1]) for p in run.glob("checkpoint_[0-9]*") if not p.name.endswith(".incomplete")):
            raise ValueError("Resume would rewind an existing run")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        if efficient and args.continuation:
            coalesce_adamw_groups(optimizer)
            initial_lrs = []
            for group in optimizer.param_groups:
                rates = {base_lrs[id(p)] for p in group["params"]}
                if len(rates) != 1:
                    raise ValueError("Optimizer grouping merged different base learning rates")
                initial_lrs.append(rates.pop())
        saved = torch.load(args.resume / f"rank_{rank}.pth", map_location="cpu", weights_only=False)
        if height_training:
            height_training.load_state_dict(state["height_training"], saved["height_ema_buffers"], start)
            write_json(run / f"height_restore_rank_{rank}.json", dict(status="complete", step=start,
                       ema_updates=height_training.updates, ema_enabled=height_config["ema"],
                       rank_buffers_verified=True, temporal_enabled=getattr(model.detector, "with_prev", None)))
        if set(saved["coverage"]) != set(coverage):
            raise ValueError("Missing consumed-anchor state")
        for domain in coverage:
            if saved["coverage"][domain].shape != coverage[domain].shape:
                raise ValueError("Changed anchor count")
        coverage = saved["coverage"]
        restore_rng(saved)
        if (not torch.equal(torch.get_rng_state(), saved["torch"])
                or not torch.equal(torch.cuda.get_rng_state(), saved["cuda"])
                or random.getstate() != saved["python"]
                or not np.array_equal(np.random.get_state()[1], saved["numpy"][1])):
            raise ValueError("RNG state restoration failed")
        steps = [int(v["step"]) for v in optimizer.state.values() if "step" in v]
        if not steps or max(steps) != start or min(steps) < 1 or (args.model not in PROFILES and min(steps) != start):
            raise ValueError("Optimizer update count mismatch")
        write_json(run / f"restore_rank_{rank}.json", dict(status="complete", step=start, optimizer_step=min(steps),
                   strict_model=True, rng_restored=True, optimizer_groups=len(optimizer.param_groups),
                   optimizer_states=len(optimizer.state)))
        del state, saved
    if rank == 0 and (not args.resume or external_parent):
        versions = {}
        for name in ("torch", "numpy", "mmcv-full", "mmdet", "nuscenes-devkit"):
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                versions[name] = "distribution metadata unavailable"
        write_json(run / "manifest.json", dict(protocol=protocol, versions=versions, device=torch.cuda.get_device_name(local)))
    if rank == 0:
        write_json(run / "validation_schedule.json", dict(mode="during_training", interval=SAVE_INTERVAL,
                   split="val", world_size=world, supplemental_before=12000,
                   formal_candidates=protocol["validation_steps"], test_during_training=False,
                   preserve_training_rng=True, preserve_rank_local_buffers=True))
    end = args.smoke_steps if args.smoke else protocol["budget"]
    stop = args.stop_after if args.stop_after is not None else end
    if not start <= stop <= end:
        raise ValueError("Invalid bounded stop/resume interval")
    plan = TemporalUpdates(args.infos, args.model, protocol["mixed"], args.seed, rank, world, start, stop,
                           policy, geometry, sampling_policy=args.sampling_policy,
                           current_only_until=10000 if args.height_efficiency and args.model == "bevheight_plus" else None)
    options = dict(batch_size=None, num_workers=args.workers, pin_memory=args.model == "bevdepth" or args.height_efficiency,
                   collate_fn=identity, worker_init_fn=worker_init,
                   generator=torch.Generator().manual_seed(args.seed + rank + 991))
    if args.workers:
        options.update(multiprocessing_context="spawn", persistent_workers=True, prefetch_factor=2)
    loader = DataLoader(plan, **options)
    iterator = iter(loader)
    times, waits = [], []
    model.train()
    torch.cuda.reset_peak_memory_stats()
    block_begun, block_wait, block_updates = time.monotonic(), 0., 0
    loss_keys = None
    for update in range(start, stop):
        begun = time.monotonic()
        item = next(iterator)
        wait = time.monotonic() - begun
        if item["step"] != update + 1:
            raise ValueError("Loader update order changed")
        image_tensor = item["batch"].get("images", item["batch"].get("img"))
        if geometry.name == "original" and tuple(image_tensor.shape[-2:]) != (704, 1280):
            raise ValueError("Original-resolution input was resized or cropped")
        batch = to_device(item["batch"], device)
        if height_training:
            height_training.before_update(update)
        for group, lr in zip(optimizer.param_groups, initial_lrs):
            group["lr"] = lr * (lr_factor(update, height_config) if height_training else
                                resumed_lr_scale(update, protocol["budget"], schedule))
        optimizer.zero_grad(set_to_none=True)
        if args.model == "bevdepth":
            from tasks.detection_3d.bevdepth.model import depth_loss

            prediction, depths = wrapped(batch["images"], batch["mats"])
            detection = model.loss(batch["targets"], prediction)
            depth, cells = depth_loss(batch["depth"], depths)
            if cells == 0:
                raise ValueError("Empty current-frame depth supervision")
            loss = detection + depth
        else:
            raw_losses = wrapped(return_loss=True, **batch)
            if efficient:
                current_keys = tuple(raw_losses)
                if loss_keys is None:
                    all_keys = [None] * world
                    dist.all_gather_object(all_keys, current_keys)
                    if any(keys != current_keys for keys in all_keys):
                        raise ValueError("Ranks produced different loss schemas")
                    loss_keys = current_keys
                elif current_keys != loss_keys:
                    raise ValueError("Loss schema changed during optimized training")
                loss = local_loss(raw_losses)
                if height_training:
                    term_values = torch.stack([v.detach().mean() for v in raw_losses.values()])
            else:
                loss, loss_terms = model._parse_losses(raw_losses)
            del raw_losses
        if not torch.isfinite(loss):
            raise ValueError("Non-finite training loss")
        loss.backward()
        if args.smoke and args.model in ("bevheight", "bevheight_plus") and update == start:
            write_json(run / f"branch_gradients_rank{rank}_step{update + 1}.json", model.qualification_gradients())
        clip = height_config["gradient_clip"] if height_config else profile(args.model).gradient_clip if args.model in PROFILES else 35.
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
        optimizer.step()
        if height_training:
            height_training.after_update(update + 1)
        coverage[item["domain"]][item["index"]] += 1
        step = update + 1
        report_step = args.smoke or step <= start + 2 or step % 10 == 0 or step == stop
        block_wait += wait
        block_updates += 1
        if not efficient or report_step:
            loss_value = loss.detach().clone()
            dist.all_reduce(loss_value)
            if args.height_efficiency:
                dist.all_reduce(term_values)
                term_values /= world
            torch.cuda.synchronize()
            measurements = torch.tensor(
                [(time.monotonic() - block_begun) / block_updates, block_wait / block_updates]
                if efficient else [time.monotonic() - begun, wait], device=device)
            dist.all_reduce(measurements, op=dist.ReduceOp.MAX)
            seconds, data_wait = measurements.tolist()
            times.extend([seconds] * (block_updates if efficient else 1))
            waits.extend([data_wait] * (block_updates if efficient else 1))
        if step <= start + 2:
            record = {k: v for k, v in item.items() if k != "batch"}
            record["image_tensor_shape"] = list(image_tensor.shape)
            write_json(run / f"input_rank{rank}_step{step}.json", record)
        if rank == 0 and report_step:
            row = dict(stage="training", step=step, total=end, loss=float(loss_value) / world,
                       grad_norm_rank0=float(grad), lr=optimizer.param_groups[0]["lr"],
                       slowest_rank_seconds=seconds, data_wait_seconds=data_wait)
            if height_training:
                if args.height_efficiency:
                    loss_terms = dict(zip(loss_keys, term_values.cpu().tolist()))
                    loss_terms["loss"] = float(loss_value) / world
                row.update(height_stage=height_config["stage"], ema_updates=height_training.updates,
                           temporal_enabled=getattr(model.detector, "with_prev", None), loss_terms=loss_terms)
            write_json(run / "status.json", row)
            print(json.dumps(row), flush=True)
        if step == stop or step % SAVE_INTERVAL == 0:
            snapshot(run, model, optimizer, step, rank, world, protocol, coverage, device, height_training)
        del batch, item, loss
        if validation_due(step, SAVE_INTERVAL, smoke=args.smoke):
            checkpoint = run / f"checkpoint_{step:06d}"
            checkpoint_hash = json.loads((checkpoint / "manifest.json").read_text())["full_state_sha256"]
            if rank == 0:
                write_json(run / "status.json", dict(stage="periodic_validation", step=step, total=end))
                print(json.dumps(dict(stage="periodic_validation", step=step, split="val")), flush=True)
            with (height_training.evaluation() if height_training else nullcontext()), \
                    preserve_training_state(model, device, lambda buffer: dist.broadcast(buffer, src=0)):
                metrics = run_evaluation(args.model, model, args.infos, policy, "val", run / f"val_{step:06d}",
                                         rank, world, device, checkpoint_hash, geometry=geometry)
            dist.barrier()
            if rank == 0:
                curve_path = run / "validation_curve.json"
                curve = json.loads(curve_path.read_text()) if curve_path.exists() else []
                point = dict(step=step, mAP_10class=metrics["mAP_10class"],
                             selection_eligible=step in protocol["validation_steps"],
                             checkpoint_sha256=checkpoint_hash, samples=metrics["samples"],
                             world_size=world, finished_unix=time.time())
                curve = sorted([p for p in curve if p["step"] != step] + [point], key=lambda p: p["step"])
                write_json(curve_path, curve)
                write_json(run / f"val_{step:06d}" / "training_validation.json", point)
                write_json(run / "status.json", dict(stage="training", step=step, total=end,
                           latest_validation=point))
                print(json.dumps(dict(stage="periodic_validation_complete", **point)), flush=True)
        if not efficient or report_step:
            block_begun, block_wait, block_updates = time.monotonic(), 0., 0
    if args.smoke and height_training and stop == end:
        from ..bevheight_plus.qualification import probe_recipe

        probe = probe_recipe(height_training, wrapped, optimizer, args.infos, policy, rank, device, geometry)
        write_json(run / f"height_probe_rank_{rank}.json", probe)
    del iterator, loader, plan, wrapped, optimizer
    torch.cuda.empty_cache()
    if rank == 0 and times:
        warmup = min(5, len(times) - 1)
        write_json(run / f"performance_{start}_{stop}.json", dict(warmup_excluded=warmup, updates=len(times) - warmup,
                   median_slowest_rank_seconds=float(np.median(times[warmup:])),
                   mean_data_wait_seconds=float(np.mean(waits[warmup:])),
                   peak_allocated_gib_rank0=torch.cuda.max_memory_allocated() / 2**30))
    if stop < end:
        if rank == 0:
            write_json(run / "status.json", dict(stage="bounded_stop", step=stop, total=end))
        dist.destroy_process_group()
        return
    if args.smoke:
        if height_training and height_config["ema"]:
            height_training.before_update(height_config["temporal_start_update"])
        response = history_response(args.model, model, args.infos, policy, rank, device, geometry)
        write_json(run / f"history_response_rank{rank}.json", response)
        checkpoint = run / f"checkpoint_{stop:06d}"
        with (height_training.evaluation() if height_training else nullcontext()), \
                preserve_training_state(model, device, lambda buffer: dist.broadcast(buffer, src=0)):
            metrics = run_evaluation(args.model, model, args.infos, policy, "val", run / "val_smoke", rank, world,
                                     device, json.loads((checkpoint / "manifest.json").read_text())["full_state_sha256"], limit=16, geometry=geometry)
        if rank == 0:
            write_json(run / "qualification.json", dict(status="complete", restored_step=start, world_size=world,
                       evaluation_samples=metrics["samples"], formal_result=False, mixed_validation=protocol["mixed"],
                       height_recipe_verified=bool(height_training),
                       **({"arm": args.arm} if height_config else {}),
                       comparison=qualification_comparison(protocol) if height_config else
                       {k: v for k, v in protocol.items() if k not in ("qualification", "arm", "mixed")}))
            write_json(run / "status.json", dict(stage="smoke_complete", step=stop, restored_step=start, formal_result=False))
        dist.destroy_process_group()
        return
    if height_training and height_config["stage"] == "depth":
        if rank == 0:
            write_json(run / "status.json", dict(stage="depth_complete", step=stop, total=end,
                       parent_weights="final_depth_ema", test_evaluated=False))
        dist.destroy_process_group()
        return
    parent_run = None
    lineage_path = run / "continuation.json"
    if lineage_path.exists():
        parent_run = Path(json.loads(lineage_path.read_text())["parent_checkpoint"]).parent

    def checkpoint_at(step):
        path = run / f"checkpoint_{step:06d}"
        parent_step = protocol.get("sampling_transition", {}).get(
            "step", protocol.get("schedule", {}).get("transition_step", -1))
        if not path.exists() and parent_run is not None and step <= parent_step:
            path = parent_run / path.name
        return path

    candidates = []
    for step in candidate_steps(protocol["budget"]):
        folder = checkpoint_at(step)
        require_candidate(step, json.loads((folder / "manifest.json").read_text())["coverage"], protocol["budget"])
        if not (run / f"val_{step:06d}" / "detection_metrics.json").exists():
            state = torch.load(folder / "full_state.pth", map_location="cpu", weights_only=False)
            if height_training:
                from ..bevheight_plus.training import checkpoint_weights

                model.load_state_dict(checkpoint_weights(state), strict=True)
                height_training.before_update(step - 1)
            else:
                model.load_state_dict(state["model"], strict=True)
            del state
        if rank == 0:
            write_json(run / "status.json", dict(stage="validation", step=step, completed_candidates=len(candidates)))
        metrics = run_evaluation(args.model, model, args.infos, policy, "val", run / f"val_{step:06d}", rank, world,
                                 device, json.loads((folder / "manifest.json").read_text())["full_state_sha256"], geometry=geometry)
        if rank == 0:
            candidates.append(dict(step=step, mAP_10class=metrics["mAP_10class"]))
    selected = [min(candidates, key=lambda c: (-c["mAP_10class"], c["step"])) if rank == 0 else None]
    dist.broadcast_object_list(selected, src=0)
    if rank == 0:
        write_json(run / "selection.json", dict(selected=selected[0], candidates=candidates, test_used_for_selection=False))
    checkpoint = checkpoint_at(selected[0]['step']) / "full_state.pth"
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if height_training:
        from ..bevheight_plus.training import checkpoint_weights

        model.load_state_dict(checkpoint_weights(state), strict=True)
        height_training.before_update(selected[0]["step"] - 1)
    else:
        model.load_state_dict(state["model"], strict=True)
    del state
    metrics = run_evaluation(args.model, model, args.infos, policy, "test", run / "test", rank, world, device,
                             json.loads((checkpoint.parent / "manifest.json").read_text())["full_state_sha256"], geometry=geometry)
    if rank == 0:
        write_json(run / "status.json", dict(stage="complete", selected=selected[0], test_samples=metrics["samples"], mAP=metrics["mAP_10class"]))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
