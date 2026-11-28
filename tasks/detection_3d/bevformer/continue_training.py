"""Fork a completed Mixed checkpoint; preserve the original benchmark verbatim."""

import argparse
import datetime
import hashlib
import json
import os
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.distributed as dist
from benchmark import run_eval, write_json
from bootstrap import model_config, register
from continuation_data import PlannedBatches, make_loader, sample_plan, to_device
from continuation_protocol import lr_ratio, select_candidate
from data import FrozenFourCameraData, digest
from torch.nn.parallel import DistributedDataParallel


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state())


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state(state["cuda"])


def save_checkpoint(run, model, optimizer, step, candidates, stale, anchor, protocol, rank):
    folder = run / f"checkpoint_{step:06d}"
    temporary = folder.with_suffix(".incomplete")
    if rank == 0:
        temporary.mkdir(exist_ok=False)
    dist.barrier()
    torch.save(rng_state(), temporary / f"rank_{rank}_rng.pth")
    if rank == 0:
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                        step=step, candidates=candidates, stale=stale, anchor=anchor,
                        protocol=protocol), temporary / "full_state.pth")
    dist.barrier()
    if rank == 0:
        write_json(temporary / "manifest.json", dict(status="complete", step=step,
                   world_size=8, full_state=True, schedule="continuation_cosine"))
        temporary.rename(folder)
    dist.barrier()
    return folder


def evaluate_preserving_rng(model, val, folder, rank, device):
    saved = rng_state()
    torch.manual_seed(rank)
    metrics = run_eval(model, val, folder, rank, 8, device)
    restore_rng(saved)
    model.train()
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--infos", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("profile", "train"), default="train")
    parser.add_argument("--workers", type=int, choices=(0, 1, 2), default=2)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--interval", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.steps < 1 or args.interval < 1 or args.patience < 1 or not 0 < args.lr <= 2e-4:
        raise ValueError("Invalid continuation parameters")
    rank, world, local = (int(os.environ[k]) for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK"))
    if world != 8:
        raise ValueError("Continuation requires eight ranks, batch eight, 4 GT + 4 Virtual")
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=30))
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    register()
    from mmcv.runner import build_optimizer
    from mmdet3d.models import build_model

    original = json.loads((args.source_run / "manifest.json").read_text())
    selection = json.loads((args.source_run / "selection.json").read_text())
    source_step = selection["selected_step"]
    expected = select_candidate(selection["candidates"])["step"]
    if (source_step != expected or selection["test_used_for_selection"]
            or selection["evaluation_world_size"] != 8 or original["arm"] != "gt_virtual_40k"
            or original["seed"] != 0 or original["global_batch"] != 8):
        raise ValueError("Source selection/protocol mismatch")
    source = args.source_run / f"checkpoint_{source_step:06d}"
    receipt = json.loads((source / "manifest.json").read_text())
    if receipt != dict(status="complete", step=source_step, world_size=8, full_state=True):
        raise ValueError("Incomplete source checkpoint")
    for filename in ["full_state.pth", *[f"rank_{r}_rng.pth" for r in range(8)]]:
        if (source / filename).stat().st_size == 0:
            raise ValueError(f"Empty source state: {filename}")
    hashes = {name: digest(args.infos / name) for name in
              ("gt_train.pkl", "virtual_train.pkl", "gt_val.pkl", "gt_test.pkl", "split_contract.json")}
    if hashes["split_contract.json"] != original["split_contract_sha256"]:
        raise ValueError("Frozen split changed")
    for domain in ("gt", "virtual"):
        if hashes[f"{domain}_train.pkl"] != original["data"][domain]["sha256"]:
            raise ValueError("Frozen training infos changed")
    protocol = dict(source=str(source), source_sha256=digest(source / "full_state.pth"),
                    source_step=source_step, additional_steps=args.steps, interval=args.interval,
                    patience=args.patience, min_improvement=.0001, learning_rate=args.lr,
                    lr_schedule="new cosine to 0.01 of base; old optimizer moments retained",
                    seed=0, global_batch=8, gt_per_update=4, virtual_per_update=4,
                    world_size=8, precision="float32", data_sha256=hashes,
                    augmentations="step-addressed CPU RNG, independent of model RNG",
                    selection="maximum GT val mAP_10class including original checkpoint; ties earliest",
                    test_used_for_selection=False, original_40k_benchmark=False)
    run = args.output
    if rank == 0:
        run.mkdir(parents=True, exist_ok=bool(args.resume))
        if args.resume:
            existing = json.loads((run / "manifest.json").read_text())
            if existing["protocol"] != protocol:
                raise ValueError("Resume manifest differs")
        else:
            write_json(run / "manifest.json", dict(protocol=protocol, workers=args.workers,
                       torch=torch.__version__, device=torch.cuda.get_device_name(local),
                       code_sha256={p.name: digest(p) for p in Path(__file__).parent.glob("*.py")}))
    dist.barrier()
    cfg = model_config()
    model = build_model(cfg.model)
    model.init_weights()
    state = torch.load((args.resume or source) / "full_state.pth", map_location="cpu", weights_only=False)
    if not args.resume and (state["step"] != source_step or state["arm"] != original["arm"]
                            or state["seed"] != 0 or state["budget"] != 40000):
        raise ValueError("Source state differs from source manifest")
    model.load_state_dict(state["model"], strict=True)
    model.to(device)
    optimizer = build_optimizer(model, dict(type="AdamW", lr=args.lr, weight_decay=.01,
        paramwise_cfg=dict(custom_keys={"img_backbone": dict(lr_mult=.1)})))
    base_lrs = [g["lr"] for g in optimizer.param_groups]
    optimizer.load_state_dict(state["optimizer"])
    start = state["step"] if args.resume else 0
    if start >= args.steps:
        raise ValueError("No remaining training steps; do not repeat evaluation automatically")
    if args.resume and state["protocol"] != protocol:
        raise ValueError("Checkpoint continuation protocol differs")
    candidates = state.get("candidates", []) if args.resume else []
    stale = state.get("stale", 0) if args.resume else 0
    anchor = state.get("anchor", None) if args.resume else None
    del state
    wrapped = DistributedDataParallel(model, device_ids=[local], find_unused_parameters=True)
    source_rng = torch.load(source / f"rank_{rank}_rng.pth", map_location="cpu", weights_only=False)
    lengths = {d: original["data"][d]["samples"] for d in ("gt", "virtual")}
    plan = sample_plan(source_rng["sampler"], lengths, rank, source_step, args.steps, 0)
    restored = torch.load((args.resume or source) / f"rank_{rank}_rng.pth",
                          map_location="cpu", weights_only=False)
    restore_rng(restored)
    val = FrozenFourCameraData(args.infos / "gt_val.pkl", cfg, training=False)
    if len(val.infos) != 340:
        raise ValueError("Expected all 340 validation anchors")
    if args.mode == "train" and not args.resume:
        metrics = evaluate_preserving_rng(model, val, run / "val_000000", rank, device)
        if rank == 0:
            anchor = metrics["mAP_10class"]
            candidates = [dict(step=0, mAP_10class=anchor, checkpoint=str(source))]
    dataset = PlannedBatches(args.infos, cfg, plan, start, fingerprint_steps=8)
    loader = make_loader(dataset, args.workers)
    iterator = iter(loader)
    model.train()
    fingerprints, timings, losses = [], [], []
    stopped_early = False
    for step in range(start, args.steps):
        begun = time.monotonic()
        item = next(iterator)
        if item["step"] != step + 1:
            raise RuntimeError("Prefetch cursor mismatch")
        batch = to_device(item["batch"], device)
        input_seconds = time.monotonic() - begun
        for group, base in zip(optimizer.param_groups, base_lrs):
            group["lr"] = base * lr_ratio(step, args.steps)
        optimizer.zero_grad(set_to_none=True)
        loss, values = model._parse_losses(wrapped(return_loss=True, **batch))
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at {step + 1}")
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 35., error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()
        seconds = time.monotonic() - begun
        timings.append(seconds)
        losses.append(values["loss"])
        if item["fingerprint"]:
            fingerprints.append(item["fingerprint"])
        if rank == 0 and (step == start or (step + 1) % 10 == 0):
            row = dict(stage="training", step=step + 1, total=args.steps,
                       source_step=source_step, loss=values, grad_norm=float(grad),
                       lr=optimizer.param_groups[0]["lr"], seconds=seconds,
                       input_seconds=input_seconds, workers=args.workers, updated_unix=time.time())
            print(json.dumps(row), flush=True)
            write_json(run / "status.json", row)
        del item, batch, loss
        if args.mode == "train" and ((step + 1) % args.interval == 0 or step + 1 == args.steps):
            if rank == 0:
                write_json(run / "status.json", dict(stage="validation", step=step + 1,
                                                    updated_unix=time.time()))
            metrics = evaluate_preserving_rng(model, val, run / f"val_{step + 1:06d}", rank, device)
            if rank == 0:
                score = metrics["mAP_10class"]
                candidates.append(dict(step=step + 1, mAP_10class=score,
                    checkpoint=str(run / f"checkpoint_{step + 1:06d}")))
                if score > anchor + .0001:
                    anchor, stale = score, 0
                else:
                    stale += 1
                write_json(run / "validation_progress.json", dict(candidates=candidates, stale=stale,
                           best=select_candidate(candidates), test_used_for_selection=False))
            decision = [dict(candidates=candidates, stale=stale, anchor=anchor) if rank == 0 else None]
            dist.broadcast_object_list(decision, src=0)
            candidates, stale, anchor = (decision[0][k] for k in ("candidates", "stale", "anchor"))
            save_checkpoint(run, model, optimizer, step + 1, candidates, stale, anchor, protocol, rank)
            if stale >= args.patience:
                stopped_early = True
                break
    if args.mode == "profile":
        record = dict(rank=rank, seconds=timings, losses=losses, fingerprints=fingerprints,
                      plan_sha256=hashlib.sha256(json.dumps(plan).encode()).hexdigest())
        write_json(run / f"rank_{rank}.json", record)
        dist.barrier()
        if rank == 0:
            records = [json.loads((run / f"rank_{r}.json").read_text()) for r in range(world)]
            burn = min(10, args.steps // 2)
            elapsed = [max(r["seconds"][i] for r in records) for i in range(burn, args.steps)]
            write_json(run / "profile.json", dict(status="complete", world_size=world,
                workers=args.workers, steps=args.steps, finite=True,
                source_sha256=protocol["source_sha256"],
                seconds_per_step=sum(elapsed) / len(elapsed), burn_in_steps=burn,
                sampling_signature=[r["plan_sha256"] for r in records],
                input_fingerprints=[r["fingerprints"] for r in records]))
    else:
        best = select_candidate(candidates)
        if rank == 0:
            write_json(run / "selection.json", dict(selected=best, candidates=candidates,
                       test_used_for_selection=False, evaluation_world_size=8,
                       trained_steps=step + 1, stopped_early=stopped_early))
        del iterator, loader, dataset, wrapped, optimizer, val
        torch.cuda.empty_cache()
        state = torch.load(Path(best["checkpoint"]) / "full_state.pth",
                           map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"], strict=True)
        del state
        test = FrozenFourCameraData(args.infos / "gt_test.pkl", cfg, training=False)
        if len(test.infos) != 578:
            raise ValueError("Expected all 578 test anchors")
        torch.manual_seed(rank)
        if rank == 0:
            write_json(run / "status.json", dict(stage="test", selected=best, updated_unix=time.time()))
        metrics = run_eval(model, test, run / "test", rank, world, device)
        if rank == 0:
            write_json(run / "status.json", dict(stage="complete", selected=best,
                trained_steps=step + 1, stopped_early=stopped_early, test_samples=len(test.infos),
                mAP=metrics["mAP_10class"], updated_unix=time.time()))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
