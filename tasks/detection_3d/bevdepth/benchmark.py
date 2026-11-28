"""Matched step-budget BEVDepth training, validation-only selection and GT test."""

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
from dataset import FourCameraData, PlannedBatches, to_device, worker_init
from model import build_model, depth_loss
from schedule import ARMS, budget_for_arm, learning_rate_scale, validate_extension
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def evaluate_model(model, dataset, output, rank, world, device):
    from evaluation import evaluate

    if rank == 0:
        output.mkdir(exist_ok=False)
    dist.barrier()
    model.eval()
    predictions = {}
    indices = list(range(rank, len(dataset.infos), world))
    with torch.no_grad():
        for i in indices:
            batch = to_device(dataset.frame(i, False), device)
            result = model(batch["images"], batch["mats"])
            boxes, scores, labels = model.get_bboxes(result, [{}])[0]
            predictions[batch["token"]] = dict(
                boxes=boxes.cpu().tolist(), scores=scores.cpu().tolist(), labels=labels.cpu().tolist()
            )
    write_json(
        output / f"rank_{rank}.json",
        dict(status="complete", indices=indices, predictions=predictions, world_size=world),
    )
    dist.barrier()
    metrics = None
    if rank == 0:
        merged, collected = {}, []
        for r in range(world):
            record = json.loads((output / f"rank_{r}.json").read_text())
            if set(merged) & set(record["predictions"]):
                raise RuntimeError("Duplicated evaluation tokens")
            merged.update(record["predictions"])
            collected += record["indices"]
        if sorted(collected) != list(range(len(dataset.infos))):
            raise RuntimeError("Incomplete evaluation indices")
        metrics = evaluate(dataset.infos, merged)
        metrics.update(evaluation_world_size=world, temporal_sharding="single-frame independent anchors")
        write_json(output / "detection_metrics.json", metrics)
        write_json(
            output / "collection.json",
            dict(status="complete", world_size=world, samples=len(merged), missing=0, duplicates=0),
        )
    dist.barrier()
    return metrics


def rng_state(coverage=None):
    state = dict(torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(), python=random.getstate())
    if coverage is not None:
        state["anchor_coverage"] = {d: torch.from_numpy(v.copy()) for d, v in coverage.items()}
    return state


def save_checkpoint(run, model, optimizer, scaler, step, rank, world, protocol, coverage=None):
    folder = run / f"checkpoint_{step:06d}"
    temp = folder.with_name(folder.name + ".incomplete")
    if rank == 0:
        temp.mkdir(exist_ok=False)
    dist.barrier()
    torch.save(rng_state(coverage), temp / f"rank_{rank}_rng.pth")
    if rank == 0:
        torch.save(
            dict(
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                scaler=scaler.state_dict(),
                step=step,
                protocol=protocol,
            ),
            temp / "full_state.pth",
        )
    dist.barrier()
    if rank == 0:
        write_json(temp / "manifest.json", dict(status="complete", step=step, world_size=world, full_state=True))
        temp.rename(folder)
    dist.barrier()
    return folder


def report_coverage(coverage, run, step, rank, device, protocol):
    domains = {}
    for domain, counts in sorted(coverage.items()):
        combined = torch.tensor(counts, device=device)
        dist.all_reduce(combined)
        counts = combined.cpu().numpy()
        slots = protocol["global_batch"]
        if protocol["arm"].startswith("gt_virtual"):
            expected = (step // 2) * slots + (step % 2) * ((slots + 1 - int(domain == "virtual")) // 2)
        else:
            expected = step * slots
        if int(counts.sum()) != expected or int(counts.max() - counts.min()) > 1:
            raise RuntimeError(f"Unexpected consumed-anchor coverage: {domain}/{step}")
        domains[domain] = dict(
            anchors=len(counts),
            exposures=int(counts.sum()),
            unique_seen=int(np.count_nonzero(counts)),
            unseen=int(np.count_nonzero(counts == 0)),
            complete_cycles=int(counts.min()),
            minimum_exposures=int(counts.min()),
            maximum_exposures=int(counts.max()),
        )
    if rank == 0:
        report = dict(step=step, sampling="domain-wise permutation cycles", domains=domains)
        write_json(run / "coverage.json", report)
        write_json(run / f"checkpoint_{step:06d}/coverage.json", report)


def main():
    p = argparse.ArgumentParser()
    for name in ("infos", "output", "pretrained"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    p.add_argument("--smoke-steps", type=int, default=4)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--sampling", choices=("iid", "cycle"), default="iid")
    recovery = p.add_mutually_exclusive_group()
    recovery.add_argument("--resume", type=Path)
    recovery.add_argument("--extend-from", type=Path)
    args = p.parse_args()
    budget = budget_for_arm(args.arm)
    rank, world, local = [int(os.environ[k]) for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK")]
    if world != 8 and not (args.smoke and world == 1):
        raise ValueError("Formal protocol requires eight ranks")
    torch.cuda.set_device(local)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda", local)
    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=30))
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    run = args.output
    if rank == 0:
        run.mkdir(parents=True, exist_ok=bool(args.resume))
    dist.barrier()
    receipt = json.loads((args.infos / "preparation_receipt.json").read_text())
    if receipt["status"] != "complete":
        raise RuntimeError("Incomplete indexes")
    if args.sampling == "cycle":
        if receipt.get("evaluation_phases") != list(range(5)):
            raise RuntimeError("The full-coverage protocol requires all five evaluation phases")
        if args.extend_from or args.precision != "fp32":
            raise ValueError("Full-coverage retraining requires FP32 and no old-protocol extension")
    for file, values in receipt["files"].items():
        if digest(args.infos / file) != values["sha256"]:
            raise RuntimeError(f"Data changed: {file}")
    model = build_model(args.pretrained).to(device)
    wrapped = DistributedDataParallel(model, device_ids=[local], find_unused_parameters=False)
    # Official BEVDepth uses AdamW and an image-count-scaled base learning rate.
    global_batch = world * args.batch_size
    lr = 2e-4 * global_batch / 64
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-7)
    scaler = torch.amp.GradScaler("cuda", enabled=args.precision == "fp16", init_scale=1)
    protocol = dict(
        arm=args.arm,
        seed=args.seed,
        world_size=world,
        global_batch=global_batch,
        batch_size_per_rank=args.batch_size,
        budget=budget,
        base_lr=lr,
        optimizer="AdamW",
        weight_decay=1e-7,
        schedule="500-update 1/3 warmup; cosine to .001 base LR",
        model="BEVDepth R50 single frame 4-camera 800x448",
        precision=args.precision,
        cpu_targets=True,
        spatial_augmentation="fixed resize+pad; no BDA/IDA random augmentation",
        depth_supervision="native LiDAR rotated to canonical frame; nearest camera Z",
        source_commit="d78c7b58b10b9ada940462ba83ab24d99cae5833",
        gt_per_update=global_batch // 2 if args.arm.startswith("gt_virtual") else global_batch,
        virtual_per_update=global_batch // 2 if args.arm.startswith("gt_virtual") else 0,
        infos=receipt["files"],
        split_contract_sha256=digest(args.infos / "split_contract.json"),
        pretrained_sha256=digest(args.pretrained),
        qualification=args.smoke,
    )
    start = 0
    coverage = None
    if args.sampling == "cycle":
        protocol.update(
            sampling="domain-wise permutation cycles",
            evaluation_phases=list(range(5)),
            source_hz=10,
            temporal_hz=2,
            coverage_policy="each domain completes a cycle before repeating anchors",
        )
        domains = ("gt", "virtual") if args.arm.startswith("gt_virtual") else ("gt",)
        coverage = {d: np.zeros(receipt["domains"][d]["counts"]["train"], dtype=np.int64) for d in domains}
    torch.manual_seed(args.seed + rank + 100)
    random.seed(args.seed + rank + 100)
    recovery_path = args.resume or args.extend_from
    if recovery_path:
        state = torch.load(recovery_path / "full_state.pth", map_location="cpu", weights_only=True)
        if args.extend_from:
            validate_extension(state["protocol"], protocol, state["step"])
            anchor_lrs = {g["lr"] for g in state["optimizer"]["param_groups"]}
            if len(anchor_lrs) != 1:
                raise ValueError("Continuation requires a common optimizer LR")
            protocol["continuation"] = dict(
                parent_checkpoint=str(args.extend_from.resolve()),
                parent_protocol=state["protocol"],
                start_step=state["step"],
                anchor_lr=anchor_lrs.pop(),
                policy="hold saved LR for first update; cosine tail to base_lr * .001; no warmup",
                validation_policy="every 2000 steps, including frozen parent candidates",
            )
        elif state["protocol"].get("continuation"):
            protocol["continuation"] = state["protocol"]["continuation"]
        if not args.extend_from and state["protocol"] != protocol:
            raise RuntimeError("Resume protocol changed")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start = state["step"]
        rng = torch.load(recovery_path / f"rank_{rank}_rng.pth", weights_only=True, map_location="cpu")
        torch.set_rng_state(rng["torch"])
        torch.cuda.set_rng_state(rng["cuda"])
        random.setstate(rng["python"])
        if coverage is not None:
            saved_coverage = rng.get("anchor_coverage", {})
            if set(saved_coverage) != set(coverage):
                raise RuntimeError("Missing consumed-anchor coverage on resume")
            for domain, counts in saved_coverage.items():
                if tuple(counts.shape) != coverage[domain].shape:
                    raise RuntimeError("Changed anchor count on resume")
                coverage[domain] = counts.numpy().copy()
        optimizer_steps = [int(v["step"].item()) for v in optimizer.state.values() if "step" in v]
        if not optimizer_steps or min(optimizer_steps) != start or max(optimizer_steps) != start:
            raise RuntimeError("Optimizer step was not restored")
        rng_matches = (
            torch.equal(torch.get_rng_state(), rng["torch"])
            and torch.equal(torch.cuda.get_rng_state(), rng["cuda"])
            and random.getstate() == rng["python"]
        )
        if not rng_matches or len(optimizer.state) != len(state["optimizer"]["state"]):
            raise RuntimeError("Incomplete optimizer/RNG recovery")
        write_json(
            run / f"restored_rank_{rank}.json",
            dict(
                status="complete",
                source=str(recovery_path),
                step=start,
                model_strict_load=True,
                optimizer_states=len(optimizer.state),
                optimizer_step_min=min(optimizer_steps),
                optimizer_step_max=max(optimizer_steps),
                rng_matches=rng_matches,
                optimizer_lr=[g["lr"] for g in optimizer.param_groups],
                scaler_restored=True,
            ),
        )
        del state, rng
    if rank == 0:
        write_json(
            run / "manifest.json",
            dict(
                protocol, torch=str(torch.__version__), device=torch.cuda.get_device_name(local), workers=args.workers
            ),
        )
    total, interval = (start + args.smoke_steps, args.smoke_steps) if args.smoke else (budget, 2000)
    continuation = protocol.get("continuation", {})
    plan = PlannedBatches(
        args.infos,
        args.arm.startswith("gt_virtual"),
        rank,
        args.seed,
        total,
        start,
        args.batch_size,
        cpu_targets=True,
        sampling=args.sampling,
        world_size=world,
    )
    options = dict(num_workers=args.workers, batch_size=None, worker_init_fn=worker_init, pin_memory=True)
    if args.workers:
        options.update(multiprocessing_context="spawn", prefetch_factor=2, persistent_workers=True)
    loader = DataLoader(plan, **options)
    model.train()
    iterator = iter(loader)
    timings, waits = [], []
    torch.cuda.reset_peak_memory_stats()
    for _ in range(start, total):
        begun = time.monotonic()
        batch = next(iterator)
        data_wait = time.monotonic() - begun
        step = batch["step"]
        scale = learning_rate_scale(
            step, budget, continuation.get("start_step", 0), continuation.get("anchor_lr", lr) / lr
        )
        for group in optimizer.param_groups:
            group["lr"] = lr * scale
        batch = to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=args.precision == "fp16"):
            prediction, depths = wrapped(batch["images"], batch["mats"])
        targets = batch["targets"]
        detection = model.loss(targets, prediction)
        depth, valid_depth = depth_loss(batch["depth"], depths)
        if valid_depth == 0:
            raise RuntimeError(f"Missing depth supervision: {batch['token']}")
        loss = detection + depth
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite loss: {step}/{rank}")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 35.0, error_if_nonfinite=True)
        scaler.step(optimizer)
        scaler.update()
        if coverage is not None:
            for domain, index in zip(batch["domain"], batch["index"]):
                coverage[domain][index] += 1
        values = torch.stack([loss.detach(), detection.detach(), depth.detach()])
        dist.all_reduce(values)
        values /= world
        torch.cuda.synchronize()
        elapsed = time.monotonic() - begun
        timings.append(elapsed)
        waits.append(data_wait)
        if rank == 0 and (args.smoke or step <= start + 4 or step % 10 == 0):
            row = dict(
                stage="training",
                step=step,
                total=total,
                loss=float(values[0]),
                detection_loss=float(values[1]),
                depth_loss=float(values[2]),
                valid_depth_cells_rank0=valid_depth,
                grad_norm=float(grad),
                seconds=elapsed,
                data_wait_seconds=data_wait,
                scenes_per_second=global_batch / elapsed,
                peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                amp_scale=scaler.get_scale(),
                lr=lr * scale,
            )
            print(json.dumps(row), flush=True)
            write_json(run / "status.json", row)
        if step == total or (not args.smoke and step % interval == 0):
            save_checkpoint(run, model, optimizer, scaler, step, rank, world, protocol, coverage)
            if coverage is not None:
                report_coverage(coverage, run, step, rank, device, protocol)
        del batch, prediction, depths, targets, loss
    del iterator, loader, plan, wrapped, optimizer
    torch.cuda.empty_cache()
    if rank == 0:
        measured = timings[min(5, len(timings) - 1) :]
        measured_wait = waits[min(5, len(waits) - 1) :]
        write_json(
            run / "performance.json",
            dict(
                world_size=world,
                batch_size=args.batch_size,
                precision=args.precision,
                workers=args.workers,
                warmup_excluded=min(5, len(timings) - 1),
                measured_steps=len(measured),
                median_step_seconds=float(np.median(measured)),
                p90_step_seconds=float(np.percentile(measured, 90)),
                mean_step_seconds=float(np.mean(measured)),
                scenes_per_second=global_batch / float(np.mean(measured)),
                mean_data_wait_seconds=float(np.mean(measured_wait)),
                peak_allocated_gib_rank0=torch.cuda.max_memory_allocated() / 2**30,
            ),
        )
    val = FourCameraData(args.infos / "gt_val.jsonl")
    if args.smoke:
        val.infos = val.infos[: max(8, world * 2)]
        metrics = evaluate_model(model, val, run / "val_smoke", rank, world, device)
        state = torch.load(run / f"checkpoint_{total:06d}/full_state.pth", weights_only=True, map_location="cpu")
        model.load_state_dict(state["model"], strict=True)
        if rank == 0:
            write_json(
                run / "status.json",
                dict(
                    stage="smoke_complete",
                    updates=total - start,
                    start_step=start,
                    final_step=total,
                    evaluation_samples=len(val.infos),
                    checkpoint_reload=True,
                    formal_result=False,
                    metrics_status=metrics["status"],
                ),
            )
        dist.destroy_process_group()
        return
    candidates = []

    def candidate_checkpoint(step):
        if continuation and step <= continuation["start_step"]:
            return Path(continuation["parent_checkpoint"]).parent / f"checkpoint_{step:06d}"
        return run / f"checkpoint_{step:06d}"

    for step in range(interval, total + 1, interval):
        if rank == 0:
            write_json(
                run / "status.json", dict(stage="validation", checkpoint=step, completed_candidates=len(candidates))
            )
        state = torch.load(candidate_checkpoint(step) / "full_state.pth", map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"], strict=True)
        del state
        metrics = evaluate_model(model, val, run / f"val_{step:06d}", rank, world, device)
        if rank == 0:
            candidates.append(dict(step=step, mAP_10class=metrics["mAP_10class"]))
    selected = [min(candidates, key=lambda x: (-x["mAP_10class"], x["step"])) if rank == 0 else None]
    dist.broadcast_object_list(selected, src=0)
    if rank == 0:
        write_json(
            run / "selection.json",
            dict(
                selected=selected[0], candidates=candidates, test_used_for_selection=False, evaluation_world_size=world
            ),
        )
        write_json(run / "status.json", dict(stage="test", selected=selected[0]))
    state = torch.load(
        candidate_checkpoint(selected[0]["step"]) / "full_state.pth", weights_only=True, map_location="cpu"
    )
    model.load_state_dict(state["model"], strict=True)
    del state
    metrics = evaluate_model(model, FourCameraData(args.infos / "gt_test.jsonl"), run / "test", rank, world, device)
    if rank == 0:
        write_json(
            run / "status.json",
            dict(stage="complete", selected=selected[0], test_samples=metrics["samples"], mAP=metrics["mAP_10class"]),
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
