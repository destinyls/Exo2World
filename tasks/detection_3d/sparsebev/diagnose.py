"""Isolated eight-rank SparseBEV ablations; never promotes a formal run."""

import argparse
import datetime
import json
import os
from pathlib import Path
import random
import time

import cv2
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from tasks.detection_3d.common.benchmark import (
    build, code_hashes, restore_rng, run_evaluation, snapshot, write_json,
)
from tasks.detection_3d.common.experiment import resumed_lr_scale
from tasks.detection_3d.common.image_geometry import ImageGeometry
from tasks.detection_3d.common.model_profiles import profile
from tasks.detection_3d.common.periodic_validation import preserve_training_state
from tasks.detection_3d.common.prepare import digest
from tasks.detection_3d.common.runner_data import TemporalUpdates, identity, to_device, worker_init


VARIANTS = {
    "baseline": dict(layout="legacy", history=False, lr_multiplier=1.0),
    "sampling": dict(layout="aligned", history=False, lr_multiplier=1.0),
    "history": dict(layout="legacy", history=True, lr_multiplier=1.0),
    "lr": dict(layout="legacy", history=False, lr_multiplier=0.25),
    "sampling_history": dict(layout="aligned", history=True, lr_multiplier=1.0),
    "sampling_lr": dict(layout="aligned", history=False, lr_multiplier=0.25),
    "combined": dict(layout="aligned", history=True, lr_multiplier=0.25),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--infos", required=True, type=Path)
    parser.add_argument("--pretrained", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--updates", type=int, default=400)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--probe-only", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.updates <= 2000:
        raise ValueError("Diagnosis is bounded to at most 2000 updates after the parent")
    rank, world, local = (int(os.environ[k]) for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK"))
    if world != 8:
        raise ValueError("The paired diagnostic uses the original eight-rank batch")
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=20))
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    parent_receipt = json.loads((args.parent / "manifest.json").read_text())
    if (parent_receipt["status"] != "complete" or parent_receipt["world_size"] != 8
            or parent_receipt["step"] != 2000):
        raise ValueError("A complete pre-degradation checkpoint 2000 is required")
    for path in [args.parent / "full_state.pth", *[args.parent / f"rank_{r}.pth" for r in range(world)]]:
        if path.stat().st_size <= 0:
            raise ValueError(f"Empty parent state: {path}")
    if rank == 0 and digest(args.parent / "full_state.pth") != parent_receipt["full_state_sha256"]:
        raise ValueError("Parent checkpoint digest mismatch")
    variant = VARIANTS[args.variant]
    source = Path(__file__).parent / "upstream/models/sparsebev_sampling.py"
    aligned = "scale_weights.permute(0, 3, 2, 1, 4, 5)" in source.read_text()
    if aligned != (variant["layout"] == "aligned"):
        raise ValueError("Variant and isolated source snapshot differ")
    if args.output.resolve() == args.parent.parent.resolve():
        raise ValueError("Diagnostic must not write into the formal run")
    if args.resume:
        if args.resume.resolve().parent != args.output.resolve():
            raise ValueError("Diagnostic resume must stay in its own output")
        receipt = json.loads((args.resume / "manifest.json").read_text())
        if receipt["status"] != "complete" or receipt["world_size"] != world:
            raise ValueError("Incomplete diagnostic resume")
        if rank == 0 and digest(args.resume / "full_state.pth") != receipt["full_state_sha256"]:
            raise ValueError("Changed diagnostic resume checkpoint")
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=bool(args.resume))
    dist.barrier()
    # This explicit local parent was produced by our own benchmark runner.
    state_path = (args.resume or args.parent) / "full_state.pth"
    state = torch.load(state_path, map_location="cpu", weights_only=False)
    original = state["protocol"]
    if original["model"] != "sparsebev" or original["budget"] != 100000:
        raise ValueError("Wrong parent experiment")
    if original["infos_sha256"] != digest(args.infos / "manifest.json"):
        raise ValueError("Changed data contract")
    if original["pretrained_sha256"] != digest(args.pretrained):
        raise ValueError("Changed initialization")
    geometry = ImageGeometry("original")
    policy = profile("sparsebev").policy()
    seed = original["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model, optimizer = build("sparsebev", args.pretrained, len(policy.offsets_us), device, geometry)
    base_lrs = [group["lr"] * variant["lr_multiplier"] for group in optimizer.param_groups]
    model.detector.stop_prev_grad = 0 if variant["history"] else 1
    model.detector.checkpoint_frame_features = variant["history"]
    wrapped = DistributedDataParallel(model, device_ids=[local], find_unused_parameters=True)
    model.load_state_dict(state["model"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    start = state["step"]
    stop = parent_receipt["step"] + args.updates
    if start >= stop:
        raise ValueError("No new diagnostic updates requested")
    protocol = dict(original)
    protocol.update(code_sha256=code_hashes("sparsebev"), diagnostic=True, qualification=False)
    protocol["diagnosis"] = dict(variant=args.variant, **variant, parent=str(args.parent),
                                parent_sha256=parent_receipt["full_state_sha256"],
                                runner_sha256=digest(Path(__file__)),
                                stop_prev_grad=model.detector.stop_prev_grad,
                                checkpoint_frame_features=variant["history"], full_validation=True,
                                automatic_promotion=False)
    if args.resume and original != protocol:
        raise ValueError("Resume changed diagnostic configuration")
    saved = torch.load((args.resume or args.parent) / f"rank_{rank}.pth",
                       map_location="cpu", weights_only=False)
    coverage = saved["coverage"]
    restore_rng(saved)
    del saved, state
    if rank == 0:
        if not args.resume:
            write_json(args.output / "manifest.json", dict(protocol=protocol, device=torch.cuda.get_device_name(local)))
        write_json(args.output / "status.json", dict(stage="starting", step=start, stop=stop))
    plan = TemporalUpdates(args.infos, "sparsebev", original["mixed"], seed, rank, world,
                           start, stop, policy, geometry)
    loader = DataLoader(plan, batch_size=None, num_workers=2, pin_memory=False,
                        collate_fn=identity, worker_init_fn=worker_init,
                        generator=torch.Generator().manual_seed(seed + rank + 991),
                        multiprocessing_context="spawn", persistent_workers=True, prefetch_factor=2)
    model.train()
    torch.cuda.reset_peak_memory_stats()
    for item in loader:
        step = item["step"]
        begun = time.monotonic()
        batch = to_device(item["batch"], device)
        if tuple(batch["images"].shape[-2:]) != (704, 1280):
            raise ValueError("Changed original image geometry")
        probe = args.probe_only and step == start + 1
        if probe:
            batch["images"].requires_grad_(True)
        for group, rate in zip(optimizer.param_groups, base_lrs):
            group["lr"] = rate * resumed_lr_scale(step - 1, original["budget"], original.get("schedule"))
        optimizer.zero_grad(set_to_none=True)
        losses = wrapped(return_loss=True, **batch)
        loss, components = model._parse_losses(losses)
        if not torch.isfinite(loss):
            raise ValueError("Non-finite diagnostic loss")
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 35., error_if_nonfinite=True)
        if probe:
            norms = batch["images"].grad.flatten(2).norm(dim=-1).detach().cpu().tolist()[0]
            nonzero = [value > 0 for value in norms]
            if variant["history"] and not all(nonzero):
                raise ValueError("Full-history gradient did not reach every frame")
            if not variant["history"] and (any(nonzero[:-1]) or not nonzero[-1]):
                raise ValueError("Current-only gradient contract failed")
            write_json(args.output / f"gradient_probe_rank_{rank}.json",
                       dict(status="complete", frame_gradient_norms=norms,
                            history_grad=variant["history"], step=step))
        optimizer.step()
        coverage[item["domain"]][item["index"]] += 1
        if step <= start + 2:
            write_json(args.output / f"input_rank{rank}_step{step}.json",
                       {key: value for key, value in item.items() if key != "batch"})
        if step <= start + 2 or step % 20 == 0 or step == stop:
            torch.cuda.synchronize()
            values = torch.tensor([float(gradient), time.monotonic() - begun,
                                   torch.cuda.max_memory_allocated() / 2**30], device=device)
            dist.all_reduce(values, op=dist.ReduceOp.MAX)
            if rank == 0:
                row = dict(stage="training", step=step, stop=stop, variant=args.variant,
                           loss=components["loss"], components=components, grad_norm_max=float(values[0]),
                           step_seconds_max=float(values[1]), peak_gib_max=float(values[2]),
                           lr=optimizer.param_groups[0]["lr"])
                write_json(args.output / "status.json", row)
                print(json.dumps(row), flush=True)
        del loss, losses, batch, item
    del loader, plan, wrapped
    snapshot(args.output, model, optimizer, stop, rank, world, protocol, coverage, device)
    if args.probe_only:
        if rank == 0:
            write_json(args.output / "status.json", dict(stage="probe_complete", step=stop, formal_result=False))
        dist.destroy_process_group()
        return
    if rank == 0:
        write_json(args.output / "status.json", dict(stage="validation", step=stop))
    checkpoint = args.output / f"checkpoint_{stop:06d}"
    sha = json.loads((checkpoint / "manifest.json").read_text())["full_state_sha256"]
    with preserve_training_state(model, device, lambda buffer: dist.broadcast(buffer, src=0)):
        metrics = run_evaluation("sparsebev", model, args.infos, policy, "val",
                                 args.output / f"val_{stop:06d}", rank, world, device, sha, geometry=geometry)
    if rank == 0:
        result = dict(stage="complete", step=stop, variant=args.variant, mAP_10class=metrics["mAP_10class"],
                      samples=metrics["samples"], world_size=world, test_used=False,
                      automatic_promotion=False, finished_unix=time.time())
        write_json(args.output / "status.json", result)
        print(json.dumps(result), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
