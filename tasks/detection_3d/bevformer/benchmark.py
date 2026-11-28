"""Eight-rank seed-0 comparison with scene-atomic temporal evaluation."""

import argparse
import copy
import datetime
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from bootstrap import model_config, register
from data import FrozenFourCameraData, digest, scene_shards
from evaluation import evaluate


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def run_eval(model, dataset, output, rank, world, device):
    if rank == 0:
        output.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    model.eval()
    model.prev_frame_info = dict(prev_bev=None, scene_token=None, prev_pos=0, prev_angle=0)
    indices = scene_shards(dataset.infos, world)[rank]
    results = {}
    with torch.no_grad():
        for index in indices:
            item = model(return_loss=False, rescale=True,
                         **dataset.test_batch(index, device, model.prev_frame_info))[0]["pts_bbox"]
            boxes = item["boxes_3d"]
            tensor = torch.cat([boxes.gravity_center, boxes.tensor[:, 3:]], dim=1)
            results[dataset.infos[index]["token"]] = dict(
                boxes=tensor.cpu().tolist(), labels=item["labels_3d"].cpu().tolist(),
                scores=item["scores_3d"].cpu().tolist())
    write_json(output / f"rank_{rank}.json", dict(
        status="complete", rank=rank, world_size=world, indices=indices, predictions=results))
    dist.barrier()
    metrics = None
    if rank == 0:
        merged, collected = {}, []
        for r in range(world):
            record = json.loads((output / f"rank_{r}.json").read_text())
            if set(merged).intersection(record["predictions"]):
                raise RuntimeError("Duplicate prediction tokens across ranks")
            collected.extend(record["indices"])
            merged.update(record["predictions"])
        if sorted(collected) != list(range(len(dataset.infos))):
            raise RuntimeError("Missing or duplicated evaluation indices")
        metrics = evaluate(dataset.infos, merged)
        metrics.update(evaluation_world_size=world, temporal_sharding="whole scene/phase")
        write_json(output / "detection_metrics.json", metrics)
        write_json(output / "collection.json", dict(
            status="complete", world_size=world, samples=len(merged),
            missing=0, duplicates=0, sample_tokens=list(merged)))
    dist.barrier()
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--infos", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pretrained", type=Path, required=True)
    parser.add_argument("--arm", choices=("gt_only_10k", "gt_only_40k", "gt_virtual_40k"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    local = int(os.environ["LOCAL_RANK"])
    if world != 8:
        raise RuntimeError("Frozen protocol requires eight ranks and global batch eight")
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=30))
    torch.set_num_threads(4)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    register()
    from mmdet3d.models import build_model
    from mmcv.runner import build_optimizer

    cfg = model_config(args.pretrained)
    run = args.root / (args.arm + f"_seed{args.seed}" + ("_smoke" if args.smoke else ""))
    if rank == 0:
        run.mkdir(parents=True, exist_ok=bool(args.resume))
        cfg.dump(str(run / "config.py"))
    dist.barrier()
    model = build_model(cfg.model)
    model.init_weights()
    model.to(device)
    wrapped = DistributedDataParallel(model, device_ids=[local], find_unused_parameters=True)
    optimizer = build_optimizer(model, dict(
        type="AdamW", lr=2e-4, weight_decay=.01,
        paramwise_cfg=dict(custom_keys={"img_backbone": dict(lr_mult=.1)})))
    initial_lrs = [group["lr"] for group in optimizer.param_groups]
    mixed = args.arm.startswith("gt_virtual")
    datasets = {domain: FrozenFourCameraData(args.infos / f"{domain}_train.pkl", cfg)
                for domain in (("gt", "virtual") if mixed else ("gt",))}
    budget = 10000 if args.arm.endswith("10k") else 40000
    total, interval = (2, 2) if args.smoke else (budget, budget // 20)
    rng = np.random.default_rng(args.seed * 1000 + rank + 17)
    # Identical model initialization, independent per-rank augmentations/sampling.
    random.seed(args.seed * 1000 + rank + 100)
    np.random.seed(args.seed * 1000 + rank + 100)
    torch.manual_seed(args.seed * 1000 + rank + 100)
    torch.cuda.manual_seed(args.seed * 1000 + rank + 100)
    start_step = 0
    if args.resume:
        state = torch.load(args.resume / "full_state.pth", map_location="cpu", weights_only=False)
        if state["arm"] != args.arm or state["budget"] != budget or state["seed"] != args.seed:
            raise RuntimeError("Resume protocol mismatch")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        start_step = state["step"]
        state = torch.load(args.resume / f"rank_{rank}_rng.pth", weights_only=False)
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        rng.bit_generator.state = state["sampler"]
        torch.set_rng_state(state["torch"])
        torch.cuda.set_rng_state(state["cuda"], device)
        del state
    if rank == 0:
        write_json(run / "manifest.json", dict(
            arm=args.arm, seed=args.seed, budget=budget, qualification=args.smoke,
            world_size=world, global_batch=8, per_rank_batch=1,
            gt_per_update=4 if mixed else 8, virtual_per_update=4 if mixed else 0,
            optimizer="AdamW", learning_rate=2e-4, backbone_lr_multiplier=.1,
            schedule="500-step linear warmup from 1/3, cosine to 1e-3 of base LR",
            validation_candidates=1 if args.smoke else 20,
            selection="maximum GT val mAP_10class, ties earliest step", test_used_for_selection=False,
            initial_backbone_sha256=digest(args.pretrained),
            split_contract_sha256=digest(args.infos / "split_contract.json"),
            data={d: data.receipt for d, data in datasets.items()},
            upstream_commit="66b65f3a1f58caf0507cb2a971b9c0e7f842376c",
            torch=torch.__version__, device=torch.cuda.get_device_name(local),
        ))
    checkpoint_steps = list(range(interval, total + 1, interval))
    model.train()
    for step in range(start_step, total):
        begun = time.monotonic()
        ratio = .001 + .999 * (1 + math.cos(math.pi * step / budget)) / 2
        ratio *= (1 / 3 + 2 / 3 * step / 500) if step < 500 else 1
        for group, base_lr in zip(optimizer.param_groups, initial_lrs):
            group["lr"] = base_lr * ratio
        domain = "virtual" if mixed and (rank + step) % 2 else "gt"
        dataset = datasets[domain]
        index = int(rng.integers(len(dataset.infos)))
        batch = dataset.train_batch(index, device)
        optimizer.zero_grad(set_to_none=True)
        loss, values = model._parse_losses(wrapped(return_loss=True, **batch))
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step + 1}, rank {rank}")
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 35., error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()
        del batch, loss
        if rank == 0 and (step < 3 or (step + 1) % 10 == 0):
            row = dict(step=step + 1, total=total, loss=values, grad_norm=float(grad),
                       lr=optimizer.param_groups[0]["lr"], seconds=time.monotonic() - begun)
            print(json.dumps(row), flush=True)
            write_json(run / "status.json", dict(stage="training", **row))
        if (step + 1) % interval == 0:
            folder = run / f"checkpoint_{step + 1:06d}"
            temporary = folder.with_name(folder.name + ".incomplete")
            if rank == 0:
                temporary.mkdir(exist_ok=False)
            dist.barrier()
            torch.save(dict(python=random.getstate(), numpy=np.random.get_state(),
                            sampler=rng.bit_generator.state, torch=torch.get_rng_state(),
                            cuda=torch.cuda.get_rng_state(device)), temporary / f"rank_{rank}_rng.pth")
            if rank == 0:
                torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                step=step + 1, budget=budget, arm=args.arm, seed=args.seed),
                           temporary / "full_state.pth")
            dist.barrier()
            if rank == 0:
                write_json(temporary / "manifest.json", dict(status="complete", step=step + 1,
                                                             world_size=world, full_state=True))
                temporary.rename(folder)
            dist.barrier()
    del datasets, wrapped, optimizer
    torch.cuda.empty_cache()
    if args.smoke:
        # Multi-rank qualification uses only a small GT val subset, never GT test.
        val = FrozenFourCameraData(args.infos / "gt_val.pkl", cfg, training=False)
        groups = {}
        for info in val.infos:
            groups.setdefault(info["scene_token"], []).append(info)
        val.infos = [info for values in list(groups.values())[:8]
                     for info in sorted(values, key=lambda item: item["timestamp"])[:2]]
        metrics = run_eval(model, val, run / "val_smoke", rank, world, device)
        if rank == 0:
            write_json(run / "status.json", dict(stage="smoke_complete", finite_updates=total,
                                                world_size=world, evaluation_samples=len(val.infos),
                                                evaluation_status=metrics["status"], formal_result=False))
        dist.destroy_process_group()
        return
    val = FrozenFourCameraData(args.infos / "gt_val.pkl", cfg, training=False)
    candidates = []
    for step in checkpoint_steps:
        if rank == 0:
            write_json(run / "status.json", dict(stage="validation", checkpoint=step,
                                                completed_candidates=len(candidates)))
        checkpoint = run / f"checkpoint_{step:06d}" / "full_state.pth"
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"], strict=True)
        del state
        # Fixed evaluation RNG, same per-rank frame ordering for every candidate and arm.
        torch.manual_seed(args.seed + rank)
        metrics = run_eval(model, val, run / f"val_{step:06d}", rank, world, device)
        if rank == 0:
            candidates.append(dict(step=step, mAP_10class=metrics["mAP_10class"]))
    selected = [None]
    if rank == 0:
        selected[0] = min(candidates, key=lambda item: (-item["mAP_10class"], item["step"]))["step"]
        write_json(run / "selection.json", dict(selected_step=selected[0], candidates=candidates,
                                                test_used_for_selection=False, evaluation_world_size=world))
        write_json(run / "status.json", dict(stage="test", checkpoint=selected[0]))
    dist.broadcast_object_list(selected, src=0)
    state = torch.load(run / f"checkpoint_{selected[0]:06d}/full_state.pth", map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"], strict=True)
    del state, val
    test = FrozenFourCameraData(args.infos / "gt_test.pkl", cfg, training=False)
    metrics = run_eval(model, test, run / "test", rank, world, device)
    if rank == 0:
        write_json(run / "status.json", dict(stage="complete", selected_step=selected[0],
                                            test_samples=len(test.infos), mAP=metrics["mAP_10class"]))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
