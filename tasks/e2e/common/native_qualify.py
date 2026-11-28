"""Bounded native-model qualification, not an experiment coordinator.

Train two updates, exit, restore in a new process, continue to four. Evaluation
uses the complete frozen validation split and the existing planning metric.
"""
import argparse
import importlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from .fourcam import FourCameraData, scene_partitions
from .image_protocol import image_spec, runtime_protocol
from .protocol import ELIGIBLE, sha256


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def seed(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)


def rng():
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch=torch.get_rng_state(), device=torch.cuda.get_rng_state())


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state(state["device"])


def train(args, adapter, model, optimizer_config, rank, world, device):
    if hasattr(adapter, 'build_optimizer'):
        build_optimizer = adapter.build_optimizer
    else:
        from mmcv.runner import build_optimizer
    filename = "gt_train.pkl" if args.arm == "gt_only" else "mixed_train.pkl"
    data = FourCameraData(args.infos / filename)
    # Fixed per-domain sequence slots for bounded verification. No full-data
    # training budget, sampler, or formal result is implied by four updates.
    virtual = set(FourCameraData(args.infos / "virtual_train.pkl").lookup)
    pool = []
    want_virtual = args.arm == "gt_virtual" and rank >= world // 2
    for i, row in enumerate(data.rows):
        is_virtual = (row["scene_token"], int(row["timestamp"])) in virtual
        if is_virtual == want_virtual and np.asarray(row["gt_ego_fut_masks"]).all() and adapter.eligible(data, i):
            pool.append(i)
    if len(pool) < world * 4:
        raise ValueError("Insufficient real qualification samples")
    optimizer = build_optimizer(model, optimizer_config)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=8)
    start = 0
    contract = dict(protocol=runtime_protocol(), arm=args.arm, world_size=world, initialization="native random, qualification only",
                    infos_sha256=sha256(args.infos / filename),
                    runtime_sha256=sha256(Path("runtime_manifest.json")),
                    sampler="bounded deterministic per-domain slots", global_batch=world)
    if args.resume:
        receipt = json.loads((args.resume / "manifest.json").read_text())
        if receipt["contract"] != contract or receipt["step"] != 2:
            raise ValueError("Resume contract differs")
        model.load_state_dict(torch.load(args.resume / "model.pth", map_location="cpu", weights_only=False))
        state = torch.load(args.resume / f"rank_{rank}.pth", map_location="cpu", weights_only=False)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start = state["step"]
        restore_rng(state["rng"])
        write(args.output / f"resume_rank_{rank}.json", dict(status="restored", step=start,
              optimizer_states=len(optimizer.state), scheduler_step=scheduler.last_epoch,
              rng_restored=True, runtime_cache="explicit per-sample causal windows; no cross-batch state"))
    ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[device], find_unused_parameters=True)
    ddp.train()
    for step in range(start, args.stop):
        index = pool[(step * world + rank) % len(pool)]
        sample = adapter.train_inputs(data, index, device)
        image = sample['img'] if 'img' in sample else sample['img_inputs'][0]
        if tuple(image.shape[-2:]) != tuple(image_spec(runtime_protocol())["model_size"][::-1]):
            raise ValueError("Actual model input differs from the runtime image protocol")
        optimizer.zero_grad(set_to_none=True)
        now = time.monotonic()
        losses = ddp(return_loss=True, **sample)
        terms = {k: (sum(v) if isinstance(v, (list, tuple)) else v).mean()
                 for k, v in losses.items() if "loss" in k}
        loss = sum(terms.values())
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite native loss at update {step+1}")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 35, error_if_nonfinite=True)
        if not norm > 0:
            raise RuntimeError("No nonzero model gradient")
        optimizer.step()
        scheduler.step()
        torch.cuda.synchronize()
        record = dict(step=step+1, rank=rank, token=data.rows[index]["token"], domain="virtual" if want_virtual else "gt",
                      loss=float(loss.detach()), losses={k:float(v.detach()) for k,v in terms.items()},
                      gradient_norm=float(norm), seconds=time.monotonic()-now,
                      image_shape=list((sample['img'] if 'img' in sample else sample['img_inputs'][0]).shape),
                      lr=[g["lr"] for g in optimizer.param_groups])
        write(args.output / f"step_{step+1:06d}_rank_{rank}.json", record)
        if rank == 0:
            print(json.dumps(record), flush=True)
    checkpoint = args.output / f"full_iter_{args.stop:06d}"
    checkpoint.mkdir(parents=True, exist_ok=True)
    state = dict(step=args.stop, optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), rng=rng())
    torch.save(state, checkpoint / f"rank_{rank}.pth")
    if rank == 0:
        torch.save(model.state_dict(), checkpoint / "model.pth")
    dist.barrier()
    if rank == 0:
        paths = [checkpoint / "model.pth"] + [checkpoint / f"rank_{r}.pth" for r in range(world)]
        if any(not p.is_file() or not p.stat().st_size for p in paths):
            raise RuntimeError("Incomplete full-state checkpoint")
        write(checkpoint / "manifest.json", dict(status="complete", step=args.stop, contract=contract,
              files={p.name:p.stat().st_size for p in paths}))


def evaluate(args, adapter, model, rank, world, device):
    from frozen_planning_eval import PlanningMetric
    if not args.resume:
        raise ValueError("Evaluation requires a verified four-update checkpoint")
    manifest = json.loads((args.resume / "manifest.json").read_text())
    if (manifest["status"] != "complete" or manifest["step"] != 4
            or manifest["contract"]["world_size"] != 8
            or manifest["contract"]["arm"] != args.arm
            or manifest["contract"]["protocol"] != runtime_protocol()
            or manifest["contract"]["runtime_sha256"] != sha256(Path('runtime_manifest.json'))):
        raise ValueError("Missing eight-rank training checkpoint")
    model.load_state_dict(torch.load(args.resume / "model.pth", map_location="cpu", weights_only=False))
    model.eval()
    data = FourCameraData(args.infos / "gt_val.pkl")
    indices = scene_partitions(data.rows, world)[rank]
    records = []
    with torch.no_grad():
        for index in indices:
            prediction = adapter.predict(model, data, index, device)
            if prediction.shape != (6, 2) or not torch.isfinite(prediction).all():
                raise ValueError("Invalid native planner output")
            records.append(dict(index=index, token=data.rows[index]["token"], trajectory=prediction.tolist()))
    audit = args.output / "rank_audit"
    write(audit / f"rank_{rank}.json", dict(status="complete", world_size=world, rank=rank,
          indices=indices, sample_tokens=[r["token"] for r in records]))
    gathered = [None] * world
    dist.all_gather_object(gathered, records)
    if rank:
        return
    merged = sorted(sum(gathered, []), key=lambda r:r["index"])
    if [r["index"] for r in merged] != list(range(340)) or len({r["token"] for r in merged}) != 340:
        raise ValueError("Missing or duplicated validation samples")
    metric = PlanningMetric()
    for record in merged:
        row = data.rows[record["index"]]
        if not np.asarray(row["gt_ego_fut_masks"]).all():
            continue
        predicted = torch.tensor(record["trajectory"], dtype=torch.float32)[None]
        target = torch.as_tensor(row["gt_ego_fut_trajs"], dtype=torch.float32).cumsum(0)[None]
        metric.update(predicted, target, torch.ones_like(target), data.future_boxes(record["index"]))
    if int(metric.total) != ELIGIBLE["val"]:
        raise ValueError("Complete-future validation count differs")
    metrics = {}
    for key, values in metric.compute().items():
        pointwise = values.tolist()
        prefix = [float(np.mean(pointwise[:i+1])) for i in range(6)]
        selected = [prefix[i] for i in (1, 3, 5)]
        metrics[key] = dict(pointwise=pointwise, prefix_means=prefix, at_1s_2s_3s=selected,
                            average=float(np.mean(selected)))
    write(audit / "collection.json", dict(status="complete", world_size=world, samples=340,
          missing_samples=[], duplicate_samples=[], indices=list(range(340)), sample_tokens=[r["token"] for r in merged]))
    write(args.output / "predictions.json", merged)
    write(args.output / "planning_metrics.json", dict(status="complete", protocol=runtime_protocol(),
          predictions=340, eligible_samples=220, excluded_incomplete_future=120, metrics=metrics,
          l2_unit="metres", collision_unit="fraction", qualification_only=True,
          metric_source_sha256=sha256(Path("frozen_planning_eval.py")), test_used=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "evaluate"], required=True)
    parser.add_argument("--arm", choices=["gt_only", "gt_virtual"], required=True)
    parser.add_argument("--infos", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stop", type=int, choices=[2, 4], default=2)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    if world != 8:
        raise ValueError("Qualification requires eight ranks")
    device = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(device)
    dist.init_process_group("nccl")
    seed(0)
    adapter = importlib.import_module("adapter")
    model, optimizer_config = adapter.build_model()
    model = model.cuda(device)
    seed(rank)
    if args.mode == "train":
        train(args, adapter, model, optimizer_config, rank, world, device)
    else:
        evaluate(args, adapter, model, rank, world, device)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
