"""Paired occupancy 100K training, qualification and periodic full-split evaluation."""

import argparse
import datetime
import json
import logging
import os
import random
import shutil
import time
import traceback
import uuid
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from tasks.detection_3d.common.sampling import CycleSampler
from tasks.occupancy_prediction.common.dataset import OccupancyDataset
from tasks.occupancy_prediction.common.distributed import broadcast_buffers
from tasks.occupancy_prediction.common.formal import (
    atomic_json,
    check_full_state,
    file_sha256,
    learning_rates,
    load_initialization,
    merge_evaluation,
    optimizer_groups,
    select_best,
    training_loss,
    validate_config,
)
from tasks.occupancy_prediction.common.gradients import checked_clip_grad_norm
from tasks.occupancy_prediction.common.metrics import OccupancyMetrics
from tasks.occupancy_prediction.common.pipeline import ordered_prefetch
from tasks.occupancy_prediction.common.prepared_inputs import prepare_training_sample
from tasks.occupancy_prediction.common.qualification import VAL_INDICES, canonical_hash, state_digest
from tasks.occupancy_prediction.common.runtime import build_adapter


def gather(value):
    values = [None] * dist.get_world_size()
    dist.all_gather_object(values, value)
    return values


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                device=torch.cuda.get_rng_state())


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state(state["device"])


class TrainingModule(torch.nn.Module):
    def __init__(self, adapter):
        super().__init__()
        self.model = adapter.model
        self.adapter = adapter

    def forward(self, sensor, target):
        return self.adapter.loss(sensor, target)


class Scheduler:
    def __init__(self, optimizer, config):
        self.optimizer, self.config, self.position = optimizer, config, 0
        self.set_position(0)

    def set_position(self, step):
        self.position = step
        for group, lr in zip(self.optimizer.param_groups, learning_rates(self.config, step)):
            group["lr"] = lr

    def state_dict(self):
        return dict(position=self.position, rates=learning_rates(self.config, self.position),
                    total_steps=self.config["total_steps"])

    def load_state_dict(self, state):
        if (state["total_steps"] != self.config["total_steps"]
                or state["rates"] != learning_rates(self.config, state["position"])):
            raise ValueError("Scheduler does not match the frozen budget")
        self.set_position(state["position"])


def snapshot(model, optimizer, scheduler, step, rank, identity):
    return dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                rng=rng_state(), step=step, sampler_cursor=step, rank=rank, contract_sha256=identity)


def save_state(root, model, optimizer, scheduler, step, rank, identity):
    directory = root / "checkpoints" / f"full_step_{step:06d}"
    directory.mkdir(parents=True, exist_ok=True)
    state = snapshot(model, optimizer, scheduler, step, rank, identity)
    digest = state_digest(state)
    path = directory / f"rank_{rank}.pth"
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite checkpoint: {path}")
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)
    ranks = gather(dict(rank=rank, bytes=path.stat().st_size, state_sha256=digest, pid=os.getpid()))
    if rank == 0:
        atomic_json(directory / "manifest.json", dict(status="complete", world_size=8, step=step,
                    contract_sha256=identity, ranks=ranks))
        weights = root / "checkpoints" / f"model_step_{step:06d}.pth"
        torch.save(dict(model=model.state_dict(), step=step, contract_sha256=identity), weights.with_suffix(".tmp"))
        os.replace(weights.with_suffix(".tmp"), weights)
    dist.barrier()
    return directory


def resume_state(directory, model, optimizer, scheduler, rank, identity):
    manifest = json.loads((directory / "manifest.json").read_text())
    check_full_state(manifest, identity, directory)
    own = next(r for r in manifest["ranks"] if r["rank"] == rank)
    loaded = torch.load(directory / f"rank_{rank}.pth", map_location="cpu", weights_only=False)
    if state_digest(loaded) != own["state_sha256"]:
        raise ValueError("Checkpoint checksum mismatch")
    step = manifest["step"]
    if (loaded["step"], loaded["sampler_cursor"], loaded["rank"], loaded["contract_sha256"]) != (step, step, rank, identity):
        raise ValueError("Checkpoint rank, cursor or contract mismatch")
    model.load_state_dict(loaded["model"], strict=True)
    optimizer.load_state_dict(loaded["optimizer"])
    scheduler.load_state_dict(loaded["scheduler"])
    restore_rng(loaded["rng"])
    if state_digest(snapshot(model, optimizer, scheduler, step, rank, identity)) != own["state_sha256"]:
        raise RuntimeError("Model/optimizer/scheduler/RNG/cursor restoration is not exact")
    return step, dict(exact_all_state=True, step=step, parent_pid=own["pid"], pid=os.getpid(),
                      independent_process=own["pid"] != os.getpid(), state_sha256=own["state_sha256"])


def evaluate(adapter, dataset, dataset_indices, directory, rank, status):
    model = adapter.model
    saved_rng, training = rng_state(), model.training
    buffers = {k: v.detach().clone() for k, v in model.named_buffers()}
    expected = [dataset.index[i].current.frame_id for i in dataset_indices]
    positions = list(range(rank, len(expected), 8))
    metric = OccupancyMetrics([expected[i] for i in positions])
    if rank == 0:
        if directory.exists():
            # Keep incomplete evaluation artifacts when resuming after an interruption.
            if (directory / "metrics.json").exists():
                raise FileExistsError(f"Evaluation already completed: {directory}")
            directory.rename(directory.with_name(f"{directory.name}_interrupted_{time.time_ns()}"))
        directory.mkdir(parents=True, exist_ok=False)
        atomic_json(status, dict(stage="evaluating", output=str(directory), total=len(expected), at_unix=time.time()))
    dist.barrier()
    try:
        broadcast_buffers(model)
        model.eval()
        def load(position):
            index = dataset_indices[position]
            return dataset.sensors(index), dataset.target(index)
        with torch.no_grad(), ordered_prefetch(positions, load, workers=1, ahead=2) as inputs:
            for count, position in enumerate(positions, 1):
                sensor, target = next(inputs)
                metric.update(sensor["frame_id"], adapter.predict(sensor), target)
                if count % 20 == 0 or count == len(positions):
                    atomic_json(directory / f"progress_rank_{rank}.json", dict(
                        rank=rank, complete=count, total=len(positions), at_unix=time.time()))
        shard = dict(metric.result(), rank=rank, world_size=8, indices=positions,
                     dataset_indices=[dataset_indices[i] for i in positions])
        atomic_json(directory / "rank_audit" / f"rank_{rank}.json", shard)
        shards = gather(shard)
        merged = merge_evaluation(expected, shards)
        if rank == 0:
            atomic_json(directory / "metrics.json", merged)
            atomic_json(directory / "rank_audit" / "collection.json", dict(status="complete", world_size=8,
                        indices=merged["indices"], frame_ids=merged["frame_ids"], duplicates=0, missing=0))
        return merged
    finally:
        with torch.no_grad():
            for key, value in model.named_buffers():
                value.copy_(buffers[key])
        model.train(training)
        restore_rng(saved_rng)


def retain_recovery(root, best_step, identity):
    """Only retire this run's superseded full states; every periodic model/metric stays."""
    directories = sorted((root / "checkpoints").glob("full_step_*"))
    keep = set(directories[-2:]) | {root / "checkpoints" / f"full_step_{best_step:06d}"}
    for directory in directories:
        if directory in keep:
            continue
        manifest = json.loads((directory / "manifest.json").read_text())
        check_full_state(manifest, identity, directory)
        if directory.is_symlink() or directory.parent != root / "checkpoints":
            raise ValueError("Unsafe recovery retention path")
        atomic_json(root / "retention" / f"{directory.name}.json", dict(
            removed_superseded_full_state=str(directory), manifest=manifest,
            retained_full_states=[str(p) for p in sorted(keep)], periodic_model_retained=True))
        shutil.rmtree(directory)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mode", choices=("qualification", "formal"), required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    config = validate_config(json.loads(args.config.read_text()))
    accepted = None
    if args.mode == "formal":
        accepted = json.loads((Path(config["output"]) / "qualified.json").read_text())
        if accepted.get("status") != "qualified" or not accepted.get("full_state_restore"):
            raise ValueError("Formal training requires accepted full-state qualification")
    rank, local = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != 8:
        raise RuntimeError("Exactly eight ranks required")
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=45))
    root = Path(config["output"]) / ("qualification" if args.mode == "qualification" else "run")
    phase = "resume" if args.resume else "fresh"
    session = gather(uuid.uuid4().hex if rank == 0 else None)[0]
    attempt = root / "attempts" / f"{phase}_{session}" / f"rank_{rank}"
    try:
        if rank == 0:
            root.mkdir(parents=True, exist_ok=bool(args.resume))
        dist.barrier()
        attempt.mkdir(parents=True, exist_ok=False)
        logging.disable(logging.INFO)
        import cv2
        cv2.setNumThreads(0)
        os.environ["OCC_NATIVE_WORKDIR"] = str(root / "native" / session)
        random.seed(config["seed"])
        np.random.seed(config["seed"])
        torch.manual_seed(config["seed"])
        torch.cuda.manual_seed(config["seed"])
        adapter = build_adapter(config["model"], config["upstream"])
        model = adapter.model
        initialization = load_initialization(model, config["pretrained"], config["model"])
        initial_model_sha = state_digest(model.state_dict())
        cache = Path(config["output"]) / "target_cache"
        domains = ("gt", "virtual") if config["arm"] == "gt_virtual" else ("gt",)
        datasets = {d: OccupancyDataset(config["infos"], d, "train", history=adapter.history, target_cache=cache) for d in domains}
        validation = OccupancyDataset(config["infos"], "gt", "val", history=adapter.history, target_cache=cache)
        sizes = {d: len(ds) for d, ds in datasets.items()}
        if sizes != ({"gt": 10368, "virtual": 43011} if len(domains) == 2 else {"gt": 10368}) or len(validation) != 1620:
            raise ValueError("Frozen dataset sizes changed")
        source = Path(os.environ["OCC_CODE_ROOT"]) / "source_manifest.json"
        protocol = dict(config=config, code_sha256=file_sha256(source), datasets={d: ds.identity for d, ds in datasets.items()},
                        upstream_sha256=file_sha256(Path(config["upstream"]).parent / "source_manifest.json"),
                        validation=validation.identity, sizes=sizes, precision="FP32", initial_model_sha256=initial_model_sha,
                        initialization=initialization, resolved_model=dict(adapter.config),
                        evaluation="full GT val1620 every2K; max occupied mIoU, earliest tie; GT test2754 once",
                        retention="all periodic model weights and metrics; latest two and best full states")
        identity = canonical_hash(protocol)
        if len(set(gather(identity))) != 1:
            raise ValueError("Rank protocols disagree")
        if accepted is not None and (accepted["contract_sha256"] != identity
                                     or accepted["code_sha256"] != protocol["code_sha256"]):
            raise ValueError("Formal configuration/code differs from accepted qualification")
        if rank == 0:
            if not args.resume:
                atomic_json(root / "protocol.json", protocol)
            elif canonical_hash(json.loads((root / "protocol.json").read_text())) != identity:
                raise ValueError("Resume protocol changed")
        ddp = DistributedDataParallel(TrainingModule(adapter), device_ids=[local], broadcast_buffers=True, static_graph=True)
        optimizer = torch.optim.AdamW(optimizer_groups(model, config["model"]),
                                      lr=config["lr"], weight_decay=config["weight_decay"])
        scheduler = Scheduler(optimizer, config)
        sampler = CycleSampler(sizes, config["seed"], 8, 1, len(domains) == 2, config["sampling"])
        start, restored = 0, None
        if args.resume:
            start, restored = resume_state(args.resume, model, optimizer, scheduler, rank, identity)
            atomic_json(attempt / "restore.json", restored)
        else:
            random.seed(config["seed"] + rank)
            np.random.seed(config["seed"] + rank)
            torch.manual_seed(config["seed"] + rank)
            torch.cuda.manual_seed(config["seed"] + rank)
        end = (4 if args.resume else 2) if args.mode == "qualification" else config["total_steps"]
        rows = []
        if args.resume and args.mode == "formal":
            rows = [json.loads(p.read_text()) for p in sorted((root / "validation").glob("step_*/metrics.json"))
                    if "_interrupted_" not in p.parent.name]
            if start % config["val_interval"] == 0 and not any(r["step"] == start for r in rows):
                directory = root / "validation" / f"step_{start:06d}"
                metrics = evaluate(adapter, validation, list(range(len(validation))), directory, rank, root / "status.json")
                metrics["step"] = start
                if rank == 0:
                    atomic_json(directory / "metrics.json", metrics)
                rows.append(metrics)
        with (attempt / "steps.jsonl").open("x", buffering=1) as log:
            def load(step):
                domain, index = sampler.sample(step - 1, rank)
                sensor, target = datasets[domain].sensors(index), datasets[domain].target(index)
                if config.get("prepared_inputs", False):
                    sensor = prepare_training_sample(adapter, sensor, target)
                return sensor, target
            with ordered_prefetch(range(start + 1, end + 1), load, workers=1, ahead=2) as inputs:
                for step in range(start + 1, end + 1):
                    begin = time.perf_counter()
                    sensor, target = next(inputs)
                    wait = time.perf_counter() - begin
                    domain, index = sampler.sample(step - 1, rank)
                    ddp.train()
                    optimizer.zero_grad(set_to_none=True)
                    rates = [g["lr"] for g in optimizer.param_groups]
                    losses = ddp(sensor, target)
                    loss = training_loss(losses)
                    if not torch.isfinite(loss):
                        raise RuntimeError("Non-finite loss")
                    loss.backward()
                    norm = checked_clip_grad_norm(model.parameters(), config["clip_norm"])
                    optimizer.step()
                    scheduler.set_position(step)
                    torch.cuda.synchronize()
                    record = dict(step=step, rank=rank, domain=domain, index=index, frame_id=sensor["frame_id"],
                                  loss=float(loss), grad_norm=float(norm), lr=rates, data_wait_seconds=wait,
                                  seconds=time.perf_counter() - begin, at_unix=time.time())
                    log.write(json.dumps(record) + "\n")
                    if step <= start + 2 or step % 10 == 0:
                        all_rows = gather(record)
                        if rank == 0:
                            update = dict(stage="training", arm=config["arm"], step=step, total_steps=config["total_steps"],
                                          loss=float(np.mean([r["loss"] for r in all_rows])),
                                          max_grad_norm=max(r["grad_norm"] for r in all_rows),
                                          seconds=max(r["seconds"] for r in all_rows), lr=rates, at_unix=time.time())
                            atomic_json(root / "status.json", update)
                            with (root / "train.jsonl").open("a") as aggregate:
                                aggregate.write(json.dumps(dict(update, ranks=all_rows)) + "\n")
                            print(json.dumps(update), flush=True)
                    del losses, loss, sensor, target
                    if step % config["val_interval"] == 0 or (args.mode == "qualification" and step == end):
                        save_state(root, model, optimizer, scheduler, step, rank, identity)
                        if args.mode == "qualification" and not args.resume:
                            continue
                        before = state_digest(snapshot(model, optimizer, scheduler, step, rank, identity)) if args.mode == "qualification" else None
                        indices = list(VAL_INDICES) if args.mode == "qualification" else list(range(len(validation)))
                        directory = root / "validation" / f"step_{step:06d}"
                        metrics = evaluate(adapter, validation, indices, directory, rank, root / "status.json")
                        metrics["step"] = step
                        if before is not None and before != state_digest(snapshot(model, optimizer, scheduler, step, rank, identity)):
                            raise RuntimeError("Evaluation changed model/optimizer/scheduler/RNG")
                        if rank == 0:
                            atomic_json(directory / "metrics.json", metrics)
                        if args.mode == "formal":
                            rows.append(metrics)
                            best = select_best(rows)
                            if rank == 0:
                                atomic_json(root / "selection.json", dict(status="provisional", selected_step=best["step"],
                                    semantic_miou=best["semantic_miou"], candidates=len(rows), test_used_for_selection=False,
                                    rule="maximum occupied-class semantic mIoU; earliest step on tie", evaluation_world_size=8))
                                retain_recovery(root, best["step"], identity)
                        dist.barrier()
        hashes = gather(state_digest(dict(model.named_parameters())))
        if len(set(hashes)) != 1:
            raise RuntimeError("DDP parameters diverged")
        receipt = dict(status="complete", mode=args.mode, start=start, end=end, contract_sha256=identity,
                       initial_model_sha256=initial_model_sha, restore=restored, rank=rank,
                       synchronized_parameters_sha256=hashes[0], evaluation_preserves_state=args.mode == "qualification" and bool(args.resume))
        ranks = gather(receipt)
        if args.mode == "formal":
            if len(rows) != 50 or {r["step"] for r in rows} != set(range(2000, 100001, 2000)):
                raise ValueError("Missing periodic validation candidates")
            best = select_best(rows)
            weights = torch.load(root / "checkpoints" / f"model_step_{best['step']:06d}.pth", map_location="cpu", weights_only=False)
            if weights["contract_sha256"] != identity or weights["step"] != best["step"]:
                raise ValueError("Selected weights do not match this run")
            model.load_state_dict(weights["model"], strict=True)
            testing = OccupancyDataset(config["infos"], "gt", "test", history=adapter.history, target_cache=cache)
            if len(testing) != 2754:
                raise ValueError("Frozen test size changed")
            evaluate(adapter, testing, list(range(len(testing))), root / "test", rank, root / "status.json")
            if rank == 0:
                atomic_json(root / "selection.json", dict(status="complete", selected_step=best["step"],
                    semantic_miou=best["semantic_miou"], candidates=50, test_used_for_selection=False,
                    rule="maximum occupied-class semantic mIoU; earliest step on tie", evaluation_world_size=8))
        if rank == 0:
            atomic_json(root / f"{phase}_receipt.json", dict(status="complete", mode=args.mode, ranks=ranks))
            atomic_json(root / "status.json", dict(stage="complete", mode=args.mode, step=end, at_unix=time.time()))
        dist.barrier()
    except Exception as error:
        atomic_json(attempt / "failure.json", dict(error=str(error), traceback=traceback.format_exc(), rank=rank, at_unix=time.time()))
        raise
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
