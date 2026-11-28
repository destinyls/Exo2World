"""Two independently launched eight-device processes: save at 2, restore to 4, evaluate 16 GT anchors."""

import argparse
import datetime
import hashlib
import json
import logging
import os
import random
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from tasks.occupancy_prediction.common.dataset import OccupancyDataset
from tasks.occupancy_prediction.common.distributed import broadcast_buffers
from tasks.occupancy_prediction.common.gradients import checked_clip_grad_norm
from tasks.occupancy_prediction.common.metrics import OccupancyMetrics
from tasks.occupancy_prediction.common.pipeline import ordered_prefetch
from tasks.occupancy_prediction.common.qualification import (
    VAL_INDICES,
    WORLD_SIZE,
    canonical_hash,
    check_checkpoint,
    contract,
    merge_metrics,
    state_digest,
    train_sample,
)
from tasks.occupancy_prediction.common.runtime import build_adapter


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2)


def gather(value):
    values = [None] * WORLD_SIZE
    dist.all_gather_object(values, value)
    return values


class TrainingModule(torch.nn.Module):
    def __init__(self, adapter):
        super().__init__()
        self.model = adapter.model
        self.adapter = adapter

    def forward(self, sensor, target):
        return self.adapter.loss(sensor, target)


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                device=torch.cuda.get_rng_state())


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state(state["device"])


def snapshot(model, optimizer, scheduler, step, rank, identity):
    return dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                rng=rng_state(), step=step, sampler_cursor=step, rank=rank, contract_sha256=identity)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--upstream", required=True)
    parser.add_argument("--infos", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=("train", "resume"), required=True)
    parser.add_argument("--input-workers", type=int, default=1)
    parser.add_argument("--prefetch-ahead", type=int, default=2)
    parser.add_argument("--target-cache", type=Path)
    parser.add_argument("--prepared-inputs", action="store_true")
    args = parser.parse_args()
    rank, local_rank = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != WORLD_SIZE:
        raise RuntimeError("This qualification requires exactly eight devices")
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=30))
    phase = args.output / args.phase
    result = dict(rank=rank, local_rank=local_rank, world_size=WORLD_SIZE, model=args.model,
                  phase=args.phase, pid=os.getpid(), status="running", started_unix=time.time(), steps=[])
    try:
        if rank == 0:
            phase.mkdir(parents=True, exist_ok=False)
        dist.barrier()
        logging.disable(logging.INFO)
        import cv2
        cv2.setNumThreads(0)
        os.environ["OCC_NATIVE_WORKDIR"] = str(phase / "native")
        manifest = Path(os.environ["OCC_CODE_ROOT"]) / "source_manifest.json"
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        torch.cuda.manual_seed(0)
        adapter = build_adapter(args.model, args.upstream)
        if args.prepared_inputs and not hasattr(adapter, "loss_inputs"):
            raise ValueError("Adapter does not expose deterministic host preparation")
        model = adapter.model
        datasets = {d: OccupancyDataset(args.infos, d, "train", history=adapter.history,
                                       target_cache=args.target_cache) for d in ("gt", "virtual")}
        result["input_pipeline"] = dict(workers=args.input_workers, ahead=args.prefetch_ahead,
                                         target_cache=str(args.target_cache) if args.target_cache else None,
                                         prepared_inputs=args.prepared_inputs)
        protocol = contract(args.model, hashlib.sha256(manifest.read_bytes()).hexdigest(),
                            {d: ds.identity for d, ds in datasets.items()})
        protocol["host_prepared_inputs"] = args.prepared_inputs
        identity = canonical_hash(protocol)
        if rank == 0:
            write(phase / "protocol.json", protocol)
            write(phase / "resolved_model.json", dict(adapter.config))
        if len(set(gather(identity))) != 1:
            raise RuntimeError("Rank protocol mismatch")
        ddp = DistributedDataParallel(TrainingModule(adapter), device_ids=[local_rank],
                                      broadcast_buffers=True, static_graph=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=.01)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.)
        checkpoint = args.output / "full_step_000002"
        if args.phase == "resume":
            saved = json.loads((checkpoint / "manifest.json").read_text())
            check_checkpoint(saved, identity)
            own = next(r for r in saved["ranks"] if r["rank"] == rank)
            path = checkpoint / f"rank_{rank}.pth"
            if path.stat().st_size != own["bytes"]:
                raise RuntimeError("Truncated checkpoint")
            loaded = torch.load(path, map_location="cpu", weights_only=False)
            if state_digest(loaded) != own["state_sha256"]:
                raise RuntimeError("Checkpoint state checksum mismatch")
            if (loaded["step"], loaded["sampler_cursor"], loaded["rank"], loaded["contract_sha256"]) != (2, 2, rank, identity):
                raise RuntimeError("Resume position or identity mismatch")
            model.load_state_dict(loaded["model"], strict=True)
            optimizer.load_state_dict(loaded["optimizer"])
            scheduler.load_state_dict(loaded["scheduler"])
            restore_rng(loaded["rng"])
            actual = snapshot(model, optimizer, scheduler, 2, rank, identity)
            if state_digest(actual) != own["state_sha256"]:
                raise RuntimeError("Model, optimizer, scheduler, sampler or RNG failed exact restoration")
            result["restore"] = dict(exact_all_state=True, step=2, sampler_cursor=2,
                                     lr=scheduler.get_last_lr(), parent_pid=own["pid"],
                                     independent_process=os.getpid() != own["pid"], state_sha256=own["state_sha256"])
            del loaded, actual
            start, end = 3, 4
        else:
            random.seed(rank)
            np.random.seed(rank)
            torch.manual_seed(rank)
            torch.cuda.manual_seed(rank)
            start, end = 1, 2
        def load(step):
            domain, index = train_sample(step, rank)
            sensor, target = datasets[domain].sensors(index), datasets[domain].target(index)
            if args.prepared_inputs:
                from tasks.occupancy_prediction.common.prepared_inputs import prepare_training_sample
                sensor = prepare_training_sample(adapter, sensor, target)
            return sensor, target
        with ordered_prefetch(range(start, end + 1), load, workers=args.input_workers,
                              ahead=args.prefetch_ahead) as inputs:
            for step in range(start, end + 1):
                total_begin = time.perf_counter()
                sensor, target = next(inputs)
                data_seconds = time.perf_counter() - total_begin
                domain, index = train_sample(step, rank)
                ddp.train()
                optimizer.zero_grad(set_to_none=True)
                begin = time.perf_counter()
                losses = ddp(sensor, target)
                loss = sum(v.mean() if torch.is_tensor(v) else sum(x.mean() for x in v)
                           for k, v in losses.items() if "loss" in k)
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite native loss")
                loss.backward()
                norm = checked_clip_grad_norm(model.parameters())
                optimizer.step()
                scheduler.step()
                torch.cuda.synchronize()
                row = dict(rank=rank, step=step, domain=domain, index=index, frame_id=sensor["frame_id"],
                           loss=float(loss), grad_norm=float(norm), lr=scheduler.get_last_lr(),
                           seconds=time.perf_counter() - begin, data_wait_seconds=data_seconds,
                           end_to_end_seconds=time.perf_counter() - total_begin,
                           image_shape=list(sensor["images"].shape))
                result["steps"].append(row)
                write(phase / f"rank_{rank}_step_{step}.json", row)
                print(json.dumps(row), flush=True)
                del sensor, target, losses, loss
        parameters = state_digest(dict(model.named_parameters()))
        hashes = gather(parameters)
        if len(set(hashes)) != 1:
            raise RuntimeError("DDP parameters diverged across ranks")
        result["synchronized_parameters_sha256"] = parameters
        if args.phase == "train":
            checkpoint.mkdir(parents=True, exist_ok=True)
            state = snapshot(model, optimizer, scheduler, 2, rank, identity)
            digest = state_digest(state)
            path = checkpoint / f"rank_{rank}.pth"
            temporary = path.with_suffix(".tmp")
            torch.save(state, temporary)
            os.replace(temporary, path)
            ranks = gather(dict(rank=rank, bytes=path.stat().st_size, state_sha256=digest, pid=os.getpid()))
            if rank == 0:
                write(checkpoint / "manifest.json", dict(status="complete", world_size=WORLD_SIZE, step=2,
                                                        contract_sha256=identity, ranks=ranks))
        else:
            # Rank-local BN buffers are restored exactly above; evaluation uses one common rank-zero state.
            broadcast_buffers(model)
            validation = OccupancyDataset(args.infos, "gt", "val", history=adapter.history)
            indices = list(VAL_INDICES[rank::WORLD_SIZE])
            metric = OccupancyMetrics([validation.index[i].current.frame_id for i in indices])
            model.eval()
            with torch.no_grad():
                for i in indices:
                    sensor = validation.sensors(i)
                    prediction = adapter.predict(sensor)
                    metric.update(sensor["frame_id"], prediction, validation.target(i))
                    print(json.dumps(dict(rank=rank, evaluated_index=i)), flush=True)
            shard = dict(metric.result(), rank=rank, indices=indices, world_size=WORLD_SIZE)
            write(phase / "rank_audit" / f"rank_{rank}.json", shard)
            shards = gather(shard)
            if rank == 0:
                merged = merge_metrics([validation.index[i].current.frame_id for i in VAL_INDICES], shards)
                merged.update(world_size=WORLD_SIZE, scope="16 held-out GT anchors; qualification only, not benchmark accuracy")
                write(phase / "metrics.json", merged)
                write(phase / "rank_audit" / "collection.json", dict(status="complete", world_size=WORLD_SIZE,
                      indices=list(VAL_INDICES), frame_ids=merged["frame_ids"], duplicates=0, missing=0))
        result.update(status="complete", finished_unix=time.time())
        write(phase / f"rank_{rank}.json", result)
        ranks = gather(result)
        if rank == 0:
            write(phase / "receipt.json", dict(status="complete", phase=args.phase, ranks=ranks,
                  scope="bounded eight-device qualification; no formal training", contract_sha256=identity))
        dist.barrier()
    except Exception as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        write(phase / f"failure_rank_{rank}_{os.getpid()}.json", result)
        raise
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
