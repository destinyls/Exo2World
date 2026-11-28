"""Bounded real-data optimization, full-state reload and held-out GT voxel evaluation."""

import argparse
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

from tasks.occupancy_prediction.common.dataset import OccupancyDataset
from tasks.occupancy_prediction.common.gradients import checked_clip_grad_norm
from tasks.occupancy_prediction.common.metrics import OccupancyMetrics
from tasks.occupancy_prediction.common.runtime import build_adapter


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2)


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--upstream", required=True)
    p.add_argument("--infos", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    result = dict(model=args.model, status="running", started_unix=time.time(),
                  scope="single-device minimal native model qualification, not formal training",
                  optimizer_updates=4, evaluation_samples=4, steps=[], seed=0, pretrained=None)
    try:
        logging.disable(logging.INFO)
        os.environ["OCC_NATIVE_WORKDIR"] = str(args.output.resolve() / "native")
        source_manifest = Path(os.environ.get("OCC_CODE_ROOT", ".")) / "source_manifest.json"
        if source_manifest.is_file():
            result["code_manifest_sha256"] = hashlib.sha256(source_manifest.read_bytes()).hexdigest()
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        adapter = build_adapter(args.model, args.upstream)
        model = adapter.model
        write(args.output / "resolved_model.json", dict(adapter.config))
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=.01)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.)
        datasets = {domain: OccupancyDataset(args.infos, domain, "train", history=adapter.history)
                    for domain in ("gt", "virtual")}
        result["data"] = {d: dataset.identity for d, dataset in datasets.items()}
        for step in range(4):
            domain = ("gt", "virtual")[step % 2]
            dataset = datasets[domain]
            index = 40 + 81 * (step // 2)
            sensor, target = dataset.sensors(index), dataset.target(index)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            start = time.time()
            losses = adapter.loss(sensor, target)
            loss = sum(v.mean() if torch.is_tensor(v) else sum(x.mean() for x in v)
                       for k, v in losses.items() if "loss" in k)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite native loss: {losses}")
            loss.backward()
            norm = checked_clip_grad_norm(model.parameters())
            optimizer.step()
            scheduler.step()
            torch.cuda.synchronize()
            row = dict(step=step + 1, domain=domain, frame_id=sensor["frame_id"],
                       loss=float(loss), grad_norm=float(norm), seconds=time.time() - start,
                       image_shape=list(sensor["images"].shape), target_shape=list(target.shape))
            result["steps"].append(row)
            print(json.dumps(row), flush=True)
            if step == 1:
                state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                             step=2, python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                             device=torch.cuda.get_rng_state_all())
                checkpoint = args.output / "full_step_000002.pth"
                torch.save(state, checkpoint)
                loaded = torch.load(checkpoint, map_location="cpu", weights_only=False)
                model.load_state_dict(loaded["model"], strict=True)
                optimizer.load_state_dict(loaded["optimizer"])
                scheduler.load_state_dict(loaded["scheduler"])
                random.setstate(loaded["python"])
                np.random.set_state(loaded["numpy"])
                torch.set_rng_state(loaded["torch"])
                torch.cuda.set_rng_state_all(loaded["device"])
                if loaded["step"] != 2:
                    raise RuntimeError("Resume position mismatch")
                result["restore"] = dict(step=2, model_strict=True, optimizer=True, scheduler=True, rng=True,
                                         checkpoint_bytes=checkpoint.stat().st_size)
                del loaded, state
        validation = OccupancyDataset(args.infos, "gt", "val", history=adapter.history)
        indices = [40, 121, 202, 283]
        metric = OccupancyMetrics([validation.index[i].current.frame_id for i in indices])
        model.eval()
        with torch.no_grad():
            for i in indices:
                sensor = validation.sensors(i)
                prediction = adapter.predict(sensor)
                metric.update(sensor["frame_id"], prediction, validation.target(i))
        metrics = metric.result()
        metrics["scope"] = "four held-out GT anchors; plumbing check, not benchmark accuracy"
        write(args.output / "metrics.json", metrics)
        result["status"] = "qualified_single_device"
        result["evaluation"] = {k: metrics[k] for k in ("samples", "semantic_miou", "occupied_iou")}
    except Exception as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        traceback.print_exc()
    result["finished_unix"] = time.time()
    write(args.output / "receipt.json", result)
    print(json.dumps(result), flush=True)
    raise SystemExit(0 if result["status"] == "qualified_single_device" else 1)


if __name__ == "__main__":
    main()
