"""Evaluate one immutable checkpoint using the campaign's frozen evaluator."""

import argparse
import datetime
import json
import os
import random
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, type=Path)
    args = parser.parse_args()
    job = json.loads(args.job.read_text())

    import cv2
    import numpy as np
    import torch
    import torch.distributed as dist

    from tasks.detection_3d.common.benchmark import build, run_evaluation, write_json
    from tasks.detection_3d.common.experiment import require_candidate
    from tasks.detection_3d.common.image_geometry import ImageGeometry
    from tasks.detection_3d.common.prepare import digest
    from tasks.detection_3d.common.schema import HistoryPolicy

    rank, local, world = (int(os.environ[name]) for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE"))
    if world != 8 or job["split"] != "val" or job["limit"] is not None:
        raise ValueError("Only complete eight-rank validation is authorized")
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=30))
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda", local)
    protocol = job["source_run_manifest"]["protocol"]
    for key, expected in {"model": job["model"], "arm": job["arm"], "budget": 100000,
                          "seed": 0, "world_size": 8, "precision": "fp32"}.items():
        if protocol[key] != expected:
            raise ValueError(f"Source protocol mismatch: {key}")
    infos = Path(job["infos"])
    if digest(infos / "manifest.json") != protocol["infos_sha256"]:
        raise ValueError("Changed validation infos")
    if rank == 0 and digest(Path(job["weights"])) != job["checkpoint_sha256"]:
        raise ValueError("Staged checkpoint hash mismatch")
    dist.barrier()
    for relative, expected in protocol["code_sha256"].items():
        # Each process checks the exact runtime files, not an unrelated local checkout.
        if rank == 0 and digest(Path(job["frozen_tasks"]) / relative) != expected:
            raise ValueError(f"Frozen source changed: {relative}")
    dist.barrier()
    seed = protocol["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    geometry = ImageGeometry("original")
    if protocol.get("image_geometry") != geometry.contract():
        raise ValueError("Source geometry is not unchanged native resolution")
    policy = HistoryPolicy(tuple(protocol["offsets_us"]))
    model, optimizer = build(job["model"], Path(job["pretrained"]), len(policy.offsets_us), device, geometry)
    del optimizer
    state = torch.load(job["weights"], map_location="cpu", weights_only=False, mmap=True)
    if state["step"] != job["step"] or state["protocol"] != protocol:
        raise ValueError("Checkpoint state/protocol differs from source manifest")
    if job["selection_eligible"]:
        require_candidate(job["step"], job["checkpoint_manifest"]["coverage"], protocol["budget"])
    model.load_state_dict(state["model"], strict=True)
    del state
    random.seed(seed + rank + 100)
    np.random.seed(seed + rank + 100)
    torch.manual_seed(seed + rank + 100)
    torch.cuda.manual_seed_all(seed + rank + 100)
    if rank == 0:
        write_json(Path(job["progress"]), dict(stage="validation", model=job["model"], arm=job["arm"],
                   step=job["step"], world_size=world, checkpoint_sha256=job["checkpoint_sha256"]))
        print(json.dumps(dict(stage="validation_started", model=job["model"], arm=job["arm"],
                              step=job["step"], world_size=world)), flush=True)
    metrics = run_evaluation(job["model"], model, infos, policy, "val", Path(job["output"]), rank, world,
                             device, job["checkpoint_sha256"], limit=None, geometry=geometry)
    if rank == 0:
        if (metrics["status"] != "complete" or metrics["samples"] != 1620
                or metrics["evaluation_world_size"] != 8):
            raise ValueError("Incomplete validation metrics")
        print(json.dumps(dict(stage="validation_complete", model=job["model"], arm=job["arm"],
                              step=job["step"], mAP=metrics["mAP_10class"], samples=metrics["samples"])), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
