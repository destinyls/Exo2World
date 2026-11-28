"""Read-only environment and GT/Virtual target qualification, not model acceptance."""

import argparse
import importlib
import json
import time
from pathlib import Path

import numpy as np

from tasks.occupancy_prediction.common.dataset import OccupancyDataset


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--infos", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = dict(started_unix=time.time(), environment={}, data=[])
    for name in ("torch", "mmcv", "mmdet", "mmdet3d", "mmseg", "mmengine", "spconv"):
        try:
            m = importlib.import_module(name)
            result["environment"][name] = dict(version=getattr(m, "__version__", "unknown"), path=m.__file__)
        except Exception as e:
            result["environment"][name] = dict(error=f"{type(e).__name__}: {e}")
    import torch
    result["device"] = dict(available=torch.cuda.is_available(), count=torch.cuda.device_count(),
                           name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                           hip=torch.version.hip, cuda=torch.version.cuda)
    for domain, split in (("gt", "train"), ("virtual", "train"), ("gt", "val")):
        dataset = OccupancyDataset(args.infos, domain, split)
        sensors = dataset.sensors(0)
        target = dataset.target(0)
        ids, counts = np.unique(target, return_counts=True)
        result["data"].append(dict(**dataset.identity, anchor_count=len(dataset),
                                  frame_id=sensors["frame_id"], rgb_shape=list(sensors["images"].shape),
                                  target_shape=list(target.shape), labels=dict(zip(map(str, ids), map(int, counts)))))
    result["status"] = "data_probe_complete_not_model_qualified"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
