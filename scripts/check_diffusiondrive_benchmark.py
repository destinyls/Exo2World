"""Bounded real-pipeline and forward/backward gate before formal training."""
import argparse
import gc
import json
import random
from pathlib import Path

import numpy as np
import torch
from mmcv import Config
from mmcv.parallel import collate, scatter
from mmcv.runner import load_checkpoint
from mmdet.datasets import build_dataset
from mmdet.models import build_detector

import diffusiondrive_benchmark_plugin
from diffusiondrive_benchmark_plugin import DomainBalancedSequenceSampler


def check(root):
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.set_num_threads(4)
    cfg = Config.fromfile(str(root / "configs/gt_virtual_seed0.py"))
    dataset = build_dataset(cfg.data.train)
    rows = []
    # Check exact per-step ratio, phase continuity and state restoration on 8 virtual ranks.
    samplers = [DomainBalancedSequenceSampler(dataset, batch_size=6, world_size=8, rank=r, seed=0)
                for r in range(8)]
    streams = [iter(s) for s in samplers]
    for step in range(20):
        indices = [item["idx"] for stream in streams for item in next(stream)]
        domains = [dataset.data_infos[i]["benchmark_domain"] for i in indices]
        assert domains.count("gt") == domains.count("virtual") == 24
    saved = samplers[0].state_dict()
    expected = [x["idx"] for x in next(streams[0])]
    samplers[0].load_state_dict(saved)
    assert [x["idx"] for x in next(iter(samplers[0]))] == expected
    for domain in ("gt", "virtual"):
        index = next(i for i, row in enumerate(dataset.data_infos) if row["benchmark_domain"] == domain
                     and np.all(row["gt_ego_fut_masks"]))
        item = dataset[index]
        assert item["img_metas"].data["token"] == dataset.data_infos[index]["token"]
        assert tuple(item["img"].data.shape) == (4, 3, 256, 704)
        model = build_detector(cfg.model, train_cfg=cfg.get("train_cfg"), test_cfg=cfg.get("test_cfg"))
        model.init_weights()
        load_checkpoint(model, cfg.load_from, map_location="cpu", strict=False)
        model.cuda().train()
        data = scatter(collate([item], samples_per_gpu=1), [0])[0]
        losses = model(return_loss=True, **data)
        loss, _ = model._parse_losses(losses)
        assert torch.isfinite(loss)
        loss.backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        assert gradients and all(torch.isfinite(g).all() for g in gradients)
        assert any(torch.count_nonzero(g) for g in gradients)
        rows.append(dict(domain=domain, sample_token=dataset.data_infos[index]["token"],
                         loss=float(loss.detach()), finite_gradient_tensors=len(gradients)))
        del model, data, losses, loss, gradients
        gc.collect()
        torch.cuda.empty_cache()
    result = dict(status="passed", evidence="two single-batch forward/backward; not benchmark performance",
                  rows=rows, mixture_steps_checked=20, sampler_state_restore=True,
                  torch_version=torch.__version__, device=torch.cuda.get_device_name(0))
    (root / "preflight.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    check(parser.parse_args().root)
