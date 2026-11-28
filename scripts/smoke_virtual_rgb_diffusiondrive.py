#!/usr/bin/env python3
"""Actual DiffusionDrive image pipelines and one bounded forward/backward check."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import random
import sys

import numpy as np


def unwrap(value):
    return value.data if hasattr(value, "data") else value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--code-root", type=Path, required=True)
    parser.add_argument("--infos-root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(args.code_root))
    import torch
    from mmcv import Config
    from mmcv.parallel import collate, scatter
    from mmcv.runner import load_checkpoint
    from mmdet.datasets import build_dataset
    from mmdet.models import build_detector

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.set_num_threads(4)
    importlib.import_module("projects.mmdet3d_plugin")
    cfg = Config.fromfile(str(args.base_config))
    cfg.work_dir = str(args.output_dir)
    for split in ("train", "val", "test"):
        section = cfg.data[split]
        section.ann_file = str(args.infos_root / f"gt_vehicle_infos_{split}.pkl")
        section.data_root = str(args.dataset_root)
        section.work_dir = str(args.output_dir)
        section.data_aug_conf.H = 704
        section.data_aug_conf.W = 1280
        section.data_aug_conf.resize_lim = (0.57, 0.63) if split == "train" else (0.60, 0.60)
        for transform in section.pipeline:
            if transform["type"] == "Collect" and "token" not in transform["meta_keys"]:
                transform["meta_keys"] = [*transform["meta_keys"], "token"]
        if "eval_config" in section:
            section.eval_config.ann_file = section.ann_file
            section.eval_config.data_root = section.data_root
    cfg.custom_hooks = []
    cfg.checkpoint_config = None
    cfg.dump(str(args.output_dir / "smoke_config.py"))
    report = {"status": "running", "seed": 0, "evidence": "real DiffusionDrive, no optimizer step or saved weights",
              "config": str(args.base_config), "source_resolution": [1280, 704],
              "model_image_shape": [4, 3, 256, 704], "datasets": {},
              "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "human_visual_quality_accepted": False}
    receipt = args.output_dir / "training_smoke.json"

    def save():
        receipt.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    try:
        datasets = {}
        for split in ("train", "val", "test"):
            dataset = build_dataset(cfg.data[split])
            datasets[split] = dataset
            phases, tokens = set(), set()
            for index in range(len(dataset)):
                info = dataset.data_infos[index]
                if tuple(info["cams"]) != ("CAM_FRONT", "CAM_RIGHT", "CAM_LEFT", "CAM_BACK"):
                    raise ValueError("Camera order is not the true-four-view contract")
                if len({cam["data_path"] for cam in info["cams"].values()}) != 4:
                    raise ValueError("Physical camera path duplication")
                item = dataset[index]
                image = unwrap(item["img"])
                projection = np.asarray(unwrap(item["projection_mat"]))
                if tuple(image.shape) != (4, 3, 256, 704) or projection.shape != (4, 4, 4):
                    raise ValueError("Actual image/projection tensor shape mismatch")
                if not torch.isfinite(image).all() or not np.isfinite(projection).all():
                    raise ValueError("Non-finite actual batch values")
                # Preserve the real token even if the dataset would resample an invalid record.
                metadata = unwrap(item["img_metas"])
                if metadata["token"] != info["token"]:
                    raise ValueError("Dataset silently replaced an invalid anchor")
                tokens.add(metadata["token"])
                phases.add(info["phase_offset"])
            report["datasets"][split] = {"actual_pipeline_items": len(tokens), "phases": sorted(phases),
                                         "projection_shape": [4, 4, 4], "image_shape": [4, 3, 256, 704]}
            save()
            print(json.dumps({"stage": "actual_model_loader", "split": split, **report["datasets"][split]}), flush=True)
        if not torch.cuda.is_available():
            raise RuntimeError("No HCU/CUDA device for actual model forward/backward")
        model = build_detector(cfg.model, train_cfg=cfg.get("train_cfg"), test_cfg=cfg.get("test_cfg"))
        model.init_weights()
        load_path = Path(cfg.load_from)
        if not load_path.is_absolute():
            load_path = args.code_root / load_path
        load_checkpoint(model, str(load_path), map_location="cpu", strict=False)
        model.cuda().train()
        model.zero_grad(set_to_none=True)
        sample = datasets["train"][0]
        batch = scatter(collate([sample], samples_per_gpu=1), [0])[0]
        losses = model(return_loss=True, **batch)
        loss, scalars = model._parse_losses(losses)
        if not torch.isfinite(loss).all():
            raise ValueError("Non-finite actual forward loss")
        loss.backward()
        gradients = [param.grad for param in model.parameters() if param.grad is not None]
        if not gradients or not all(torch.isfinite(grad).all() for grad in gradients):
            raise ValueError("Missing/non-finite actual backward gradients")
        if not any(torch.count_nonzero(grad).item() for grad in gradients):
            raise ValueError("All backward gradients are zero")
        report.update(status="passed", forward_loss=float(loss.detach().cpu()), losses=scalars,
                      gradient_tensors=len(gradients), gradients_finite=True,
                      cuda_device=torch.cuda.get_device_name(0), torch_version=torch.__version__,
                      initialization_checkpoint=str(load_path), optimizer_steps=0, saved_model_weights=False,
                      max_memory_allocated_bytes=torch.cuda.max_memory_allocated())
        save()
        print(json.dumps(report), flush=True)
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        save()
        raise


if __name__ == "__main__":
    main()
