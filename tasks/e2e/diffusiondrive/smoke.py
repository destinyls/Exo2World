#!/usr/bin/env python3
"""Two real planning updates separated by full-state restore, then one prediction."""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import json
import os
import random
import sys
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def replace_anchors(value, root):
    if isinstance(value, dict):
        return {k: replace_anchors(v, root) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [replace_anchors(v, root) for v in value]
    if isinstance(value, str) and value.endswith(".npy") and "kmeans" in value:
        return str(root / Path(value).name)
    return value


def single_device_batch(value, device):
    """Unpack one collated device chunk without MMCV's private stream API."""
    import torch
    from mmcv.parallel import DataContainer

    if isinstance(value, DataContainer):
        if len(value.data) != 1:
            raise ValueError("This smoke accepts exactly one device chunk")
        return value.data[0] if value.cpu_only else single_device_batch(value.data[0], device)
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {k: single_device_batch(v, device) for k, v in value.items()}
    if isinstance(value, list):
        return [single_device_batch(v, device) for v in value]
    if isinstance(value, tuple):
        return tuple(single_device_batch(v, device) for v in value)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--infos", type=Path, required=True, help="Trusted canonical GT/Virtual infos")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--stage1", type=Path, required=True)
    parser.add_argument("--backbone", type=Path, required=True)
    parser.add_argument("--anchors", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--trust-legacy-checkpoints", action="store_true",
                        help="Allow legacy pickle loading for reviewed official/own checkpoints only")
    args = parser.parse_args()
    if args.trust_legacy_checkpoints:
        os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    args.output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parent
    sys.path[:0] = [str(root / "upstream"), str(root.parents[2] / "scripts")]
    import numpy as np
    import torch
    if torch.version.hip:
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
    from mmcv import Config
    from mmcv.parallel import collate
    from mmcv.runner import build_optimizer, load_checkpoint
    from mmdet.datasets import build_dataset
    from mmdet.models import build_detector

    importlib.import_module("projects.mmdet3d_plugin")
    importlib.import_module("diffusiondrive_benchmark_plugin")
    from projects.mmdet3d_plugin.ops import deformable_aggregation_ext

    report = dict(status="running", task="planning", seed=args.seed, updates=[],
                  trust_legacy_checkpoints=args.trust_legacy_checkpoints,
                  qualification_only=True, official_benchmark=False)
    receipt = args.output / "smoke_receipt.json"

    def save():
        receipt.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    try:
        if not torch.cuda.is_available() or deformable_aggregation_ext is None:
            raise RuntimeError("Real accelerator and native deformable aggregation are required")
        report.update(torch=torch.__version__, device=torch.cuda.get_device_name(0),
                      hip=torch.version.hip, cuda=torch.version.cuda, native_aggregation=True,
                      sdpa_backend="math" if torch.version.hip else "framework default",
                      inputs={str(p): digest(p) for p in [args.stage1, args.backbone,
                              args.infos / "gt_train.pkl", args.infos / "gt_val.pkl"]})
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.set_num_threads(4)
        cfg = Config.fromfile(str(root / "upstream/projects/configs/diffusiondrive_configs/gt_vehicle_fourcam_6000.py"))
        cfg.model = replace_anchors(cfg.model, args.anchors.resolve())
        cfg.model.img_backbone.pretrained = str(args.backbone.resolve())
        cfg.load_from = str(args.stage1.resolve())
        cfg.work_dir = str(args.output.resolve())
        cfg.custom_hooks = []
        for split in ("train", "val", "test"):
            section = cfg.data[split]
            section.ann_file = str((args.infos / f"gt_{'val' if split == 'test' else split}.pkl").resolve())
            section.data_root = str(args.dataset_root.resolve())
            section.work_dir = cfg.work_dir
            section.data_aug_conf.update(H=704, W=1280,
                resize_lim=(0.57, 0.63) if split == "train" else (0.6, 0.6))
            for transform in section.pipeline:
                if transform["type"] == "Collect" and "token" not in transform["meta_keys"]:
                    transform["meta_keys"].append("token")
            if "eval_config" in section:
                section.eval_config.update(ann_file=section.ann_file, data_root=section.data_root)
        pipeline = cfg.data.train.pipeline
        pos = next(i for i, v in enumerate(pipeline) if v["type"] == "LoadPointsFromFile")
        pipeline.insert(pos + 1, dict(type="CanonicalizeNativeLidarPoints"))
        cfg.dump(str(args.output / "config.py"))
        train = build_dataset(cfg.data.train)
        val = build_dataset(cfg.data.test)

        def create_model():
            model = build_detector(cfg.model, train_cfg=cfg.get("train_cfg"), test_cfg=cfg.get("test_cfg"))
            model.init_weights()
            return model.cuda()

        model = create_model()
        load_checkpoint(model, str(args.stage1), map_location="cpu", strict=False)
        optimizer = build_optimizer(model, cfg.optimizer)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9)
        for step in range(2):
            model.train()
            batch = single_device_batch(collate([train[step]], samples_per_gpu=1), "cuda:0")
            optimizer.zero_grad(set_to_none=True)
            losses = model(return_loss=True, **batch)
            loss, scalars = model._parse_losses(losses)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 35., error_if_nonfinite=True)
            probe = next(p for p in model.parameters() if p.grad is not None and torch.count_nonzero(p.grad))
            before = probe.detach().clone()
            optimizer.step()
            scheduler.step()
            changed = not torch.equal(before, probe.detach())
            if not changed:
                raise RuntimeError("Optimizer did not update a parameter")
            report["updates"].append(dict(step=step + 1, loss=float(loss.detach()),
                grad_norm=float(grad), parameter_changed=changed, losses=scalars,
                learning_rates=scheduler.get_last_lr(), after_restore=step == 1))
            del batch, losses, loss, probe, before
            save()
            if step == 0:
                checkpoint = args.output / "full_state.pth"
                torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(), step=1, python_rng=random.getstate(),
                    numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
                    device_rng=torch.cuda.get_rng_state_all()), checkpoint)
                del model, optimizer, scheduler
                gc.collect()
                torch.cuda.empty_cache()
                model = create_model()
                optimizer = build_optimizer(model, cfg.optimizer)
                scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9)
                restored = torch.load(checkpoint, map_location="cpu", weights_only=False)
                model.load_state_dict(restored["model"], strict=True)
                optimizer.load_state_dict(restored["optimizer"])
                scheduler.load_state_dict(restored["scheduler"])
                random.setstate(restored["python_rng"])
                np.random.set_state(restored["numpy_rng"])
                torch.set_rng_state(restored["torch_rng"])
                torch.cuda.set_rng_state_all(restored["device_rng"])
                del restored
                report["full_state_restore"] = "strict model, optimizer, scheduler and all RNG states"
        optimizer.zero_grad(set_to_none=True)
        model.eval()
        with torch.no_grad():
            batch = single_device_batch(collate([val[0]], samples_per_gpu=1), "cuda:0")
            prediction = model(return_loss=False, rescale=True, **batch)
        if not prediction:
            raise RuntimeError("Empty inference result")

        def check_prediction(value):
            if torch.is_tensor(value):
                if not torch.isfinite(value).all():
                    raise RuntimeError("Non-finite prediction tensor")
                return value.numel()
            if isinstance(value, np.ndarray):
                if not np.isfinite(value).all():
                    raise RuntimeError("Non-finite prediction array")
                return value.size
            if isinstance(value, dict):
                return sum(check_prediction(v) for v in value.values())
            if isinstance(value, (list, tuple)):
                return sum(check_prediction(v) for v in value)
            if hasattr(value, "tensor"):
                return check_prediction(value.tensor)
            return 0

        elements = check_prediction(prediction)
        if not elements:
            raise RuntimeError("Inference contains no numeric predictions")
        torch.save(prediction, args.output / "prediction.pth")
        report.update(status="passed", inference_samples=len(prediction),
                      finite_prediction_elements=int(elements),
                      checkpoint_sha256=digest(args.output / "full_state.pth"),
                      peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30)
        save()
        print(json.dumps(report), flush=True)
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        save()
        raise


if __name__ == "__main__":
    main()
