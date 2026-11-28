"""Bounded real-data qualification, not a formal detection benchmark."""

import argparse
import gc
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from bootstrap import model_config, register
from data import FrozenFourCameraData, digest
from evaluation import evaluate


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--infos", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pretrained", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--trust-legacy-checkpoints", action="store_true",
                        help="Allow legacy pickle loading for reviewed official/own checkpoints only")
    parser.add_argument("--verify-resume-update", action="store_true",
                        help="Rebuild after update 1 and restore model/optimizer/RNG before update 2")
    args = parser.parse_args()
    if args.trust_legacy_checkpoints:
        os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    if not 2 <= args.steps <= 20:
        parser.error("Qualification is bounded to 2-20 updates")
    args.output.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(4)
    if torch.version.hip:
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
    register()
    import mmcv
    import mmdet
    import mmdet3d
    from mmcv.runner import build_optimizer
    from mmdet3d.models import build_model

    cfg = model_config(args.pretrained)
    cfg.dump(str(args.output / "config.py"))
    model = build_model(cfg.model)
    model.init_weights()
    model.cuda().train()
    optimizer = build_optimizer(model, dict(
        type="AdamW", lr=2e-4, weight_decay=.01,
        paramwise_cfg=dict(custom_keys={"img_backbone": dict(lr_mult=.1)})))
    datasets = {domain: FrozenFourCameraData(args.infos / f"{domain}_train.pkl", cfg)
                for domain in ("gt", "virtual")}
    val = FrozenFourCameraData(args.infos / "gt_val.pkl", cfg, training=False)
    manifest = dict(
        kind="qualification_not_formal_training", seed=args.seed, steps=args.steps,
        trust_legacy_checkpoints=args.trust_legacy_checkpoints,
        model="official BEVFormer-Tiny R50 V1, four cameras, 800x440 pad 800x448",
        upstream_commit="66b65f3a1f58caf0507cb2a971b9c0e7f842376c",
        mmdet3d_commit="47285b3f1e9dba358e98fcd12e523cfd0769c876",
        compatibility_patch="mmdet3d MMCV ceiling 1.7.0 -> 1.7.2; V1-only plugin imports",
        initialization=dict(backbone=str(args.pretrained), sha256=digest(args.pretrained),
                            detection_head="random"),
        environment=dict(torch=torch.__version__, mmcv=mmcv.__version__,
                         mmdet=mmdet.__version__, mmdet3d=mmdet3d.__version__,
                         device=torch.cuda.get_device_name(0),
                         sdpa_backend="math" if torch.version.hip else "framework default",
                         visible_devices=os.environ.get("HIP_VISIBLE_DEVICES")),
        infos={key: value.receipt for key, value in datasets.items()},
        validation=val.receipt, split_contract_sha256=digest(args.infos / "split_contract.json"),
        can_bus="measured pose only; unavailable acceleration/angular-rate/velocity slots zero",
    )
    write_json(args.output / "manifest.json", manifest)
    losses = []
    for step in range(args.steps):
        domain = ("gt", "virtual")[step % 2]
        dataset = datasets[domain]
        index = 2 + step // 2
        start = time.monotonic()
        batch = dataset.train_batch(index, "cuda")
        optimizer.zero_grad(set_to_none=True)
        result = model(return_loss=True, **batch)
        loss, values = model._parse_losses(result)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss in {domain}")
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 35., error_if_nonfinite=True)
        probe = next(p for p in model.parameters() if p.grad is not None and torch.count_nonzero(p.grad))
        before = probe.detach().clone()
        optimizer.step()
        if torch.equal(before, probe.detach()):
            raise RuntimeError("Optimizer did not change the probed parameter")
        del before, probe
        torch.cuda.synchronize()
        row = dict(step=step + 1, domain=domain, token=dataset.infos[index]["token"],
                   loss=float(loss.detach()), grad_norm=float(grad),
                   seconds=time.monotonic() - start, components=values,
                   input_shape=list(batch["img"].shape),
                   boxes=len(batch["gt_labels_3d"][0]), parameter_changed=True,
                   after_restore=args.verify_resume_update and step > 0)
        losses.append(row)
        print(json.dumps(row), flush=True)
        write_json(args.output / "updates.json", losses)
        del batch, result, loss
        if step == 0 and args.verify_resume_update:
            recovery = args.output / "resume_after_update1.pth"
            torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                            step=1, python_rng=random.getstate(), numpy_rng=np.random.get_state(),
                            torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all()), recovery)
            del model, optimizer
            gc.collect()
            torch.cuda.empty_cache()
            model = build_model(cfg.model)
            model.init_weights()
            model.cuda().train()
            optimizer = build_optimizer(model, dict(
                type="AdamW", lr=2e-4, weight_decay=.01,
                paramwise_cfg=dict(custom_keys={"img_backbone": dict(lr_mult=.1)})))
            state = torch.load(recovery, map_location="cpu", weights_only=False)
            model.load_state_dict(state["model"], strict=True)
            optimizer.load_state_dict(state["optimizer"])
            random.setstate(state["python_rng"])
            np.random.set_state(state["numpy_rng"])
            torch.set_rng_state(state["torch_rng"])
            torch.cuda.set_rng_state_all(state["cuda_rng"])
            del state
            print("FULL_STATE_RESTORED_BEFORE_UPDATE_2", flush=True)
    checkpoint = args.output / "smoke_full_state.pth"
    torch.save(dict(state_dict=model.state_dict(), optimizer=optimizer.state_dict(),
                    step=args.steps, seed=args.seed, torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state_all()), checkpoint)
    restored = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(restored["state_dict"], strict=True)
    optimizer.load_state_dict(restored["optimizer"])
    del restored
    optimizer.zero_grad(set_to_none=True)
    model.eval()
    groups = {}
    for i, info in enumerate(val.infos):
        groups.setdefault(info["scene_token"], []).append(i)
    indices = [i for values in list(groups.values())[:2]
               for i in sorted(values, key=lambda j: val.infos[j]["timestamp"])[:3]]
    predictions = {}
    with torch.no_grad():
        for index in indices:
            result = model(return_loss=False, rescale=True,
                           **val.test_batch(index, "cuda", model.prev_frame_info))[0]["pts_bbox"]
            boxes = result["boxes_3d"]
            centers = torch.cat([boxes.gravity_center, boxes.tensor[:, 3:]], dim=1)
            predictions[val.infos[index]["token"]] = dict(
                boxes=centers.cpu().tolist(), scores=result["scores_3d"].cpu().tolist(),
                labels=result["labels_3d"].cpu().tolist())
            print(f"INFERENCE_COMPLETE {val.infos[index]['token']}", flush=True)
    subset = [val.infos[i] for i in indices]
    write_json(args.output / "predictions.json", predictions)
    metrics = evaluate(subset, predictions)
    metrics["qualification_only"] = True
    write_json(args.output / "smoke_detection_metrics.json", metrics)
    oracle = evaluate(subset, {}, oracle=True)
    if oracle["mAP_supported_classes"] < .999:
        raise RuntimeError(f"Perfect-box evaluation failed: {oracle}")
    write_json(args.output / "oracle_metrics.json", oracle)
    write_json(args.output / "qualification_receipt.json", dict(
        status="complete", finite_updates=len(losses), domains=["gt", "virtual"],
        checkpoint_restore="strict model and optimizer load passed", validation_predictions=len(predictions),
        rebuilt_and_updated_after_restore=args.verify_resume_update,
        scheduler="constant LR in this bounded qualification; not the formal cosine schedule",
        oracle_supported_mAP=oracle["mAP_supported_classes"],
        formal_benchmark=False, peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
    ))
    print("QUALIFICATION_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
