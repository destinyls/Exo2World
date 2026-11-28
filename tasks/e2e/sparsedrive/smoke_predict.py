"""Two-frame native SparseDrive prediction after smoke-only Stage2 updates."""
import argparse
import json
from pathlib import Path


def main():
    import numpy as np
    import torch
    from e2e_image_protocol import install_evaluation_contract
    from mmcv import Config
    from mmcv.parallel import MMDataParallel, collate
    from mmcv.runner import wrap_fp16_model
    from mmcv.utils import import_modules_from_strings
    from mmdet.datasets import build_dataset
    from mmdet.models import build_detector

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    install_evaluation_contract(args.config)
    from mmcv.runner import load_checkpoint
    cfg = Config.fromfile(args.config)
    import_modules_from_strings(**cfg.custom_imports)
    dataset = build_dataset(cfg.data.val)
    model = build_detector(cfg.model, train_cfg=cfg.get("train_cfg"), test_cfg=cfg.get("test_cfg"))
    wrap_fp16_model(model)
    load_checkpoint(model, args.checkpoint, map_location="cpu", strict=True)
    model = MMDataParallel(model.cuda(), device_ids=[0]).eval()
    rows = []
    with torch.no_grad():
        for index in range(2):
            result = model(return_loss=False, rescale=True, **collate([dataset[index]], samples_per_gpu=1))
            plan = result[0]["img_bbox"]["final_planning"]
            values = plan.cpu().numpy() if torch.is_tensor(plan) else np.asarray(plan)
            if values.shape != (6, 2) or not np.isfinite(values).all():
                raise RuntimeError("Invalid native SparseDrive planning output")
            rows.append(dict(token=dataset.data_infos[index]["token"], prediction=values.tolist()))
    args.output.write_text(json.dumps(dict(status="passed", frames=rows, scope="smoke, not evaluation"), indent=2))


if __name__ == "__main__":
    main()
