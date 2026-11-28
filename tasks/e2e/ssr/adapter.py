"""Native SSR with four physical cameras and the shared planning infos."""
import numpy as np
import torch
from mmcv import Config

TRAIN_FRAME_OFFSETS = (-1, 0, 1)


def build_model():
    from bootstrap import register
    register()
    from mmdet3d.models import build_model as build
    cfg = Config.fromfile("projects/configs/SSR/SSR_e2e.py")
    cfg.model.pretrained = None
    cfg.model.pts_bbox_head.transformer.num_cams = 4
    attention = cfg.model.pts_bbox_head.transformer.encoder.transformerlayers.attn_cfgs[1]
    attention.num_cams = 4
    model = build(cfg.model)
    model.init_weights()
    return model, cfg.optimizer


def eligible(data, index):
    return data.neighbor(index, 1) is not None


def train_inputs(data, index, device):
    frames, metas, indices = data.window(index, 1, training=True, future=True)
    rows = [data.rows[i] for i in indices]
    def tensor(key):
        return torch.as_tensor(np.stack([r[key] for r in rows]), dtype=torch.float32, device=device)
    return dict(img=torch.stack(frames)[None].to(device), img_metas=[dict(enumerate(metas))],
                ego_fut_trajs=tensor("gt_ego_fut_trajs")[None, :, None],
                ego_fut_masks=tensor("gt_ego_fut_masks")[None, :, None, None],
                ego_fut_cmd=tensor("gt_ego_fut_cmd")[None, :, None, None])


def predict(model, data, index, device):
    frames, metas, _ = data.window(index, 1, training=False)
    # Explicit causal windows avoid state crossing rank/scene boundaries. No
    # future RGB/trajectory is loaded for prediction.
    previous = None
    for frame, meta in zip(frames, metas):
        features = model.extract_feat(img=frame[None].to(device), img_metas=[meta])
        command = meta["ego_fut_cmd"].to(device)[None]
        out = model.pts_bbox_head(features, [meta], prev_bev=previous, cmd=command)
        previous = out["bev_embed"]
    mode = int(data.rows[index]["gt_ego_fut_cmd"].argmax())
    return out["ego_fut_preds"][0, mode].cumsum(0).detach().cpu()
