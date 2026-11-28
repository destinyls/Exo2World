"""Native LAW waypoint/world-model objectives, four-camera qualification."""
import torch
from mmcv import Config

TRAIN_FRAME_OFFSETS = (-3, -2, -1, 0)


def build_model(backbone=None):
    from bootstrap import register
    register()
    from mmdet3d.models import build_model as build
    cfg = Config.fromfile("projects/configs/law/default.py")
    cfg.model.img_backbone.pretrained = str(backbone) if backbone else None
    cfg.model.img_backbone.pretrained2d = backbone is not None
    cfg.model.pts_bbox_head.num_views = 4
    model = build(cfg.model)
    model.init_weights()
    return model, cfg.optimizer


def eligible(data, index):
    return True


def train_inputs(data, index, device):
    frames, metas, _ = data.window(index, 3, training=True)
    row = data.rows[index]
    def to(key):
        return torch.as_tensor(row[key], dtype=torch.float32, device=device)
    return dict(img=torch.stack(frames)[None].to(device), img_metas=[dict(enumerate(metas))],
                ego_fut_trajs=to("gt_ego_fut_trajs")[None, None],
                ego_fut_masks=to("gt_ego_fut_masks")[None, None],
                ego_fut_cmd=to("gt_ego_fut_cmd")[None, None, None],
                ego_his_trajs=torch.zeros(1, 2, 2, device=device),
                ego_lcf_feat=torch.zeros(1, 9, device=device))


def predict(model, data, index, device):
    frames, metas, _ = data.window(index, 3, training=False)
    model.pts_bbox_head.prev_view_feat = None
    for frame, meta in zip(frames, metas):
        features = model.extract_feat(img=frame[None].to(device), img_metas=[meta])[0]
        out, _, _ = model.pts_bbox_head(features, [meta], is_test=True)
    return out[0].cumsum(0).detach().cpu()
