"""GenAD map-free variant, not the original map-supervised benchmark."""
import numpy as np
import torch
from map_free import install_loss
from mmcv import Config

TRAIN_FRAME_OFFSETS = (-2, -1, 0)

CLASSES = ['car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
           'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone']


def build_model():
    from bootstrap import register
    register()
    from mmdet3d.models import build_model as build
    cfg = Config.fromfile("projects/configs/GenAD/GenAD_config.py")
    cfg.model.pretrained = None
    head = cfg.model.pts_bbox_head
    head.transformer.num_cams = 4
    head.transformer.encoder.transformerlayers.attn_cfgs[1].num_cams = 4
    head.transformer.map_decoder = None
    head.motion_map_decoder = None
    head.ego_map_decoder = None
    model = build(cfg.model)
    model.init_weights()
    install_loss(model.pts_bbox_head)
    model.pts_bbox_head.epoch = 0
    return model, cfg.optimizer


def eligible(data, index):
    return True


def train_inputs(data, index, device):
    from mmdet3d.core.bbox import LiDARInstance3DBoxes
    frames, metas, _ = data.window(index, 2, training=True)
    row = data.rows[index]
    keep = np.asarray(row['valid_flag']).astype(bool) & np.isin(row['gt_names'], CLASSES)
    boxes = np.concatenate([row['gt_boxes'][keep], row['gt_velocity'][keep]], axis=-1).astype(np.float32)
    boxes = LiDARInstance3DBoxes(torch.as_tensor(boxes, device=device), box_dim=9, origin=(.5, .5, .5))
    from e2e_common.fourcam import agent_future
    attributes = agent_future(row, keep, steps=6)
    def to(key):
        return torch.as_tensor(row[key], dtype=torch.float32, device=device)
    return dict(img=torch.stack(frames)[None].to(device), img_metas=[dict(enumerate(metas))],
                gt_bboxes_3d=[boxes], gt_labels_3d=[torch.tensor([CLASSES.index(n) for n in row['gt_names'][keep]], dtype=torch.long, device=device)],
                gt_attr_labels=[torch.as_tensor(attributes, dtype=torch.float32, device=device)],
                ego_fut_trajs=to('gt_ego_fut_trajs')[None, None],
                ego_fut_masks=to('gt_ego_fut_masks')[None, None, None],
                ego_fut_cmd=to('gt_ego_fut_cmd')[None, None, None],
                ego_lcf_feat=torch.zeros(1, 1, 9, device=device))


def predict(model, data, index, device):
    frames, metas, _ = data.window(index, 2, training=False)
    previous = None
    for frame, meta in zip(frames, metas):
        features = model.extract_feat(img=frame[None].to(device), img_metas=[meta])
        out = model.pts_bbox_head(features, [meta], prev_bev=previous,
                                  ego_lcf_feat=torch.zeros(1, 1, 9, device=device))
        previous = out['bev_embed']
    mode = int(data.rows[index]['gt_ego_fut_cmd'].argmax())
    return out['ego_fut_preds'][0, mode].cumsum(0).detach().cpu()
