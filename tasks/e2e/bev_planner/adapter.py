"""Native BEV-Planner baseline, without map supervision or ego-status shortcut."""
import numpy as np
import torch
from mmcv import Config

TRAIN_FRAME_OFFSETS = (0,)


def build_model():
    from bootstrap import register
    register()
    from mmdet3d.models import build_model as build
    cfg = Config.fromfile('configs/bev_next/bev_planner.py')
    cfg.model.pretrained = None
    cfg.model.img_backbone.init_cfg = None
    from e2e_common.image_protocol import NATIVE, runtime_protocol
    if runtime_protocol() == NATIVE:
        cfg.model.forward_projection.input_size = (704, 1280)
    if cfg.model.do_history or cfg.model.planner_head.get('with_ego_status', False):
        raise ValueError('Expected the native non-history, no-ego-status baseline')
    model = build(cfg.model)
    model.init_weights()
    return model, cfg.optimizer


def eligible(data, index):
    return True


def inputs(data, index, device):
    from e2e_common.fourcam import image_geometry, pose
    image, meta = data.frame(index, training=False)
    row = data.rows[index]
    cameras = list(row['cams'].values())
    _, _, affine = image_geometry(data.image_protocol)
    def tensor(value):
        return torch.as_tensor(np.asarray(value), dtype=torch.float32, device=device)
    post_rot = np.eye(3) * affine[0, 0]
    post_rot[2, 2] = 1
    post_tran = [0, affine[1, 2], 0]
    img_inputs = [image[None].to(device),
        tensor([c['sensor2lidar_rotation'] for c in cameras])[None],
        tensor([c['sensor2lidar_translation'] for c in cameras])[None],
        tensor([c['cam_intrinsic'] for c in cameras])[None],
        tensor(np.tile(post_rot, (4, 1, 1)))[None],
        tensor(np.tile(post_tran, (4, 1)))[None], tensor(np.eye(3))[None]]
    current_pose = tensor(pose(row))
    meta.update(sequence_group_idx=0, start_of_sequence=True,
                curr_to_prev_ego_rt=torch.eye(4, device=device),
                ego_pose=current_pose, ego_pose_inv=torch.linalg.inv(current_pose))
    return dict(img_inputs=img_inputs, img_metas=[meta],
                gt_ego_lcf_feat=[torch.zeros(9, device=device)],
                gt_ego_fut_cmd=[tensor(row['gt_ego_fut_cmd'])],
                gt_ego_his_trajs=None)


def train_inputs(data, index, device):
    result = inputs(data, index, device)
    row = data.rows[index]
    result.update(gt_ego_fut_trajs=[torch.as_tensor(row['gt_ego_fut_trajs'], device=device).cumsum(0)],
                  gt_ego_fut_masks=[torch.as_tensor(row['gt_ego_fut_masks'], device=device)])
    return result


def predict(model, data, index, device):
    sample = inputs(data, index, device)
    features = model.extract_feat(None, img=sample['img_inputs'], img_metas=sample['img_metas'])
    out = model.planner_head(features, sample['gt_ego_lcf_feat'], sample['gt_ego_fut_cmd'],
                             img_metas=sample['img_metas'])
    mode = int(data.rows[index]['gt_ego_fut_cmd'].argmax())
    return out['ego_fut_preds'][0, mode].cumsum(0).detach().cpu()
