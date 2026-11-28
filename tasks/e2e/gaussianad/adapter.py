"""Native four-camera GaussianAD map-free qualification, with real OCC labels."""
import os

import numpy as np
import torch
from bootstrap import register
from e2e_common.fourcam import pose
from map_free import configure
from targets import OccupancyTargets, centers
from torch import nn

TRAIN_FRAME_OFFSETS = (-3, -2, -1, 0)

CLASSES = ('car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
           'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone')


class GaussianMapFree(nn.Module):
    def __init__(self, cfg, loss_registry):
        super().__init__()
        from mmseg.models import build_segmentor
        self.native = build_segmentor(cfg.model)
        self.native.init_weights()
        self.objectives = nn.ModuleDict({item['type']: loss_registry.build(item) for item in cfg.loss.loss_cfgs})
        self.conversion = dict(cfg.loss_input_convertion)

    def forward(self, img, metas, return_loss=True):
        results = dict(imgs=img, metas=metas, points=None)
        if return_loss:
            results['gt_boxes'] = metas['gt_boxes']
        for name in ('extract_img_feat', 'lifter', 'encoder', 'temporal_encoder'):
            results.update(getattr(self.native, name)(**results))
        results.update(self.native.decoder(results))
        results.update(self.native.planner_head(results))
        if not return_loss:
            return results['ego_fut_preds']
        results.update(self.native.head(**results))
        inputs = {target: results.get(source, metas.get(source)) for target, source in self.conversion.items()}
        return {'loss_' + name: objective(inputs) for name, objective in self.objectives.items()}


def build_model():
    from mmengine.config import Config
    loss_registry = register()
    cfg = configure(Config.fromfile('config/nuscenes_gs25600.py', lazy_import=False))
    cfg.load_from = None
    cfg.model.img_backbone.pop('pretrained', None)
    cfg.model.encoder.deformable_model.num_cams = 4
    cfg.model.encoder.spconv_layer.spatial_shape = [120, 120, 8]
    return GaussianMapFree(cfg, loss_registry), cfg.optimizer


def build_optimizer(model, config):
    from mmengine.optim import DefaultOptimWrapperConstructor
    config = dict(config)
    paramwise = dict(config.pop('paramwise_cfg'))
    # Wrapper adds "native." before the original backbone names; custom-key
    # matching is substring based and preserves the native 0.1 backbone LR.
    return DefaultOptimWrapperConstructor(config, paramwise)(model).optimizer


def load_imagenet(model, weights):
    """Initialize R101, allowing new offsets and legacy BN counter defaults."""
    backbone = model.native.img_backbone
    weights = {name:value for name,value in weights.items() if not name.startswith('fc.')}
    expected = backbone.state_dict()
    missing = set(expected) - set(weights)
    unexpected = set(weights) - set(expected)
    if unexpected or any('.conv_offset.' not in name and not name.endswith('.num_batches_tracked')
                         for name in missing):
        raise ValueError(f'Unexpected ImageNet R101 keys: missing={missing}, unexpected={unexpected}')
    for name in missing:
        if torch.count_nonzero(expected[name]):
            raise ValueError('New offsets and legacy BN counters must retain zero initialization')
    backbone.load_state_dict(weights, strict=False)


def eligible(data, index):
    return all(data.neighbor(index, step) is not None for step in range(1, 7))


def inputs(data, index, device, training):
    frames, metadata, indices = data.window(index, 3, training=False)
    frames, metadata, indices = frames[::-1], metadata[::-1], indices[::-1]
    row = data.rows[index]
    metas = dict(
        projection_mat=torch.as_tensor(np.asarray([m['lidar2img'] for m in metadata]),
                                       dtype=torch.float32, device=device),
        image_wh=torch.tensor(data.image_wh, dtype=torch.float32, device=device).expand(len(frames), 4, 2),
        lidar2global=[np.asarray([pose(data.rows[i]) for i in indices])],
        ego_fut_cmd=torch.as_tensor(row['gt_ego_fut_cmd'], dtype=torch.float32, device=device).reshape(1, 3))
    if training:
        keep = np.asarray(row['valid_flag'], dtype=bool)
        names = np.asarray(row['gt_names'])[keep]
        if not set(names).issubset(CLASSES):
            raise ValueError('Unmapped detection class')
        boxes = np.asarray(row['gt_boxes'], dtype=np.float32)[keep]
        velocity = np.nan_to_num(np.asarray(row['gt_velocity'], dtype=np.float32)[keep])
        labels = np.asarray([CLASSES.index(name) + 1 for name in names], dtype=np.float32)[:, None]
        detection = np.concatenate([boxes, velocity, labels], axis=-1)
        if detection.shape[-1] != 10 or not np.isfinite(detection).all():
            raise ValueError('Invalid native detection target')
        # Native VoxelNeXt target assigner supports zero-padded empty scenes.
        if not len(detection):
            detection = np.zeros((1, 10), dtype=np.float32)
        targets = OccupancyTargets(data, os.environ.get('GAUSSIANAD_TARGET_CACHE',
                                  '/experiment/cache/gaussianad-targets'))
        occ = torch.as_tensor(targets.target(index).astype(np.int64), device=device)[None]
        metas.update(gt_boxes=torch.as_tensor(detection, device=device)[None],
                     occ_label=occ, occ_cam_mask=occ != 255,
                     occ_xyz=torch.as_tensor(centers(), dtype=torch.float32, device=device)[None],
                     flow_info=[targets.future(index)],
                     ego_fut_trajs=torch.as_tensor(row['gt_ego_fut_trajs'], dtype=torch.float32, device=device)[None, None],
                     ego_fut_masks=torch.as_tensor(row['gt_ego_fut_masks'], dtype=torch.float32, device=device)[None, None])
    return dict(img=torch.stack(frames)[None].to(device), metas=metas)


def train_inputs(data, index, device):
    return inputs(data, index, device, True)


def predict(model, data, index, device):
    sample = inputs(data, index, device, False)
    output = model(return_loss=False, **sample)
    command = int(sample['metas']['ego_fut_cmd'].argmax(-1).item())
    return output[0, command].cumsum(0).cpu()
