"""Official BEVDepth R50/CenterHead with the project's four-camera geometry.

Configuration and depth objective adapted from Megvii BEVDepth base_exp.py
(MIT). No Lightning dependency is needed by the step-budget runner.
"""

import logging
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).parent / "upstream"))

TASKS = [
    ["car"],
    ["truck", "construction_vehicle"],
    ["bus", "trailer"],
    ["barrier"],
    ["motorcycle", "bicycle"],
    ["pedestrian", "traffic_cone"],
]
TARGET_CONFIG = dict(
    point_cloud_range=[-51.2, -51.2, -5.0, 51.2, 51.2, 3.0],
    grid_size=[512, 512, 1],
    voxel_size=[0.2, 0.2, 8],
    out_size_factor=4,
    dense_reg=1,
    gaussian_overlap=0.1,
    max_objs=500,
    min_radius=2,
    code_weights=[1.0] * 8 + [0.5, 0.5],
)


def build_model(pretrained=None, num_frames=1, geometry=None):
    from bevdepth.models.base_bev_depth import BaseBEVDepth

    if type(num_frames) is not int or num_frames < 1:
        raise ValueError("num_frames must be a positive integer")
    backbone = dict(
        x_bound=[-51.2, 51.2, 0.8],
        y_bound=[-51.2, 51.2, 0.8],
        z_bound=[-5, 3, 8],
        d_bound=[2.0, 58.0, 0.5],
        final_dim=geometry.pad_wh[::-1] if geometry is not None else (448, 800),
        downsample_factor=16,
        output_channels=80,
        img_backbone_conf=dict(
            type="ResNet", depth=50, frozen_stages=0, out_indices=[0, 1, 2, 3], norm_eval=False, init_cfg=None
        ),
        img_neck_conf=dict(
            type="SECONDFPN",
            in_channels=[256, 512, 1024, 2048],
            upsample_strides=[0.25, 0.5, 1, 2],
            out_channels=[128] * 4,
        ),
        depth_net_conf=dict(in_channels=512, mid_channels=512),
    )
    pc = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]
    head = dict(
        bev_backbone_conf=dict(
            type="ResNet",
            in_channels=80 * num_frames,
            depth=18,
            num_stages=3,
            strides=(1, 2, 2),
            dilations=(1, 1, 1),
            out_indices=[0, 1, 2],
            norm_eval=False,
            base_channels=160,
        ),
        bev_neck_conf=dict(
            type="SECONDFPN", in_channels=[80 * num_frames, 160, 320, 640],
            upsample_strides=[1, 2, 4, 8], out_channels=[64] * 4
        ),
        tasks=[dict(num_class=len(t), class_names=t) for t in TASKS],
        common_heads=dict(reg=(2, 2), height=(1, 2), dim=(3, 2), rot=(2, 2), vel=(2, 2)),
        bbox_coder=dict(
            type="CenterPointBBoxCoder",
            post_center_range=[-61.2, -61.2, -10.0, 61.2, 61.2, 10.0],
            max_num=500,
            score_threshold=0.1,
            out_size_factor=4,
            voxel_size=[0.2, 0.2, 8],
            pc_range=pc,
            code_size=9,
        ),
        train_cfg=TARGET_CONFIG.copy(),
        test_cfg=dict(
            post_center_limit_range=[-61.2, -61.2, -10.0, 61.2, 61.2, 10.0],
            max_per_img=500,
            max_pool_nms=False,
            min_radius=[4, 12, 10, 1, 0.85, 0.175],
            score_threshold=0.1,
            out_size_factor=4,
            voxel_size=[0.2, 0.2, 8],
            nms_type="circle",
            pre_max_size=1000,
            post_max_size=83,
            nms_thr=0.2,
        ),
        in_channels=256,
        loss_cls=dict(type="GaussianFocalLoss", reduction="mean"),
        loss_bbox=dict(type="L1Loss", reduction="mean", loss_weight=0.25),
        gaussian_overlap=0.1,
        min_radius=2,
    )
    logging.getLogger("mmcv").setLevel(logging.WARNING)
    model = BaseBEVDepth(backbone, head, is_train_depth=True)
    # MMDetection3D rc6 defers SeparateHead initialization to init_weights.
    # The standalone runner has no MMCV runner to invoke it.
    for task in model.head.task_heads:
        task.init_weights()
        torch.testing.assert_close(task.heatmap[-1].bias, torch.full_like(task.heatmap[-1].bias, -2.19))
    if pretrained:
        state = torch.load(pretrained, map_location="cpu", weights_only=True)
        state = state.get("state_dict", state)
        missing, unexpected = model.backbone.img_backbone.load_state_dict(state, strict=False)
        if missing or set(unexpected) - {"fc.weight", "fc.bias"}:
            raise RuntimeError(f"Backbone initialization mismatch: {missing}, {unexpected}")
    return model


def depth_loss(labels, predictions):
    b, n, h, w = labels.shape
    labels = labels.reshape(b * n, h // 16, 16, w // 16, 16, 1)
    labels = labels.permute(0, 1, 3, 5, 2, 4).reshape(-1, 256)
    labels = torch.where(labels == 0, torch.full_like(labels, 1e5), labels).min(dim=-1).values
    labels = (labels - 1.5) / 0.5
    labels = torch.where((labels >= 0) & (labels < 113), labels, torch.zeros_like(labels))
    target = F.one_hot(labels.long(), num_classes=113)[:, 1:].float()
    mask = target.max(dim=1).values > 0
    pred = predictions.permute(0, 2, 3, 1).reshape(-1, 112).float()
    return 3.0 * F.binary_cross_entropy(pred[mask], target[mask], reduction="sum") / mask.sum().clamp_min(1), int(
        mask.sum()
    )
