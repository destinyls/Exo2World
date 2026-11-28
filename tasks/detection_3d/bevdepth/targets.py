"""Use the upstream target method on CPU, without constructing model weights."""

from types import SimpleNamespace

import torch

if __package__:
    from .model import TARGET_CONFIG, TASKS
else:
    from model import TARGET_CONFIG, TASKS


def prepare_targets(boxes, labels):
    from bevdepth.layers.heads.bev_depth_head import BEVDepthHead

    # get_targets_single reads only these attributes, not any learned module.
    head = SimpleNamespace(train_cfg=TARGET_CONFIG, class_names=TASKS, task_heads=[None] * len(TASKS), norm_bbox=True)
    samples = [BEVDepthHead.get_targets_single(head, b, lab) for b, lab in zip(boxes, labels)]
    return tuple([torch.stack([sample[k][task] for sample in samples]) for task in range(len(TASKS))] for k in range(4))
