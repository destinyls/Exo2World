"""BEVHeight-specific loss normalization with one device-side collective."""

import torch
import torch.distributed as dist


def grouped_height_loss(head, targets, predictions):
    """Keep the native objective, combining its per-task scalar count reductions."""
    from mmdet3d.models.utils import clip_sigmoid

    heatmaps, boxes, indices, masks = targets
    counts = torch.stack([
        torch.stack((heatmap.eq(1).float().sum(), mask.float().sum()))
        for heatmap, mask in zip(heatmaps, masks)
    ])
    if dist.is_available() and dist.is_initialized():
        # Match native reduce_mean: divide before SUM, including fractional counts.
        counts.div_(dist.get_world_size())
        dist.all_reduce(counts)
    total = 0
    for task, prediction in enumerate(predictions):
        value = prediction[0]
        classification = head.loss_cls(clip_sigmoid(value["heatmap"]), heatmaps[task],
                                       avg_factor=counts[task, 0].clamp_min(1))
        regression = torch.cat([value[key] for key in ("reg", "height", "dim", "rot", "vel")], dim=1)
        regression = regression.permute(0, 2, 3, 1).contiguous()
        regression = head._gather_feat(regression.view(regression.size(0), -1, regression.size(3)), indices[task])
        weights = masks[task].unsqueeze(2).expand_as(boxes[task]).float()
        weights = weights * (~torch.isnan(boxes[task])).float()
        weights = weights * weights.new_tensor(head.train_cfg["code_weights"])
        regression = head.loss_bbox(regression, boxes[task], weights,
                                    avg_factor=counts[task, 1].clamp_min(1e-4))
        total = total + regression
        total = total + classification
    return total
