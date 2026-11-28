"""Opt-in prediction-preserving FP32 dimension underflow repair."""

import torch

REPAIR = dict(version="positive-dimension-underflow-v1", zero_floor="fp32_tiny",
              keep_all_predictions=True, training_changed=False)


def positive_dimensions(dim):
    """Keep every representable positive size; fail on nonfinite/negative sizes."""
    if dim.dtype != torch.float32:
        raise ValueError("Dimension repair requires the qualified FP32 decoder")
    if not torch.isfinite(dim).all() or (dim < 0).any():
        raise ValueError("Nonfinite or negative decoded BEVDepth dimensions")
    return torch.where(dim == 0, torch.full_like(dim, torch.finfo(dim.dtype).tiny), dim)


class PositiveDimensionCoder:
    def __init__(self, original):
        self.original = original

    def __getattr__(self, name):
        return getattr(self.original, name)

    def decode(self, heat, rot_sine, rot_cosine, height, dim, *args, **kwargs):
        results = self.original.decode(heat, rot_sine, rot_cosine, height, dim, *args, **kwargs)
        # Unselected dense cells may overflow; validate selected candidates only.
        for result in results:
            boxes = result["bboxes"].clone()
            boxes[:, 3:6] = positive_dimensions(boxes[:, 3:6])
            result["bboxes"] = boxes
        return results


def apply_repair(model):
    if not model.head.norm_bbox or isinstance(model.head.bbox_coder, PositiveDimensionCoder):
        raise ValueError("Repair requires an unmodified exponential dimension decoder")
    model.head.bbox_coder = PositiveDimensionCoder(model.head.bbox_coder)
