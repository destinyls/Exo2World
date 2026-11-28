"""Portable reference operators for the HCU adaptation and CPU validation."""

import torch
import torch.nn.functional as functional


def deformable_aggregation_reference(
    features: torch.Tensor,
    spatial_shape: torch.Tensor,
    scale_start_index: torch.Tensor,
    sampling_location: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Match the native kernel's bilinear samples and strict (0, 1) mask."""
    dtype = torch.float64 if features.dtype == torch.float64 else torch.float32
    features = features.to(dtype)
    sampling_location = sampling_location.to(dtype)
    weights = weights.to(dtype)
    batch, _, channels = features.shape
    anchors, points = sampling_location.shape[1:3]
    groups = weights.shape[-1]
    if channels % groups:
        raise ValueError("Feature channels must be divisible by attention groups")
    shapes = spatial_shape.cpu().tolist()
    starts = scale_start_index.cpu().tolist()
    result = features.new_zeros(batch, anchors, groups, channels // groups)
    for camera, levels in enumerate(shapes):
        location = sampling_location[:, :, :, camera]
        valid = ((location > 0) & (location < 1)).all(dim=-1)
        grid = 2 * location - 1
        for level, (height, width) in enumerate(levels):
            start = starts[camera][level]
            feature = features[:, start:start + height * width]
            feature = feature.reshape(batch, height, width, channels).permute(0, 3, 1, 2)
            sampled = functional.grid_sample(
                feature, grid, mode="bilinear", padding_mode="zeros", align_corners=False
            ).permute(0, 2, 3, 1)
            sampled = sampled * valid[..., None]
            sampled = sampled.reshape(batch, anchors, points, groups, channels // groups)
            result = result + (sampled * weights[:, :, :, camera, level, :, None]).sum(dim=2)
    return result.flatten(-2)


def scaled_attention_reference(
    query: torch.Tensor,
    key_value: torch.Tensor,
    key_padding_mask: torch.Tensor | None = None,
    causal: bool = False,
    dropout: float = 0.0,
    scale: float | None = None,
) -> torch.Tensor:
    """Use PyTorch math SDPA; True padding-mask entries denote valid keys."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    key, value = key_value.unbind(dim=2)
    mask = None if key_padding_mask is None else key_padding_mask[:, None, None, :].bool()
    if causal and mask is not None:
        causal_mask = torch.ones(query.shape[1], key.shape[1], device=query.device, dtype=torch.bool).tril()
        mask = mask & causal_mask
        causal = False
    with sdpa_kernel(SDPBackend.MATH):
        output = functional.scaled_dot_product_attention(
            query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2),
            attn_mask=mask, dropout_p=dropout, is_causal=causal, scale=scale,
        )
    return output.transpose(1, 2).contiguous()
