"""Explicit height-bin supervision, independent of native accelerator imports."""

import torch


def height_loss(view, labels, depth, valid, predictions):
    """Nearest visible point per feature cell; zero height remains a valid label.

    Native height bins are [low, high) with H logits. Unlike upstream's
    one_hot(H+1)[:,1:] encoding, bin zero is not discarded or shifted.
    """
    batch, cameras, height, width = labels.shape
    down = view.downsample

    def patches(value):
        return value.reshape(batch * cameras, height // down, down, width // down, down).permute(
            0, 1, 3, 2, 4).reshape(-1, down * down)

    depths, masks, heights = patches(depth), patches(valid), patches(labels)
    distance = torch.where(masks, depths, torch.full_like(depths, float("inf")))
    chosen = distance.argmin(-1, keepdim=True)
    heights = heights.gather(1, chosen).squeeze(1)
    low, high, bins = view.grid_config["height"]
    indices = torch.floor((heights - low) * bins / (high - low)).long()
    selected = masks.any(-1) & (indices >= 0) & (indices < bins)
    logits = predictions.permute(0, 2, 3, 1).reshape(-1, bins).float()
    target = torch.nn.functional.one_hot(indices[selected], num_classes=bins).float()
    loss = torch.nn.functional.binary_cross_entropy(logits[selected], target, reduction="sum")
    return view.loss_depth_weight * loss / selected.sum().clamp_min(1)
