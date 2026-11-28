"""Opt-in logit-space form of BEVDepth's one-hot binary depth objective."""

import torch
from torch.nn import functional as F


def softmax_binary_cross_entropy(logits, target_indices):
    """Unreduced one-hot BCE, avoiding rounded probabilities equal to zero/one.

    All nonmax classes have probability <= 0.5. Compute the max-class negative
    term separately as softplus(max_logit - logsumexp(other_logits)).
    """
    if logits.ndim != 2 or logits.shape[1] < 2 or target_indices.shape != logits.shape[:1]:
        raise ValueError("Expected N x C logits and N target indices")
    peak, index = logits.max(dim=1)
    peak_mask = F.one_hot(index, logits.shape[1]).bool()
    log_total = logits.logsumexp(dim=1)
    log_others = logits.masked_fill(peak_mask, -torch.inf).logsumexp(dim=1)
    log_prob = logits - log_total[:, None]
    nonpeak = -torch.log1p(-log_prob.masked_fill(peak_mask, -torch.inf).exp())
    positive = log_total - logits.gather(1, target_indices[:, None]).squeeze(1)
    negative = (nonpeak.sum(dim=1)
                - nonpeak.gather(1, target_indices[:, None]).squeeze(1)
                + F.softplus(peak - log_others) * (target_indices != index))
    return positive + negative


def depth_loss_from_logits(labels, logits):
    """Same 112 depth bins, valid cells, averaging and weight 3 as depth_loss."""
    b, n, h, w = labels.shape
    if logits.shape != (b * n, 112, h // 16, w // 16):
        raise ValueError("Depth logit shape does not match label downsampling")
    cells = labels.reshape(b * n, h // 16, 16, w // 16, 16, 1)
    cells = cells.permute(0, 1, 3, 5, 2, 4).reshape(-1, 256)
    nearest = torch.where(cells == 0, torch.full_like(cells, 1e5), cells).min(dim=-1).values
    bins = (nearest - 1.5) / .5
    bins = torch.where((bins >= 0) & (bins < 113), bins, torch.zeros_like(bins)).long()
    valid = bins > 0
    flat = logits.permute(0, 2, 3, 1).reshape(-1, 112).float()
    count = int(valid.sum())
    losses = softmax_binary_cross_entropy(flat[valid], bins[valid] - 1)
    return 3. * losses.sum() / max(count, 1), count


class CurrentDepthLogits:
    """Capture current-sweep logits without changing the upstream forward API."""

    def __init__(self, model):
        self.value = None
        self.handle = model.backbone.depth_net.register_forward_hook(self._capture)

    def _capture(self, module, args, output):
        if torch.is_grad_enabled():
            if self.value is not None:
                raise RuntimeError("More than one gradient-enabled depth sweep")
            self.value = output[:, :112]

    def before_forward(self):
        if self.value is not None:
            raise RuntimeError("Unconsumed logits from the previous update")

    def depth_loss(self, labels, probabilities):
        logits, self.value = self.value, None
        if logits is None or logits.shape != probabilities.shape:
            raise RuntimeError("Current depth logits were not captured")
        return depth_loss_from_logits(labels, logits)

    def close(self):
        self.handle.remove()
        self.value = None
