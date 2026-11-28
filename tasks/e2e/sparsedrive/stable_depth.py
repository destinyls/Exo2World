"""Stable derivative for exponential depth followed by bounded supervision."""
import torch


class _DepthExp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        result = value.exp()
        ctx.save_for_backward(result, torch.isfinite(value))
        return result

    @staticmethod
    def backward(ctx, grad_output):
        result, finite_input = ctx.saved_tensors
        # Clipped finite logits have zero derivative even when exp overflows.
        # Keep active overflow and non-finite inputs visible to the stop guard.
        masked_overflow = finite_input & torch.isinf(result) & (grad_output == 0)
        safe_result = torch.where(masked_overflow, torch.zeros_like(result), result)
        return grad_output * safe_result


def depth_exp(value):
    """Keep exp forward exact, without 0 * inf in masked depth gradients."""
    return _DepthExp.apply(value)


def patch_depth_source(source):
    """Apply only to the pinned SparseDrive depth implementation."""
    original = '            depth = self.depth_layers[i](feat.flatten(end_dim=1).float()).exp()'
    replacement = (
        '            logits = self.depth_layers[i](feat.flatten(end_dim=1).float())\n'
        '            depth = depth_exp(logits) if self.training else logits.exp()'
    )
    if source.count(original) != 1:
        raise ValueError('Unexpected SparseDrive depth source; refusing an unverified patch')
    return source.replace('import torch\n', 'import torch\nfrom stable_depth import depth_exp\n', 1).replace(
        original, replacement, 1
    )
