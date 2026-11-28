"""Preserve the legacy zero-layer Transformer encoder on recent PyTorch."""

from torch import nn


class EmptyTransformerEncoder(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.layers = nn.ModuleList()
        self.norm = nn.LayerNorm(d_model)

    def forward(self, src, mask=None, src_key_padding_mask=None, is_causal=None):
        return self.norm(src)
