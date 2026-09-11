import torch
import torch.nn as nn
import torch.utils.checkpoint


def _num_groups(channels, max_groups=32):
    for groups in (32, 16, 8, 4, 2, 1):
        if groups <= max_groups and channels % groups == 0:
            return groups
    return 1


class OccResBlock3D(nn.Module):
    def __init__(self, channels):
        super().__init__()
        groups = _num_groups(channels)
        self.norm1 = nn.GroupNorm(groups, channels)
        self.act = nn.SiLU()
        self.conv1 = nn.Conv3d(channels, channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv3d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x):
        residual = x
        x = self.conv1(self.act(self.norm1(x)))
        x = self.conv2(self.act(self.norm2(x)))
        return x + residual


class OccSideAdapter(nn.Module):
    """Lightweight OCC condition branch with zero-initialized per-layer outputs."""

    def __init__(
        self,
        in_channels=16,
        dim=1536,
        width=320,
        num_blocks=4,
        patch_size=(1, 2, 2),
        layers=None,
        checkpoint_blocks=False,
    ):
        super().__init__()
        layers = tuple(layers or ())
        if not layers:
            raise ValueError("OccSideAdapter requires at least one target layer.")

        self.layers = layers
        self.checkpoint_blocks = checkpoint_blocks
        self.input_norm = nn.GroupNorm(_num_groups(in_channels, max_groups=16), in_channels)
        self.input_proj = nn.Conv3d(in_channels, width, kernel_size=3, padding=1)
        self.blocks = nn.Sequential(*[OccResBlock3D(width) for _ in range(num_blocks)])
        self.patch_proj = nn.Conv3d(width, dim, kernel_size=patch_size, stride=patch_size)
        self.output_projs = nn.ModuleDict({str(layer): nn.Linear(dim, dim) for layer in layers})
        self.reset_zero_parameters()

    def reset_zero_parameters(self):
        for proj in self.output_projs.values():
            nn.init.zeros_(proj.weight)
            nn.init.zeros_(proj.bias)

    def forward(self, occ_latents):
        x = self.input_proj(self.input_norm(occ_latents))
        if self.training and self.checkpoint_blocks and torch.is_grad_enabled():
            for block in self.blocks:
                x = torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)
        else:
            x = self.blocks(x)
        return self.patch_proj(x).flatten(2).transpose(1, 2)

    def project_layer(self, tokens, layer):
        return self.output_projs[str(layer)](tokens)
