# Modified from https://github.com/Wan-Video/Wan2.1/blob/main/wan/modules/model.py
# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import pdb
import glob
import json
import math
import os
import types
from einops import rearrange
import warnings
from typing import Any, Dict, Optional, Union

import numpy as np
import torch
import torch.cuda.amp as amp
import torch.nn as nn
import torch.nn.functional as F
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.loaders.single_file_model import FromOriginalModelMixin
from diffusers.models.modeling_utils import ModelMixin
from diffusers.utils import is_torch_version, logging
from torch import nn

from ..dist import (get_sequence_parallel_rank,
                    get_sequence_parallel_world_size, get_sp_group,
                    usp_attn_forward, xFuserLongContextAttention)
from ..utils import cfg_skip
from .attention_utils import attention
from .cache_utils import TeaCache
from .wan_camera_adapter import SimpleAdapter
from .wan_occ_adapter import OccSideAdapter


def sinusoidal_embedding_1d(dim, position):
    # preprocess
    assert dim % 2 == 0
    half = dim // 2
    position = position.type(torch.float64)

    # calculation
    sinusoid = torch.outer(position, torch.pow(10000, -torch.arange(half).to(position).div(half)))
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x


@amp.autocast(enabled=False)
def rope_params(max_seq_len, dim, theta=10000):
    assert dim % 2 == 0
    # #pdb.set_trace()

    freqs = torch.outer(
        torch.arange(max_seq_len),
        1.0 / torch.pow(theta, torch.arange(0, dim, 2).to(torch.float64).div(dim))
        )
    
    freqs = torch.polar(torch.ones_like(freqs), freqs)

    return freqs


# modified from https://github.com/thu-ml/RIFLEx/blob/main/riflex_utils.py
@amp.autocast(enabled=False)
def get_1d_rotary_pos_embed_riflex(
    pos: Union[np.ndarray, int],
    dim: int,
    theta: float = 10000.0,
    use_real=False,
    k: Optional[int] = None,
    L_test: Optional[int] = None,
    L_test_scale: Optional[int] = None,
):
    """
    RIFLEx: Precompute the frequency tensor for complex exponentials (cis) with given dimensions.

    This function calculates a frequency tensor with complex exponentials using the given dimension 'dim' and the end
    index 'end'. The 'theta' parameter scales the frequencies. The returned tensor contains complex values in complex64
    data type.

    Args:
        dim (`int`): Dimension of the frequency tensor.
        pos (`np.ndarray` or `int`): Position indices for the frequency tensor. [S] or scalar
        theta (`float`, *optional*, defaults to 10000.0):
            Scaling factor for frequency computation. Defaults to 10000.0.
        use_real (`bool`, *optional*):
            If True, return real part and imaginary part separately. Otherwise, return complex numbers.
        k (`int`, *optional*, defaults to None): the index for the intrinsic frequency in RoPE
        L_test (`int`, *optional*, defaults to None): the number of frames for inference
    Returns:
        `torch.Tensor`: Precomputed frequency tensor with complex exponentials. [S, D/2]
    """
    assert dim % 2 == 0

    if isinstance(pos, int):
        pos = torch.arange(pos)
    if isinstance(pos, np.ndarray):
        pos = torch.from_numpy(pos)  # type: ignore  # [S]

    freqs = 1.0 / torch.pow(theta,
        torch.arange(0, dim, 2).to(torch.float64).div(dim))

    # === Riflex modification start ===
    # Reduce the intrinsic frequency to stay within a single period after extrapolation (see Eq. (8)).
    # Empirical observations show that a few videos may exhibit repetition in the tail frames.
    # To be conservative, we multiply by 0.9 to keep the extrapolated length below 90% of a single period.
    if k is not None:
        freqs[k-1] = 0.9 * 2 * torch.pi / L_test
    # === Riflex modification end ===
    if L_test_scale is not None:
        freqs[k-1] = freqs[k-1] / L_test_scale

    freqs = torch.outer(pos, freqs)  # type: ignore   # [S, D/2]
    if use_real:
        freqs_cos = freqs.cos().repeat_interleave(2, dim=1).float()  # [S, D]
        freqs_sin = freqs.sin().repeat_interleave(2, dim=1).float()  # [S, D]
        return freqs_cos, freqs_sin
    else:
        # lumina
        freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex64     # [S, D/2]
        return freqs_cis


# Similar to diffusers.pipelines.hunyuandit.pipeline_hunyuandit.get_resize_crop_region_for_grid
def get_resize_crop_region_for_grid(src, tgt_width, tgt_height):
    tw = tgt_width
    th = tgt_height
    h, w = src
    r = h / w
    if r > (th / tw):
        resize_height = th
        resize_width = int(round(th / h * w))
    else:
        resize_width = tw
        resize_height = int(round(tw / w * h))

    crop_top = int(round((th - resize_height) / 2.0))
    crop_left = int(round((tw - resize_width) / 2.0))

    return (crop_top, crop_left), (crop_top + resize_height, crop_left + resize_width)


@amp.autocast(enabled=False)
@torch.compiler.disable()
def rope_apply(x, grid_sizes, freqs):
    #pdb.set_trace()
    n, c = x.size(2), x.size(3) // 2

    # split freqs
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1) #[22, 21, 21]

    # loop over samples
    output = []
    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        seq_len = f * h * w

        # precompute multipliers
        x_i = torch.view_as_complex(x[i, :seq_len].to(torch.float32).reshape(
            seq_len, n, -1, 2))
        freqs_i = torch.cat([
            freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        ],
                            dim=-1).reshape(seq_len, 1, -1)

        # apply rotary embedding
        x_i = torch.view_as_real(x_i * freqs_i).flatten(2)
        x_i = torch.cat([x_i, x[i, seq_len:]])

        # append to collection
        output.append(x_i)
    return torch.stack(output).to(x.dtype) #[6, 5632, 12, 128]

@amp.autocast(enabled=False)
@torch.compiler.disable()
def rope_apply_cross_view(x, grid_sizes, freqs):
    x = torch.view_as_complex(x.to(torch.float32).unflatten(-1, (-1, 2)))
    freqs = freqs.unsqueeze(1).unsqueeze(0).to(x.device)
    x = torch.view_as_real(x * freqs).flatten(3)
    return x


def rope_apply_qk(q, k, grid_sizes, freqs, cross_view):
    if cross_view:
        q = rope_apply_cross_view(q, grid_sizes, freqs)
        k = rope_apply_cross_view(k, grid_sizes, freqs)
    else:
        q = rope_apply(q, grid_sizes, freqs)
        k = rope_apply(k, grid_sizes, freqs)
    return q, k


class WanRMSNorm(nn.Module):

    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
        """
        return self._norm(x) * self.weight

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps).to(x.dtype)


class WanLayerNorm(nn.LayerNorm):

    def __init__(self, dim, eps=1e-6, elementwise_affine=False):
        super().__init__(dim, elementwise_affine=elementwise_affine, eps=eps)

    def forward(self, x):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
        """
        return super().forward(x)


class WanSelfAttention(nn.Module):

    def __init__(self,
                 dim,
                 num_heads,
                 window_size=(-1, -1),
                 qk_norm=True,
                 eps=1e-6,
                 cross_view = False):
        assert dim % num_heads == 0
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.eps = eps

        # layers
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

        self.cross_view = cross_view

    def forward(self, x, seq_lens, grid_sizes, freqs, dtype=torch.bfloat16, t=0):
        r"""
        Args:
            x(Tensor): Shape [B, L, num_heads, C / num_heads]
            seq_lens(Tensor): Shape [B]
            grid_sizes(Tensor): Shape [B, 3], the second dimension contains (F, H, W)
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
        """
        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim

        # query, key, value function
        def qkv_fn(x):
            q = self.norm_q(self.q(x.to(dtype))).view(b, s, n, d)
            k = self.norm_k(self.k(x.to(dtype))).view(b, s, n, d)
            v = self.v(x.to(dtype)).view(b, s, n, d)
            return q, k, v

        q, k, v = qkv_fn(x)

        q, k = rope_apply_qk(q, k, grid_sizes, freqs, self.cross_view)

        x = attention(
            q.to(dtype), 
            k.to(dtype), 
            v=v.to(dtype),
            k_lens=seq_lens,
            window_size=self.window_size)
        x = x.to(dtype)

        # output
        x = x.flatten(2)
        x = self.o(x)
        return x


class RegisterSelfAttention(nn.Module):
    """Self-attention over register tokens without video-grid RoPE."""

    def __init__(
        self,
        dim,
        num_heads,
        qk_norm=True,
        eps=1e-6,
    ):
        assert dim % num_heads == 0
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

    def forward(self, x, dtype=torch.bfloat16):
        b, s = x.shape[:2]
        n, d = self.num_heads, self.head_dim
        q = self.norm_q(self.q(x.to(dtype))).view(b, s, n, d)
        k = self.norm_k(self.k(x.to(dtype))).view(b, s, n, d)
        v = self.v(x.to(dtype)).view(b, s, n, d)
        x = attention(q.to(dtype), k.to(dtype), v=v.to(dtype), window_size=(-1, -1))
        x = x.to(dtype).flatten(2)
        return self.o(x)


class RegisterCrossViewBlock(nn.Module):
    """VGGT-Omega-style register-only cross-view transformer block."""

    def __init__(
        self,
        dim,
        num_heads,
        ffn_dim,
        qk_norm=True,
        eps=1e-6,
        with_ffn=True,
    ):
        super().__init__()
        self.with_ffn = bool(with_ffn)
        self.norm1 = WanLayerNorm(dim, eps)
        self.attn = RegisterSelfAttention(dim, num_heads, qk_norm=qk_norm, eps=eps)
        if self.with_ffn:
            self.norm2 = WanLayerNorm(dim, eps)
            self.ffn = nn.Sequential(
                nn.Linear(dim, ffn_dim),
                nn.GELU(approximate='tanh'),
                nn.Linear(ffn_dim, dim),
            )
        else:
            self.norm2 = None
            self.ffn = None

    def forward(self, x, dtype=torch.bfloat16):
        x = x + self.attn(self.norm1(x), dtype=dtype)
        if self.with_ffn:
            x = x + self.ffn(self.norm2(x).to(dtype))
        return x


class WanT2VCrossAttention(WanSelfAttention):

    def forward(self, x, context, context_lens, dtype=torch.bfloat16, t=0):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            context(Tensor): Shape [B, L2, C]
            context_lens(Tensor): Shape [B]
        """
        b, n, d = x.size(0), self.num_heads, self.head_dim

        # compute query, key, value
        q = self.norm_q(self.q(x.to(dtype))).view(b, -1, n, d)
        k = self.norm_k(self.k(context.to(dtype))).view(b, -1, n, d)
        v = self.v(context.to(dtype)).view(b, -1, n, d)

        # compute attention
        x = attention(
            q.to(dtype), 
            k.to(dtype), 
            v.to(dtype), 
            k_lens=context_lens
        )
        x = x.to(dtype)

        # output
        x = x.flatten(2)
        x = self.o(x)
        return x


class WanI2VCrossAttention(WanSelfAttention):

    def __init__(self,
                 dim,
                 num_heads,
                 window_size=(-1, -1),
                 qk_norm=True,
                 eps=1e-6):
        super().__init__(dim, num_heads, window_size, qk_norm, eps)

        self.k_img = nn.Linear(dim, dim)
        self.v_img = nn.Linear(dim, dim)
        # self.alpha = nn.Parameter(torch.zeros((1, )))
        self.norm_k_img = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

    def forward(self, x, context, context_lens, dtype=torch.bfloat16, t=0):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            context(Tensor): Shape [B, L2, C]
            context_lens(Tensor): Shape [B]
        """
        context_img = context[:, :257]
        context = context[:, 257:]
        b, n, d = x.size(0), self.num_heads, self.head_dim

        # compute query, key, value
        q = self.norm_q(self.q(x.to(dtype))).view(b, -1, n, d)
        k = self.norm_k(self.k(context.to(dtype))).view(b, -1, n, d)
        v = self.v(context.to(dtype)).view(b, -1, n, d)
        k_img = self.norm_k_img(self.k_img(context_img.to(dtype))).view(b, -1, n, d)
        v_img = self.v_img(context_img.to(dtype)).view(b, -1, n, d)

        img_x = attention(
            q.to(dtype), 
            k_img.to(dtype), 
            v_img.to(dtype), 
            k_lens=None
        )
        img_x = img_x.to(dtype)
        # compute attention
        x = attention(
            q.to(dtype), 
            k.to(dtype), 
            v.to(dtype), 
            k_lens=context_lens
        )
        x = x.to(dtype)

        # output
        x = x.flatten(2)
        img_x = img_x.flatten(2)
        x = x + img_x
        x = self.o(x)
        return x


class WanCrossAttention(WanSelfAttention):
    def forward(self, x, context, context_lens, dtype=torch.bfloat16, t=0):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            context(Tensor): Shape [B, L2, C]
            context_lens(Tensor): Shape [B]
        """
        b, n, d = x.size(0), self.num_heads, self.head_dim
        # compute query, key, value
        q = self.norm_q(self.q(x.to(dtype))).view(b, -1, n, d)
        k = self.norm_k(self.k(context.to(dtype))).view(b, -1, n, d)
        v = self.v(context.to(dtype)).view(b, -1, n, d)
        # compute attention
        x = attention(q.to(dtype), k.to(dtype), v.to(dtype), k_lens=context_lens)
        # output
        x = x.flatten(2)
        x = self.o(x.to(dtype))
        return x


WAN_CROSSATTENTION_CLASSES = {
    't2v_cross_attn': WanT2VCrossAttention,
    'i2v_cross_attn': WanI2VCrossAttention,
    'cross_attn': WanCrossAttention,
}


class WanAttentionBlock(nn.Module):

    def __init__(self,
                 cross_attn_type,
                 dim,
                 ffn_dim,
                 num_heads,
                 window_size=(-1, -1),
                 qk_norm=True,
                 cross_attn_norm=False,
                 eps=1e-6,
                 use_cross_view=False,
                 num_camera_views=6,
                 cross_view_attn_mode="row",
                 register_cross_view_use_gate=False,
                 register_cross_view_gate_init=1e-3,
                 register_cross_view_with_ffn=True):
        super().__init__()
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        # layers
        self.norm1 = WanLayerNorm(dim, eps)
        self.self_attn = WanSelfAttention(dim, num_heads, window_size, qk_norm,
                                          eps)
        self.norm3 = WanLayerNorm(
            dim, eps,
            elementwise_affine=True) if cross_attn_norm else nn.Identity()
        self.cross_attn = WAN_CROSSATTENTION_CLASSES[cross_attn_type](dim,
                                                                      num_heads,
                                                                      (-1, -1),
                                                                      qk_norm,
                                                                      eps)
        self.norm2 = WanLayerNorm(dim, eps)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim), nn.GELU(approximate='tanh'),
            nn.Linear(ffn_dim, dim))

        self.use_cross_view = use_cross_view
        self.num_camera_views = int(num_camera_views)
        if self.use_cross_view and self.num_camera_views <= 0:
            raise ValueError("num_camera_views must be positive when cross-view attention is enabled.")
        self.cross_view_attn_mode = str(cross_view_attn_mode or "row").lower()
        if not self.use_cross_view:
            self.cross_view_attn_mode = "none"
        if self.cross_view_attn_mode not in ("none", "row", "register"):
            raise ValueError(f"Unknown cross_view_attn_mode: {cross_view_attn_mode}")

        if self.cross_view_attn_mode == "row":
            self.norm4 = WanLayerNorm(dim, eps)
            self.cross_view_attn = WanSelfAttention(dim, num_heads, window_size, qk_norm, eps, cross_view = True)
        elif self.cross_view_attn_mode == "register":
            self.register_cross_view_block = RegisterCrossViewBlock(
                dim,
                num_heads,
                ffn_dim,
                qk_norm=qk_norm,
                eps=eps,
                with_ffn=register_cross_view_with_ffn,
            )
            self.register_cross_view_use_gate = bool(register_cross_view_use_gate)
            if self.register_cross_view_use_gate:
                self.register_cross_view_gate = nn.Parameter(torch.tensor(float(register_cross_view_gate_init)))
            else:
                self.register_cross_view_gate = None
        else:
            self.register_cross_view_use_gate = False
            self.register_cross_view_gate = None

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    def forward(
        self,
        x,
        e,
        seq_lens,
        grid_sizes,
        freqs,
        context,
        context_lens,
        dtype=torch.bfloat16,
        t=0,
        mv_freqs=None,
        view_embedding=None,
        view_embedding_scale=1.0,
        full_ref_length=0,
    ):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
            e(Tensor): Shape [B, 6, C]
            seq_lens(Tensor): Shape [B], length of each sequence in batch
            grid_sizes(Tensor): Shape [B, 3], the second dimension contains (F, H, W)
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
        """
        if e.dim() > 3:
            e = (self.modulation.unsqueeze(0) + e).chunk(6, dim=2)
            e = [e.squeeze(2) for e in e]
        else:        
            e = (self.modulation + e).chunk(6, dim=1)
        
        #pdb.set_trace()

        # self-attention
        temp_x = self.norm1(x) * (1 + e[1]) + e[0]
        temp_x = temp_x.to(dtype)

        y = self.self_attn(temp_x, seq_lens, grid_sizes, freqs, dtype, t=t)
        x = x + y * e[2]

        # cross-attention & ffn function
        def cross_attn_ffn(x, context, context_lens, e):
            # cross-attention
            x = x + self.cross_attn(self.norm3(x), context, context_lens, dtype, t=t)

            # ffn function
            temp_x = self.norm2(x) * (1 + e[4]) + e[3]
            temp_x = temp_x.to(dtype)
            
            y = self.ffn(temp_x)
            x = x + y * e[5]
            return x

        x = cross_attn_ffn(x.to(dtype), context, context_lens, e)

        # print(x.shape) #infer: torch.Size([12, 704, 1536]) train: torch.Size([6, 5632, 1536])

        if self.cross_view_attn_mode == "row":
            # multi-view attention
            if x.size(0) % self.num_camera_views != 0:
                raise ValueError(
                    f"Cross-view batch size {x.size(0)} is not divisible by "
                    f"num_camera_views={self.num_camera_views}."
                )
            x = x.unflatten(0, (-1, self.num_camera_views)) # B V S D # group views into a group (for CFG)
            bs, view_count, token_count, _ = x.shape
            view_grid_sizes = grid_sizes.unflatten(0, (bs, view_count))
            grid_t, grid_h, grid_w = [int(item) for item in view_grid_sizes[0, 0].tolist()]
            real_token_count = grid_t * grid_h * grid_w
            if token_count < real_token_count:
                raise ValueError(
                    f"Cross-view token count {token_count} is smaller than grid product "
                    f"{real_token_count} from grid_size={(grid_t, grid_h, grid_w)}."
                )
            x_real = x[:, :, :real_token_count]
            x_pad = x[:, :, real_token_count:]
            if view_embedding is not None:
                if view_embedding.size(0) < view_count or view_embedding.size(1) != x_real.size(-1):
                    raise ValueError(
                        f"view_embedding shape {tuple(view_embedding.shape)} is incompatible with "
                        f"view_count={view_count}, dim={x_real.size(-1)}."
                    )
                # Only real latent tokens receive view ids; padding/full-ref tail stays untouched.
                view_bias = view_embedding[:view_count].to(device=x_real.device, dtype=x_real.dtype)
                x_real = x_real + float(view_embedding_scale) * view_bias.view(1, view_count, 1, -1)
            x_real = rearrange(
                x_real,
                'b v (t h w) d -> (b t h) (v w) d',
                t=grid_t,
                h=grid_h,
                w=grid_w,
            )
            mv_seq_lens = torch.tensor([x_real.shape[1]] * x_real.shape[0], dtype=seq_lens.dtype, device=seq_lens.device)
            mv_grid_sizes = None
            mv_freqs = mv_freqs[:x_real.shape[1]]
            y = self.cross_view_attn(self.norm4(x_real), mv_seq_lens, mv_grid_sizes, mv_freqs, dtype, t=t)
            x_real = x_real + self.cross_norm(y, x_real)
            #reshape to original shape
            x_real = rearrange(
                x_real,
                '(b t h) (v w) d -> b v (t h w) d',
                b=bs,
                t=grid_t,
                h=grid_h,
                w=grid_w,
            )
            x = torch.cat([x_real, x_pad], dim=2) if x_pad.size(2) > 0 else x_real
            x = x.flatten(0, 1)
        elif self.cross_view_attn_mode == "register":
            x = self._run_register_cross_view(
                x,
                full_ref_length=full_ref_length,
                dtype=dtype,
                view_embedding=view_embedding,
                view_embedding_scale=view_embedding_scale,
            )

        return x

    def _run_register_cross_view(
        self,
        x,
        full_ref_length,
        dtype=torch.bfloat16,
        view_embedding=None,
        view_embedding_scale=1.0,
    ):
        if full_ref_length <= 0:
            raise ValueError("Register cross-view attention requires full_ref_length > 0.")
        if x.size(0) % self.num_camera_views != 0:
            raise ValueError(
                f"Register cross-view batch size {x.size(0)} is not divisible by "
                f"num_camera_views={self.num_camera_views}."
            )
        x = x.unflatten(0, (-1, self.num_camera_views))
        bs, view_count, token_count, dim = x.shape
        if full_ref_length > token_count:
            raise ValueError(
                f"full_ref_length={full_ref_length} exceeds token_count={token_count} "
                "in register cross-view attention."
            )
        register_tokens = x[:, :, :full_ref_length, :]
        video_tokens = x[:, :, full_ref_length:, :]
        if view_embedding is not None:
            if view_embedding.size(0) < view_count or view_embedding.size(1) != dim:
                raise ValueError(
                    f"view_embedding shape {tuple(view_embedding.shape)} is incompatible with "
                    f"view_count={view_count}, dim={dim}."
                )
            view_bias = view_embedding[:view_count].to(device=register_tokens.device, dtype=register_tokens.dtype)
            register_tokens = register_tokens + float(view_embedding_scale) * view_bias.view(1, view_count, 1, dim)
        register_tokens = register_tokens.reshape(bs, view_count * full_ref_length, dim)
        updated_register_tokens = self.register_cross_view_block(
            register_tokens,
            dtype=dtype,
        )
        if self.register_cross_view_use_gate:
            gate = self.register_cross_view_gate.to(device=register_tokens.device, dtype=register_tokens.dtype)
            register_tokens = register_tokens + gate * (updated_register_tokens - register_tokens)
        else:
            register_tokens = updated_register_tokens
        register_tokens = register_tokens.view(bs, view_count, full_ref_length, dim)
        x = torch.cat([register_tokens, video_tokens], dim=2)
        return x.flatten(0, 1)
    
    def cross_norm(self, y, x, scale=0.2):
        mean_latents, std_latents = torch.mean(x, dim=(1, 2), keepdim=True), torch.std(x, dim=(1, 2), keepdim=True)
        mean_control, std_control = torch.mean(y, dim=(1, 2), keepdim=True), torch.std(y, dim=(1, 2), keepdim=True)
        y = (y - mean_control) * (std_latents / (std_control + 1e-5)) + mean_latents
        return y * scale


class Head(nn.Module):

    def __init__(self, dim, out_dim, patch_size, eps=1e-6):
        super().__init__()
        self.dim = dim
        self.out_dim = out_dim
        self.patch_size = patch_size
        self.eps = eps

        # layers
        out_dim = math.prod(patch_size) * out_dim
        self.norm = WanLayerNorm(dim, eps)
        self.head = nn.Linear(dim, out_dim)

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, e):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            e(Tensor): Shape [B, C]
        """
        # pdb.set_trace()

        if e.dim() > 2:
            e = (self.modulation.unsqueeze(0) + e.unsqueeze(2)).chunk(2, dim=2)
            e = [e.squeeze(2) for e in e]
        else:
            e = (self.modulation + e.unsqueeze(1)).chunk(2, dim=1)
        
        x = (self.head(self.norm(x) * (1 + e[1]) + e[0]))
        return x


class MLPProj(torch.nn.Module):

    def __init__(self, in_dim, out_dim):
        super().__init__()

        self.proj = torch.nn.Sequential(
            torch.nn.LayerNorm(in_dim), torch.nn.Linear(in_dim, in_dim),
            torch.nn.GELU(), torch.nn.Linear(in_dim, out_dim),
            torch.nn.LayerNorm(out_dim))

    def forward(self, image_embeds):
        clip_extra_context_tokens = self.proj(image_embeds)
        return clip_extra_context_tokens


class OccContextAdapter(torch.nn.Module):
    def __init__(
        self,
        in_channels: int = 16,
        clip_dim: int = 1280,
        hidden_dim: int = 1024,
        num_tokens: int = 64,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.num_tokens = num_tokens
        self.proj = torch.nn.Sequential(
            torch.nn.LayerNorm(in_channels),
            torch.nn.Linear(in_channels, hidden_dim),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden_dim, clip_dim),
        )
        self.gate = torch.nn.Parameter(torch.zeros(()))

    def forward(self, occ_latents: torch.Tensor) -> torch.Tensor:
        tokens = rearrange(occ_latents, "b c f h w -> b (f h w) c")
        if tokens.size(1) != self.num_tokens:
            tokens = F.adaptive_avg_pool1d(
                tokens.transpose(1, 2),
                self.num_tokens,
            ).transpose(1, 2)
        return self.proj(tokens) * self.gate.to(tokens.dtype)



class WanTransformer3DModel(ModelMixin, ConfigMixin, FromOriginalModelMixin):
    r"""
    Wan diffusion backbone supporting both text-to-video and image-to-video.
    """

    # ignore_for_config = [
    #     'patch_size', 'cross_attn_norm', 'qk_norm', 'text_dim', 'window_size'
    # ]
    # _no_split_modules = ['WanAttentionBlock']
    _supports_gradient_checkpointing = True

    @register_to_config
    def __init__(
        self,
        model_type='t2v',
        patch_size=(1, 2, 2),
        text_len=512,
        in_dim=16,
        dim=2048,
        ffn_dim=8192,
        freq_dim=256,
        text_dim=4096,
        out_dim=16,
        num_heads=16,
        num_layers=32,
        window_size=(-1, -1),
        qk_norm=True,
        cross_attn_norm=True,
        eps=1e-6,
        in_channels=16,
        hidden_size=2048,
        add_control_adapter=False,
        in_dim_control_adapter=24,
        downscale_factor_control_adapter=8,
        add_ref_conv=False,
        in_dim_ref_conv=16,
        add_ref_clip_context=False,
        add_occ_full_ref=False,
        add_occ_context_adapter=False,
        occ_context_tokens=64,
        occ_context_hidden_dim=1024,
        occ_context_clip_dim=1280,
        occ_context_dropout=0.0,
        add_occ_side_adapter=False,
        occ_side_width=320,
        occ_side_num_blocks=4,
        occ_side_layers=(0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 31),
        occ_condition_scale=1.0,
        occ_side_sanitize_grad=False,
        occ_side_grad_clip_value=1.0,
        occ_side_checkpointing=False,
        add_box_side_adapter=False,
        box_side_width=320,
        box_side_num_blocks=4,
        box_side_layers=(0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 31),
        box_condition_scale=1.0,
        box_side_sanitize_grad=False,
        box_side_grad_clip_value=1.0,
        box_side_checkpointing=False,
        enable_cross_view_attn=False,
        enable_view_embedding=False,
        view_embedding_scale=1.0,
        cross_view_attn_mode="row",
        cross_view_attn_every_n=1,
        register_cross_view_use_gate=False,
        register_cross_view_gate_init=1e-3,
        register_cross_view_with_ffn=True,
        add_learnable_full_ref=False,
        learnable_full_ref_base_height=22,
        learnable_full_ref_base_width=40,
        learnable_full_ref_init_std=1e-3,
        learnable_full_ref_scale=1.0,
        num_camera_views=6,
        cross_attn_type=None,
    ):
        r"""
        Initialize the diffusion model backbone.

        Args:
            model_type (`str`, *optional*, defaults to 't2v'):
                Model variant - 't2v' (text-to-video) or 'i2v' (image-to-video)
            patch_size (`tuple`, *optional*, defaults to (1, 2, 2)):
                3D patch dimensions for video embedding (t_patch, h_patch, w_patch)
            text_len (`int`, *optional*, defaults to 512):
                Fixed length for text embeddings
            in_dim (`int`, *optional*, defaults to 16):
                Input video channels (C_in)
            dim (`int`, *optional*, defaults to 2048):
                Hidden dimension of the transformer
            ffn_dim (`int`, *optional*, defaults to 8192):
                Intermediate dimension in feed-forward network
            freq_dim (`int`, *optional*, defaults to 256):
                Dimension for sinusoidal time embeddings
            text_dim (`int`, *optional*, defaults to 4096):
                Input dimension for text embeddings
            out_dim (`int`, *optional*, defaults to 16):
                Output video channels (C_out)
            num_heads (`int`, *optional*, defaults to 16):
                Number of attention heads
            num_layers (`int`, *optional*, defaults to 32):
                Number of transformer blocks
            window_size (`tuple`, *optional*, defaults to (-1, -1)):
                Window size for local attention (-1 indicates global attention)
            qk_norm (`bool`, *optional*, defaults to True):
                Enable query/key normalization
            cross_attn_norm (`bool`, *optional*, defaults to False):
                Enable cross-attention normalization
            eps (`float`, *optional*, defaults to 1e-6):
                Epsilon value for normalization layers
        """

        super().__init__()

        # assert model_type in ['t2v', 'i2v', 'ti2v']
        self.model_type = model_type

        self.patch_size = patch_size
        self.text_len = text_len
        self.in_dim = in_dim
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.freq_dim = freq_dim
        self.text_dim = text_dim
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.enable_cross_view_attn = enable_cross_view_attn
        self.enable_view_embedding = enable_view_embedding
        self.view_embedding_scale = float(view_embedding_scale)
        self.cross_view_attn_mode = str(cross_view_attn_mode or "row").lower()
        if self.cross_view_attn_mode not in ("none", "row", "register"):
            raise ValueError(f"Unknown cross_view_attn_mode: {cross_view_attn_mode}")
        self.cross_view_attn_every_n = int(cross_view_attn_every_n)
        if self.cross_view_attn_every_n <= 0:
            raise ValueError("cross_view_attn_every_n must be positive.")
        self.register_cross_view_use_gate = bool(register_cross_view_use_gate)
        self.register_cross_view_gate_init = float(register_cross_view_gate_init)
        self.register_cross_view_with_ffn = bool(register_cross_view_with_ffn)
        self.add_learnable_full_ref = bool(add_learnable_full_ref)
        self.learnable_full_ref_base_height = int(learnable_full_ref_base_height)
        self.learnable_full_ref_base_width = int(learnable_full_ref_base_width)
        self.learnable_full_ref_init_std = float(learnable_full_ref_init_std)
        self.learnable_full_ref_scale = float(learnable_full_ref_scale)
        self.num_camera_views = int(num_camera_views)
        if self.num_camera_views <= 0:
            raise ValueError("num_camera_views must be positive.")
        if self.add_learnable_full_ref:
            if self.learnable_full_ref_base_height <= 0 or self.learnable_full_ref_base_width <= 0:
                raise ValueError("learnable_full_ref_base_height/width must be positive.")
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        # embeddings
        self.patch_embedding = nn.Conv3d(
            in_dim, dim, kernel_size=patch_size, stride=patch_size)
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim), nn.GELU(approximate='tanh'),
            nn.Linear(dim, dim))

        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        self.view_embedding = nn.Embedding(self.num_camera_views, dim) if enable_view_embedding else None
        if self.add_learnable_full_ref:
            self.learnable_full_ref = nn.Parameter(torch.empty(
                self.num_camera_views,
                dim,
                self.learnable_full_ref_base_height,
                self.learnable_full_ref_base_width,
            ))
        else:
            self.learnable_full_ref = None

        # blocks
        if cross_attn_type is None:
            cross_attn_type = 't2v_cross_attn' if model_type == 't2v' else 'i2v_cross_attn'
        self.cross_view_block_indices = tuple(
            i
            for i in range(num_layers)
            if enable_cross_view_attn
            and (
                self.cross_view_attn_every_n == 1
                or i % self.cross_view_attn_every_n == 0
                or i == num_layers - 1
            )
        )

        self.blocks = nn.ModuleList([
            WanAttentionBlock(cross_attn_type, dim, ffn_dim, num_heads,
                              window_size, qk_norm, cross_attn_norm, eps, use_cross_view=enable_cross_view_attn,
                              num_camera_views=self.num_camera_views,
                              cross_view_attn_mode=self.cross_view_attn_mode,
                              register_cross_view_use_gate=self.register_cross_view_use_gate,
                              register_cross_view_gate_init=self.register_cross_view_gate_init,
                              register_cross_view_with_ffn=self.register_cross_view_with_ffn)
            if i in self.cross_view_block_indices else
            WanAttentionBlock(cross_attn_type, dim, ffn_dim, num_heads,
                              window_size, qk_norm, cross_attn_norm, eps, use_cross_view=False,
                              num_camera_views=self.num_camera_views,
                              cross_view_attn_mode=self.cross_view_attn_mode,
                              register_cross_view_use_gate=self.register_cross_view_use_gate,
                              register_cross_view_gate_init=self.register_cross_view_gate_init,
                              register_cross_view_with_ffn=self.register_cross_view_with_ffn)
            for i in range(num_layers)
        ])

        for layer_idx, block in enumerate(self.blocks):
            block.self_attn.layer_idx = layer_idx
            block.self_attn.num_layers = self.num_layers

        # head
        self.head = Head(dim, out_dim, patch_size, eps)

        # buffers (don't use register_buffer otherwise dtype will be changed in to())
        assert (dim % num_heads) == 0 and (dim // num_heads) % 2 == 0
        d = dim // num_heads
        self.d = d
        self.dim = dim

        #pdb.set_trace()

        self.freqs = torch.cat(
            [
                rope_params(1024, d - 4 * (d // 6)),
                rope_params(1024, 2 * (d // 6)),
                rope_params(1024, 2 * (d // 6))
            ],
            dim=1
        )

        self.mv_freqs = rope_params(max_seq_len=1024, dim=d)

        if model_type == 'i2v' or add_ref_clip_context or add_occ_context_adapter:
            self.img_emb = MLPProj(1280, dim)

        if add_occ_context_adapter:
            self.occ_context_adapter = OccContextAdapter(
                in_channels=in_dim_ref_conv,
                clip_dim=occ_context_clip_dim,
                hidden_dim=occ_context_hidden_dim,
                num_tokens=occ_context_tokens,
                dropout=occ_context_dropout,
            )
        else:
            self.occ_context_adapter = None
        
        if add_control_adapter:
            self.control_adapter = SimpleAdapter(in_dim_control_adapter, dim, kernel_size=patch_size[1:], stride=patch_size[1:], downscale_factor=downscale_factor_control_adapter)
        else:
            self.control_adapter = None

        if add_ref_conv:
            self.ref_conv = nn.Conv2d(in_dim_ref_conv, dim, kernel_size=patch_size[1:], stride=patch_size[1:])
        else:
            self.ref_conv = None

        if isinstance(occ_side_layers, str):
            occ_side_layers = tuple(int(layer.strip()) for layer in occ_side_layers.split(",") if layer.strip())
        else:
            occ_side_layers = tuple(int(layer) for layer in occ_side_layers)
        self.occ_side_layers = occ_side_layers
        self.occ_side_layer_to_gate = {layer: idx for idx, layer in enumerate(self.occ_side_layers)}
        if add_occ_side_adapter:
            self.occ_side_adapter = OccSideAdapter(
                in_channels=in_dim_ref_conv,
                dim=dim,
                width=occ_side_width,
                num_blocks=occ_side_num_blocks,
                patch_size=patch_size,
                layers=self.occ_side_layers,
                checkpoint_blocks=occ_side_checkpointing,
            )
            self.occ_side_gates = nn.Parameter(torch.ones(len(self.occ_side_layers)))
        else:
            self.occ_side_adapter = None
            self.occ_side_gates = None

        if isinstance(box_side_layers, str):
            box_side_layers = tuple(int(layer.strip()) for layer in box_side_layers.split(",") if layer.strip())
        else:
            box_side_layers = tuple(int(layer) for layer in box_side_layers)
        self.box_side_layers = box_side_layers
        self.box_side_layer_to_gate = {layer: idx for idx, layer in enumerate(self.box_side_layers)}
        if add_box_side_adapter:
            self.box_side_adapter = OccSideAdapter(
                in_channels=in_dim_ref_conv,
                dim=dim,
                width=box_side_width,
                num_blocks=box_side_num_blocks,
                patch_size=patch_size,
                layers=self.box_side_layers,
                checkpoint_blocks=box_side_checkpointing,
            )
            self.box_side_gates = nn.Parameter(torch.ones(len(self.box_side_layers)))
        else:
            self.box_side_adapter = None
            self.box_side_gates = None

        self.teacache = None
        self.cfg_skip_ratio = None
        self.current_steps = 0
        self.num_inference_steps = None
        self.gradient_checkpointing = False
        self.sp_world_size = 1
        self.sp_world_rank = 0
        self.init_weights()
        if self.view_embedding is not None:
            nn.init.zeros_(self.view_embedding.weight)
        if self.learnable_full_ref is not None:
            nn.init.normal_(self.learnable_full_ref, std=self.learnable_full_ref_init_std)
        if self.occ_side_adapter is not None:
            self.occ_side_adapter.reset_zero_parameters()
            nn.init.ones_(self.occ_side_gates)
        if self.box_side_adapter is not None:
            self.box_side_adapter.reset_zero_parameters()
            nn.init.ones_(self.box_side_gates)

    def _set_gradient_checkpointing(self, *args, **kwargs):
        if "value" in kwargs:
            self.gradient_checkpointing = kwargs["value"]
        elif "enable" in kwargs:
            self.gradient_checkpointing = kwargs["enable"]
        else:
            raise ValueError("Invalid set gradient checkpointing")

    def enable_teacache(
        self,
        coefficients,
        num_steps: int,
        rel_l1_thresh: float,
        num_skip_start_steps: int = 0,
        offload: bool = True,
    ):
        self.teacache = TeaCache(
            coefficients, num_steps, rel_l1_thresh=rel_l1_thresh, num_skip_start_steps=num_skip_start_steps, offload=offload
        )

    def share_teacache(
        self,
        transformer = None,
    ):
        self.teacache = transformer.teacache

    def disable_teacache(self):
        self.teacache = None

    def enable_cfg_skip(self, cfg_skip_ratio, num_steps):
        if cfg_skip_ratio != 0:
            self.cfg_skip_ratio = cfg_skip_ratio
            self.current_steps = 0
            self.num_inference_steps = num_steps
        else:
            self.cfg_skip_ratio = None
            self.current_steps = 0
            self.num_inference_steps = None

    def share_cfg_skip(
        self,
        transformer = None,
    ):
        self.cfg_skip_ratio = transformer.cfg_skip_ratio
        self.current_steps = transformer.current_steps
        self.num_inference_steps = transformer.num_inference_steps

    def disable_cfg_skip(self):
        self.cfg_skip_ratio = None
        self.current_steps = 0
        self.num_inference_steps = None

    def _match_side_tokens(self, tokens, target_len):
        if tokens.size(1) == target_len:
            return tokens
        if tokens.size(1) < target_len:
            pad_len = target_len - tokens.size(1)
            pad = tokens.new_zeros(tokens.size(0), pad_len, tokens.size(2))
            return torch.cat([pad, tokens], dim=1)
        return tokens[:, -target_len:]

    def _match_occ_side_tokens(self, tokens, target_len):
        return self._match_side_tokens(tokens, target_len)

    def _build_learnable_full_ref_tokens(self, batch_size, grid_h, grid_w, device, dtype):
        if self.learnable_full_ref is None:
            return None
        view_tokens = self.learnable_full_ref.to(device=device, dtype=dtype)
        if view_tokens.shape[-2:] != (grid_h, grid_w):
            view_tokens = F.interpolate(
                view_tokens,
                size=(grid_h, grid_w),
                mode="bilinear",
                align_corners=False,
            )
        view_tokens = view_tokens.flatten(2).transpose(1, 2)
        view_tokens = view_tokens * self.learnable_full_ref_scale
        view_tokens = view_tokens.unsqueeze(0).expand(batch_size, -1, -1, -1)
        return view_tokens.flatten(0, 1)

    def _apply_side_residual(
        self,
        x,
        side_tokens,
        layer_idx,
        adapter,
        gates,
        layer_to_gate,
        condition_scale_key,
        sanitize_key,
        grad_clip_key,
    ):
        if side_tokens is None or adapter is None or gates is None or layer_idx not in layer_to_gate:
            return x
        proj = adapter.output_projs[str(layer_idx)]
        with amp.autocast(enabled=False):
            residual = adapter.project_layer(
                side_tokens.to(device=proj.weight.device, dtype=proj.weight.dtype),
                layer_idx,
            )
        if self.training and self.config.get(sanitize_key, False) and residual.requires_grad:
            clip_value = float(self.config.get(grad_clip_key, 1.0))

            def _sanitize_side_grad(grad):
                if clip_value > 0:
                    grad = torch.nan_to_num(grad, nan=0.0, posinf=clip_value, neginf=-clip_value)
                    grad = grad.clamp(min=-clip_value, max=clip_value)
                else:
                    grad = torch.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0)
                return grad

            residual.register_hook(_sanitize_side_grad)
        gate_idx = layer_to_gate[layer_idx]
        gate = torch.tanh(gates[gate_idx]).to(device=x.device, dtype=x.dtype)
        scale = float(self.config.get(condition_scale_key, 1.0))
        return x + scale * gate * residual.to(device=x.device, dtype=x.dtype)

    def _apply_occ_side_residual(self, x, occ_side_tokens, layer_idx):
        return self._apply_side_residual(
            x,
            occ_side_tokens,
            layer_idx,
            self.occ_side_adapter,
            self.occ_side_gates,
            self.occ_side_layer_to_gate,
            "occ_condition_scale",
            "occ_side_sanitize_grad",
            "occ_side_grad_clip_value",
        )

    def _apply_box_side_residual(self, x, box_side_tokens, layer_idx):
        return self._apply_side_residual(
            x,
            box_side_tokens,
            layer_idx,
            self.box_side_adapter,
            self.box_side_gates,
            self.box_side_layer_to_gate,
            "box_condition_scale",
            "box_side_sanitize_grad",
            "box_side_grad_clip_value",
        )

    def enable_riflex(
        self,
        k = 6,
        L_test = 66,
        L_test_scale = 4.886,
    ):
        device = self.freqs.device
        self.freqs = torch.cat(
            [
                get_1d_rotary_pos_embed_riflex(1024, self.d - 4 * (self.d // 6), use_real=False, k=k, L_test=L_test, L_test_scale=L_test_scale),
                rope_params(1024, 2 * (self.d // 6)),
                rope_params(1024, 2 * (self.d // 6))
            ],
            dim=1
        ).to(device)

    def disable_riflex(self):
        device = self.freqs.device
        self.freqs = torch.cat(
            [
                rope_params(1024, self.d - 4 * (self.d // 6)),
                rope_params(1024, 2 * (self.d // 6)),
                rope_params(1024, 2 * (self.d // 6))
            ],
            dim=1
        ).to(device)

    def enable_multi_gpus_inference(self,):
        self.sp_world_size = get_sequence_parallel_world_size()
        self.sp_world_rank = get_sequence_parallel_rank()
        self.all_gather = get_sp_group().all_gather

        # For normal model.
        for block in self.blocks:
            block.self_attn.forward = types.MethodType(
                usp_attn_forward, block.self_attn)

        # For vace model.
        if hasattr(self, 'vace_blocks'):
            for block in self.vace_blocks:
                block.self_attn.forward = types.MethodType(
                    usp_attn_forward, block.self_attn)

    @cfg_skip()
    def forward(
        self,
        x,
        t,
        context,
        seq_len,
        clip_fea=None,
        y=None,
        y_camera=None,
        full_ref=None,
        occ_context_latents=None,
        occ_side_latents=None,
        box_side_latents=None,
        subject_ref=None,
        cond_flag=True,
    ):
        r"""
        Forward pass through the diffusion model

        Args:
            x (List[Tensor]):
                List of input video tensors, each with shape [C_in, F, H, W]
            t (Tensor):
                Diffusion timesteps tensor of shape [B]
            context (List[Tensor]):
                List of text embeddings each with shape [L, C]
            seq_len (`int`):
                Maximum sequence length for positional encoding
            clip_fea (Tensor, *optional*):
                CLIP image features for image-to-video mode
            y (List[Tensor], *optional*):
                Conditional video inputs for image-to-video mode, same shape as x
            cond_flag (`bool`, *optional*, defaults to True):
                Flag to indicate whether to forward the condition input

        Returns:
            List[Tensor]:
                List of denoised video tensors with original input shapes [C_out, F, H / 8, W / 8]
        """
        # Wan2.2 don't need a clip.
        # if self.model_type == 'i2v':
        #     assert clip_fea is not None and y is not None
        # params

        # import pdb
        # pdb.set_trace()

        device = self.patch_embedding.weight.device
        dtype = x.dtype
        if self.freqs.device != device and torch.device(type="meta") != device:
            self.freqs = self.freqs.to(device)
            self.mv_freqs = self.mv_freqs.to(device)

        # print(x.shape, y.shape)
        if y is not None:
            x = [torch.cat([u, v], dim=0) for u, v in zip(x, y)]

        # embeddings
        x = [self.patch_embedding(u.unsqueeze(0)) for u in x] #[1, 1536, 10, 16, 32]
        # add control adapter
        if self.control_adapter is not None and y_camera is not None:
            y_camera = self.control_adapter(y_camera)
            x = [u + v for u, v in zip(x, y_camera)]

        grid_sizes = torch.stack(
            [torch.tensor(u.shape[2:], dtype=torch.long) for u in x])

        x = [u.flatten(2).transpose(1, 2) for u in x] # [1, 5120, 1536]
        full_ref_length = 0
        full_ref_is_tokens = False
        if full_ref is None and self.learnable_full_ref is not None:
            if len(x) % self.num_camera_views != 0:
                raise ValueError(
                    f"Learnable full_ref expects batch size {len(x)} to be divisible by "
                    f"num_camera_views={self.num_camera_views}."
                )
            grid_t, grid_h, grid_w = [int(item) for item in grid_sizes[0].tolist()]
            for item in grid_sizes.tolist():
                if [int(v) for v in item] != [grid_t, grid_h, grid_w]:
                    raise ValueError("Learnable full_ref expects all views to share the same patch grid size.")
            full_ref = self._build_learnable_full_ref_tokens(
                batch_size=len(x) // self.num_camera_views,
                grid_h=grid_h,
                grid_w=grid_w,
                device=x[0].device,
                dtype=x[0].dtype,
            )
            full_ref_is_tokens = True
        if self.ref_conv is not None and full_ref is not None and not full_ref_is_tokens:
            full_ref = self.ref_conv(full_ref).flatten(2).transpose(1, 2)
        if full_ref is not None:
            grid_sizes = torch.stack([torch.tensor([u[0] + 1, u[1], u[2]]) for u in grid_sizes]).to(grid_sizes.device)
            seq_len += full_ref.size(1)
            full_ref_length = full_ref.size(1)
            x = [torch.concat([_full_ref.unsqueeze(0), u], dim=1) for _full_ref, u in zip(full_ref, x)] # 5632 = 11 * 16 * 32
            if t.dim() != 1 and t.size(1) < seq_len:
                pad_size = seq_len - t.size(1)
                last_elements = t[:, -1].unsqueeze(1)
                padding = last_elements.repeat(1, pad_size)
                t = torch.cat([padding, t], dim=1)

        if subject_ref is not None:
            subject_ref_frames = subject_ref.size(2)
            subject_ref = self.patch_embedding(subject_ref).flatten(2).transpose(1, 2)
            grid_sizes = torch.stack([torch.tensor([u[0] + subject_ref_frames, u[1], u[2]]) for u in grid_sizes]).to(grid_sizes.device)
            seq_len += subject_ref.size(1)
            x = [torch.concat([u, _subject_ref.unsqueeze(0)], dim=1) for _subject_ref, u in zip(subject_ref, x)]
            if t.dim() != 1 and t.size(1) < seq_len:
                pad_size = seq_len - t.size(1)
                last_elements = t[:, -1].unsqueeze(1)
                padding = last_elements.repeat(1, pad_size)
                t = torch.cat([t, padding], dim=1)
        
        seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long)
        if self.sp_world_size > 1:
            seq_len = int(math.ceil(seq_len / self.sp_world_size)) * self.sp_world_size
        assert seq_lens.max() <= seq_len
        x = torch.cat([
            torch.cat([u, u.new_zeros(1, seq_len - u.size(1), u.size(2))],
                      dim=1) for u in x
        ])

        occ_side_tokens = None
        if self.occ_side_adapter is not None and occ_side_latents is not None:
            adapter_dtype = next(self.occ_side_adapter.parameters()).dtype
            with amp.autocast(enabled=False):
                occ_side_latents = occ_side_latents.to(device=device, dtype=adapter_dtype)
                occ_side_tokens = self.occ_side_adapter(occ_side_latents)
            occ_side_tokens = self._match_side_tokens(occ_side_tokens, x.size(1))

        box_side_tokens = None
        if self.box_side_adapter is not None and box_side_latents is not None:
            adapter_dtype = next(self.box_side_adapter.parameters()).dtype
            with amp.autocast(enabled=False):
                box_side_latents = box_side_latents.to(device=device, dtype=adapter_dtype)
                box_side_tokens = self.box_side_adapter(box_side_latents)
            box_side_tokens = self._match_side_tokens(box_side_tokens, x.size(1))

        # time embeddings
        with amp.autocast(dtype=torch.float32):
            if t.dim() != 1:
                if t.size(1) < seq_len:
                    pad_size = seq_len - t.size(1)
                    last_elements = t[:, -1].unsqueeze(1)
                    padding = last_elements.repeat(1, pad_size)
                    t = torch.cat([t, padding], dim=1)
                bt = t.size(0)
                ft = t.flatten()
                e = self.time_embedding(
                    sinusoidal_embedding_1d(self.freq_dim,
                                            ft).unflatten(0, (bt, seq_len)).float())
                e0 = self.time_projection(e).unflatten(2, (6, self.dim))
            else:
                e = self.time_embedding(
                    sinusoidal_embedding_1d(self.freq_dim, t).float())
                e0 = self.time_projection(e).unflatten(1, (6, self.dim))

            # assert e.dtype == torch.float32 and e0.dtype == torch.float32
            # e0 = e0.to(dtype)
            # e = e.to(dtype)

        # context
        context_lens = None
        context = self.text_embedding(
            torch.stack([
                torch.cat(
                    [u, u.new_zeros(self.text_len - u.size(0), u.size(1))])
                for u in context
            ]))

        if clip_fea is not None:
            context_clip = self.img_emb(clip_fea)  # bs x 257 x dim

            # print(context_clip.shape, context.shape) #torch.Size([12, 257, 1536]) torch.Size([2, 512, 1536])
            # exit(-1)

            context = torch.concat([context_clip, context], dim=1)

        if occ_context_latents is not None:
            if self.occ_context_adapter is None:
                raise ValueError("occ_context_latents requires add_occ_context_adapter=True")
            occ_clip_fea = self.occ_context_adapter(occ_context_latents)
            context_occ = self.img_emb(occ_clip_fea)
            context = torch.concat([context_occ, context], dim=1)

        # Context Parallel
        if self.sp_world_size > 1:
            x = torch.chunk(x, self.sp_world_size, dim=1)[self.sp_world_rank]
            if occ_side_tokens is not None:
                occ_side_tokens = torch.chunk(occ_side_tokens, self.sp_world_size, dim=1)[self.sp_world_rank]
            if box_side_tokens is not None:
                box_side_tokens = torch.chunk(box_side_tokens, self.sp_world_size, dim=1)[self.sp_world_rank]
            if t.dim() != 1:
                e0 = torch.chunk(e0, self.sp_world_size, dim=1)[self.sp_world_rank]
                e = torch.chunk(e, self.sp_world_size, dim=1)[self.sp_world_rank]

        view_embedding = self.view_embedding.weight if self.view_embedding is not None else None
        
        # TeaCache
        if self.teacache is not None:
            if cond_flag:
                if t.dim() != 1:
                    modulated_inp = e0[:, -1, :]
                else:
                    modulated_inp = e0
                skip_flag = self.teacache.cnt < self.teacache.num_skip_start_steps
                if skip_flag:
                    self.should_calc = True
                    self.teacache.accumulated_rel_l1_distance = 0
                else:
                    if cond_flag:
                        rel_l1_distance = self.teacache.compute_rel_l1_distance(self.teacache.previous_modulated_input, modulated_inp)
                        self.teacache.accumulated_rel_l1_distance += self.teacache.rescale_func(rel_l1_distance)
                    if self.teacache.accumulated_rel_l1_distance < self.teacache.rel_l1_thresh:
                        self.should_calc = False
                    else:
                        self.should_calc = True
                        self.teacache.accumulated_rel_l1_distance = 0
                self.teacache.previous_modulated_input = modulated_inp
                self.teacache.should_calc = self.should_calc
            else:
                self.should_calc = self.teacache.should_calc
        
        # TeaCache
        if self.teacache is not None:
            if not self.should_calc:
                previous_residual = self.teacache.previous_residual_cond if cond_flag else self.teacache.previous_residual_uncond
                x = x + previous_residual.to(x.device)[-x.size()[0]:,]
            else:
                ori_x = x.clone().cpu() if self.teacache.offload else x.clone()

                for layer_idx, block in enumerate(self.blocks):
                    if torch.is_grad_enabled() and self.gradient_checkpointing:

                        def create_custom_forward(module):
                            def custom_forward(*inputs):
                                return module(*inputs)

                            return custom_forward
                        ckpt_kwargs: Dict[str, Any] = {"use_reentrant": False} if is_torch_version(">=", "1.11.0") else {}
                        
                        # import pdb
                        # #pdb.set_trace()

                        x = torch.utils.checkpoint.checkpoint(
                            create_custom_forward(block),
                            x,
                            e0,
                            seq_lens,
                            grid_sizes,
                            self.freqs,
                            context,
                            context_lens,
                            dtype,
                            t,
                            self.mv_freqs,
                            view_embedding,
                            self.view_embedding_scale,
                            full_ref_length,
                            **ckpt_kwargs,
                        )
                    else:
                        # arguments
                        kwargs = dict(
                            e=e0,
                            seq_lens=seq_lens,
                            grid_sizes=grid_sizes,
                            freqs=self.freqs,
                            context=context,
                            context_lens=context_lens,
                            dtype=dtype,
                            mv_freqs = self.mv_freqs,
                            t=t,
                            view_embedding=view_embedding,
                            view_embedding_scale=self.view_embedding_scale,
                            full_ref_length=full_ref_length,
                        )
                        x = block(x, **kwargs)
                    x = self._apply_occ_side_residual(x, occ_side_tokens, layer_idx)
                    x = self._apply_box_side_residual(x, box_side_tokens, layer_idx)
                    
                if cond_flag:
                    self.teacache.previous_residual_cond = x.cpu() - ori_x if self.teacache.offload else x - ori_x
                else:
                    self.teacache.previous_residual_uncond = x.cpu() - ori_x if self.teacache.offload else x - ori_x
        else:
            for layer_idx, block in enumerate(self.blocks):
                if torch.is_grad_enabled() and self.gradient_checkpointing:

                    def create_custom_forward(module):
                        def custom_forward(*inputs):
                            return module(*inputs)

                        return custom_forward
                    ckpt_kwargs: Dict[str, Any] = {"use_reentrant": False} if is_torch_version(">=", "1.11.0") else {}

                    #pdb.set_trace()
                    
                    x = torch.utils.checkpoint.checkpoint(
                        create_custom_forward(block),
                        x,
                        e0,
                        seq_lens,
                        grid_sizes,
                        self.freqs,
                        context,
                        context_lens,
                        dtype,
                        t,
                        self.mv_freqs,
                        view_embedding,
                        self.view_embedding_scale,
                        full_ref_length,
                        **ckpt_kwargs,
                    )
                else:
                    # arguments
                    kwargs = dict(
                        e=e0,
                        seq_lens=seq_lens,
                        grid_sizes=grid_sizes,
                        freqs=self.freqs,
                        context=context,
                        context_lens=context_lens,
                        dtype=dtype,
                        t=t,
                        mv_freqs=self.mv_freqs,
                        view_embedding=view_embedding,
                        view_embedding_scale=self.view_embedding_scale,
                        full_ref_length=full_ref_length,
                    )
                    x = block(x, **kwargs)
                x = self._apply_occ_side_residual(x, occ_side_tokens, layer_idx)
                x = self._apply_box_side_residual(x, box_side_tokens, layer_idx)

        # pdb.set_trace()
        x = x.to(dtype)
        e = e.to(dtype)

        # head
        if torch.is_grad_enabled() and self.gradient_checkpointing:
            def create_custom_forward(module):
                def custom_forward(*inputs):
                    return module(*inputs)

                return custom_forward
            ckpt_kwargs: Dict[str, Any] = {"use_reentrant": False} if is_torch_version(">=", "1.11.0") else {}
            x = torch.utils.checkpoint.checkpoint(create_custom_forward(self.head), x, e, **ckpt_kwargs)
        else:
            x = self.head(x, e)

        if self.sp_world_size > 1:
            x = self.all_gather(x, dim=1)

        if full_ref_length > 0:
            x = x[:, full_ref_length:]
            grid_sizes = torch.stack([torch.tensor([u[0] - 1, u[1], u[2]]) for u in grid_sizes]).to(grid_sizes.device)

        if subject_ref is not None:
            subject_ref_length = subject_ref.size(1)
            x = x[:, :-subject_ref_length]
            grid_sizes = torch.stack([torch.tensor([u[0] - subject_ref_frames, u[1], u[2]]) for u in grid_sizes]).to(grid_sizes.device)

        # unpatchify
        x = self.unpatchify(x, grid_sizes)
        x = torch.stack(x)
        if self.teacache is not None and cond_flag:
            self.teacache.cnt += 1
            if self.teacache.cnt == self.teacache.num_steps:
                self.teacache.reset()
        return x


    def unpatchify(self, x, grid_sizes):
        r"""
        Reconstruct video tensors from patch embeddings.

        Args:
            x (List[Tensor]):
                List of patchified features, each with shape [L, C_out * prod(patch_size)]
            grid_sizes (Tensor):
                Original spatial-temporal grid dimensions before patching,
                    shape [B, 3] (3 dimensions correspond to F_patches, H_patches, W_patches)

        Returns:
            List[Tensor]:
                Reconstructed video tensors with shape [C_out, F, H / 8, W / 8]
        """

        c = self.out_dim
        out = []
        for u, v in zip(x, grid_sizes.tolist()):
            u = u[:math.prod(v)].view(*v, *self.patch_size, c)
            u = torch.einsum('fhwpqrc->cfphqwr', u)
            u = u.reshape(c, *[i * j for i, j in zip(v, self.patch_size)])
            out.append(u)
        return out

    def init_weights(self):
        r"""
        Initialize model parameters using Xavier initialization.
        """

        # basic init
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # init embeddings
        nn.init.xavier_uniform_(self.patch_embedding.weight.flatten(1))
        for m in self.text_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)
        for m in self.time_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)

        # init output layer
        nn.init.zeros_(self.head.head.weight)

    @classmethod
    def from_pretrained(
        cls, pretrained_model_path, subfolder=None, transformer_additional_kwargs={},
        low_cpu_mem_usage=False, torch_dtype=torch.bfloat16
    ):
        if subfolder is not None:
            pretrained_model_path = os.path.join(pretrained_model_path, subfolder)
        print(f"loaded 3D transformer's pretrained weights from {pretrained_model_path} ...")

        config_file = os.path.join(pretrained_model_path, 'config.json')
        if not os.path.isfile(config_file):
            raise RuntimeError(f"{config_file} does not exist")
        with open(config_file, "r") as f:
            config = json.load(f)

        from diffusers.utils import WEIGHTS_NAME
        model_file = os.path.join(pretrained_model_path, WEIGHTS_NAME)
        model_file_safetensors = model_file.replace(".bin", ".safetensors")

        if "dict_mapping" in transformer_additional_kwargs.keys():
            for key in transformer_additional_kwargs["dict_mapping"]:
                transformer_additional_kwargs[transformer_additional_kwargs["dict_mapping"][key]] = config[key]

        if low_cpu_mem_usage:
            try:
                import re

                from diffusers import __version__ as diffusers_version
                if diffusers_version >= "0.33.0":
                    from diffusers.models.model_loading_utils import \
                        load_model_dict_into_meta
                else:
                    from diffusers.models.modeling_utils import \
                        load_model_dict_into_meta
                from diffusers.utils import is_accelerate_available
                if is_accelerate_available():
                    import accelerate
                
                # Instantiate model with empty weights
                with accelerate.init_empty_weights():
                    model = cls.from_config(config, **transformer_additional_kwargs)

                param_device = "cpu"
                if os.path.exists(model_file):
                    state_dict = torch.load(model_file, map_location="cpu")
                elif os.path.exists(model_file_safetensors):
                    from safetensors.torch import load_file, safe_open
                    state_dict = load_file(model_file_safetensors)
                else:
                    from safetensors.torch import load_file, safe_open
                    model_files_safetensors = glob.glob(os.path.join(pretrained_model_path, "*.safetensors"))
                    state_dict = {}
                    print(model_files_safetensors)
                    for _model_file_safetensors in model_files_safetensors:
                        _state_dict = load_file(_model_file_safetensors)
                        for key in _state_dict:
                            state_dict[key] = _state_dict[key]

                if diffusers_version >= "0.33.0":
                    # Diffusers has refactored `load_model_dict_into_meta` since version 0.33.0 in this commit:
                    # https://github.com/huggingface/diffusers/commit/f5929e03060d56063ff34b25a8308833bec7c785.
                    load_model_dict_into_meta(
                        model,
                        state_dict,
                        dtype=torch_dtype,
                        model_name_or_path=pretrained_model_path,
                    )
                else:
                    model._convert_deprecated_attention_blocks(state_dict)
                    # move the params from meta device to cpu
                    missing_keys = set(model.state_dict().keys()) - set(state_dict.keys())
                    if len(missing_keys) > 0:
                        raise ValueError(
                            f"Cannot load {cls} from {pretrained_model_path} because the following keys are"
                            f" missing: \n {', '.join(missing_keys)}. \n Please make sure to pass"
                            " `low_cpu_mem_usage=False` and `device_map=None` if you want to randomly initialize"
                            " those weights or else make sure your checkpoint file is correct."
                        )

                    unexpected_keys = load_model_dict_into_meta(
                        model,
                        state_dict,
                        device=param_device,
                        dtype=torch_dtype,
                        model_name_or_path=pretrained_model_path,
                    )

                    if cls._keys_to_ignore_on_load_unexpected is not None:
                        for pat in cls._keys_to_ignore_on_load_unexpected:
                            unexpected_keys = [k for k in unexpected_keys if re.search(pat, k) is None]

                    if len(unexpected_keys) > 0:
                        print(
                            f"Some weights of the model checkpoint were not used when initializing {cls.__name__}: \n {[', '.join(unexpected_keys)]}"
                        )
                
                return model
            except Exception as e:
                print(
                    f"The low_cpu_mem_usage mode is not work because {e}. Use low_cpu_mem_usage=False instead."
                )
        
        model = cls.from_config(config, **transformer_additional_kwargs)
        if os.path.exists(model_file):
            state_dict = torch.load(model_file, map_location="cpu")
        elif os.path.exists(model_file_safetensors):
            from safetensors.torch import load_file, safe_open
            state_dict = load_file(model_file_safetensors)
        else:
            from safetensors.torch import load_file, safe_open
            model_files_safetensors = glob.glob(os.path.join(pretrained_model_path, "*.safetensors"))
            state_dict = {}
            for _model_file_safetensors in model_files_safetensors:
                _state_dict = load_file(_model_file_safetensors)
                for key in _state_dict:
                    state_dict[key] = _state_dict[key]
        
        if model.state_dict()['patch_embedding.weight'].size() != state_dict['patch_embedding.weight'].size():
            model.state_dict()['patch_embedding.weight'][:, :state_dict['patch_embedding.weight'].size()[1], :, :] = state_dict['patch_embedding.weight'][:, :model.state_dict()['patch_embedding.weight'].size()[1], :, :]
            model.state_dict()['patch_embedding.weight'][:, state_dict['patch_embedding.weight'].size()[1]:, :, :] = 0
            state_dict['patch_embedding.weight'] = model.state_dict()['patch_embedding.weight']
        
        tmp_state_dict = {} 
        for key in state_dict:
            if key.startswith("lora_network."):
                continue
            if key in model.state_dict().keys() and model.state_dict()[key].size() == state_dict[key].size():
                tmp_state_dict[key] = state_dict[key]
            else:
                print(key, "Size don't match, skip")
                
        state_dict = tmp_state_dict

        m, u = model.load_state_dict(state_dict, strict=False)
        print(f"### missing keys: {len(m)}; \n### unexpected keys: {len(u)};")
        print(m)
        
        params = [p.numel() if "." in n else 0 for n, p in model.named_parameters()]
        print(f"### All Parameters: {sum(params) / 1e6} M")

        params = [p.numel() if "attn1." in n else 0 for n, p in model.named_parameters()]
        print(f"### attn1 Parameters: {sum(params) / 1e6} M")
        
        model = model.to(torch_dtype)
        return model


class Wan2_2Transformer3DModel(WanTransformer3DModel):
    r"""
    Wan diffusion backbone supporting both text-to-video and image-to-video.
    """

    # ignore_for_config = [
    #     'patch_size', 'cross_attn_norm', 'qk_norm', 'text_dim', 'window_size'
    # ]
    # _no_split_modules = ['WanAttentionBlock']
    _supports_gradient_checkpointing = True
    
    def __init__(
        self,
        model_type='t2v',
        patch_size=(1, 2, 2),
        text_len=512,
        in_dim=16,
        dim=2048,
        ffn_dim=8192,
        freq_dim=256,
        text_dim=4096,
        out_dim=16,
        num_heads=16,
        num_layers=32,
        window_size=(-1, -1),
        qk_norm=True,
        cross_attn_norm=True,
        eps=1e-6,
        in_channels=16,
        hidden_size=2048,
        add_control_adapter=False,
        in_dim_control_adapter=24,
        downscale_factor_control_adapter=8,
        add_ref_conv=False,
        in_dim_ref_conv=16,
        add_ref_clip_context=False,
        add_occ_full_ref=False,
        add_occ_context_adapter=False,
        occ_context_tokens=64,
        occ_context_hidden_dim=1024,
        occ_context_clip_dim=1280,
        occ_context_dropout=0.0,
        add_occ_side_adapter=False,
        occ_side_width=320,
        occ_side_num_blocks=4,
        occ_side_layers=(0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 31),
        occ_condition_scale=1.0,
        occ_side_sanitize_grad=False,
        occ_side_grad_clip_value=1.0,
        occ_side_checkpointing=False,
        add_box_side_adapter=False,
        box_side_width=320,
        box_side_num_blocks=4,
        box_side_layers=(0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 31),
        box_condition_scale=1.0,
        box_side_sanitize_grad=False,
        box_side_grad_clip_value=1.0,
        box_side_checkpointing=False,
        enable_cross_view_attn=False,
        enable_view_embedding=False,
        view_embedding_scale=1.0,
        cross_view_attn_mode="row",
        cross_view_attn_every_n=1,
        register_cross_view_use_gate=False,
        register_cross_view_gate_init=1e-3,
        register_cross_view_with_ffn=True,
        add_learnable_full_ref=False,
        learnable_full_ref_base_height=22,
        learnable_full_ref_base_width=40,
        learnable_full_ref_init_std=1e-3,
        learnable_full_ref_scale=1.0,
        num_camera_views=6,
    ):
        r"""
        Initialize the diffusion model backbone.
        Args:
            model_type (`str`, *optional*, defaults to 't2v'):
                Model variant - 't2v' (text-to-video) or 'i2v' (image-to-video)
            patch_size (`tuple`, *optional*, defaults to (1, 2, 2)):
                3D patch dimensions for video embedding (t_patch, h_patch, w_patch)
            text_len (`int`, *optional*, defaults to 512):
                Fixed length for text embeddings
            in_dim (`int`, *optional*, defaults to 16):
                Input video channels (C_in)
            dim (`int`, *optional*, defaults to 2048):
                Hidden dimension of the transformer
            ffn_dim (`int`, *optional*, defaults to 8192):
                Intermediate dimension in feed-forward network
            freq_dim (`int`, *optional*, defaults to 256):
                Dimension for sinusoidal time embeddings
            text_dim (`int`, *optional*, defaults to 4096):
                Input dimension for text embeddings
            out_dim (`int`, *optional*, defaults to 16):
                Output video channels (C_out)
            num_heads (`int`, *optional*, defaults to 16):
                Number of attention heads
            num_layers (`int`, *optional*, defaults to 32):
                Number of transformer blocks
            window_size (`tuple`, *optional*, defaults to (-1, -1)):
                Window size for local attention (-1 indicates global attention)
            qk_norm (`bool`, *optional*, defaults to True):
                Enable query/key normalization
            cross_attn_norm (`bool`, *optional*, defaults to False):
                Enable cross-attention normalization
            eps (`float`, *optional*, defaults to 1e-6):
                Epsilon value for normalization layers
        """
        super().__init__(
            model_type=model_type,
            patch_size=patch_size,
            text_len=text_len,
            in_dim=in_dim,
            dim=dim,
            ffn_dim=ffn_dim,
            freq_dim=freq_dim,
            text_dim=text_dim,
            out_dim=out_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            window_size=window_size,
            qk_norm=qk_norm,
            cross_attn_norm=cross_attn_norm,
            eps=eps,
            in_channels=in_channels,
            hidden_size=hidden_size,
            add_control_adapter=add_control_adapter,
            in_dim_control_adapter=in_dim_control_adapter,
            downscale_factor_control_adapter=downscale_factor_control_adapter,
            add_ref_conv=add_ref_conv,
            in_dim_ref_conv=in_dim_ref_conv,
            add_ref_clip_context=add_ref_clip_context,
            add_occ_full_ref=add_occ_full_ref,
            add_occ_context_adapter=add_occ_context_adapter,
            occ_context_tokens=occ_context_tokens,
            occ_context_hidden_dim=occ_context_hidden_dim,
            occ_context_clip_dim=occ_context_clip_dim,
            occ_context_dropout=occ_context_dropout,
            add_occ_side_adapter=add_occ_side_adapter,
            occ_side_width=occ_side_width,
            occ_side_num_blocks=occ_side_num_blocks,
            occ_side_layers=occ_side_layers,
            occ_condition_scale=occ_condition_scale,
            occ_side_sanitize_grad=occ_side_sanitize_grad,
            occ_side_grad_clip_value=occ_side_grad_clip_value,
            occ_side_checkpointing=occ_side_checkpointing,
            add_box_side_adapter=add_box_side_adapter,
            box_side_width=box_side_width,
            box_side_num_blocks=box_side_num_blocks,
            box_side_layers=box_side_layers,
            box_condition_scale=box_condition_scale,
            box_side_sanitize_grad=box_side_sanitize_grad,
            box_side_grad_clip_value=box_side_grad_clip_value,
            box_side_checkpointing=box_side_checkpointing,
            enable_cross_view_attn=enable_cross_view_attn,
            enable_view_embedding=enable_view_embedding,
            view_embedding_scale=view_embedding_scale,
            cross_view_attn_mode=cross_view_attn_mode,
            cross_view_attn_every_n=cross_view_attn_every_n,
            register_cross_view_use_gate=register_cross_view_use_gate,
            register_cross_view_gate_init=register_cross_view_gate_init,
            register_cross_view_with_ffn=register_cross_view_with_ffn,
            add_learnable_full_ref=add_learnable_full_ref,
            learnable_full_ref_base_height=learnable_full_ref_base_height,
            learnable_full_ref_base_width=learnable_full_ref_base_width,
            learnable_full_ref_init_std=learnable_full_ref_init_std,
            learnable_full_ref_scale=learnable_full_ref_scale,
            num_camera_views=num_camera_views,
            cross_attn_type="cross_attn"
        )
        
        if hasattr(self, "img_emb") and not (add_ref_clip_context or add_occ_context_adapter):
            del self.img_emb
