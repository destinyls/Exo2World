# Architecture

## Scope

Exo2World is a conditional multi-view video generation pipeline. It keeps the
Wan2.2-Fun-5B-Control prior and adds explicit geometry control from Semantic OCC
and Box Gaussian videos plus cross-view information exchange.

## Data Flow

For a batch with `B` scenes, `V` cameras, and `F` RGB frames:

```text
RGB pixel values:       [B, V, 3, F, H, W]
Semantic OCC values:    [B, V, 3, F, H, W]
Box Gaussian values:    [B, V, 3, F, H, W]
```

The camera dimension is flattened before VAE encoding:

```text
[B, V, 3, F, H, W] -> [B*V, 3, F, H, W]
```

The Wan VAE produces the target, OCC, and Box latent streams. OCC and Box
latents are processed by independent side adapters. Their residuals are
injected into configured Transformer blocks; they are not concatenated into a
single 48-channel input.

## Structural Control

The default adapters are symmetric:

```text
OCC_SIDE_WIDTH=640
OCC_SIDE_NUM_BLOCKS=8
BOX_SIDE_WIDTH=640
BOX_SIDE_NUM_BLOCKS=8
```

Separate branches let an ablation disable OCC or Box without changing the other
condition's input statistics. Side gates control residual strength. Training
and inference must load the same branch configuration.

## Register Cross-View Attention

Each view owns a learnable `full_ref` token grid. These tokens participate in
the normal DiT self-attention stream and persist across blocks. At configured
intervals, register tokens from all views are gathered, updated by a dedicated
cross-view block, and returned to their original view streams.

```text
per-view stream: [register tokens, video tokens]
                         |
                         +-> gather registers across V
                             -> register cross-view attention
                             -> scatter registers back to V
```

The default configuration is:

```text
ENABLE_CROSS_VIEW_ATTN=1
CROSS_VIEW_ATTN_MODE=register
CROSS_VIEW_ATTN_EVERY_N=2
REGISTER_CROSS_VIEW_USE_GATE=0
ENABLE_VIEW_EMBEDDING=0
```

`REGISTER_CROSS_VIEW_USE_GATE=0` still uses a residual update; it removes only
the additional learnable scalar gate. View embedding is disabled by default to
avoid introducing an unverified camera identity prior.

## Prompt Path

Scene text is encoded by the Wan text encoder and enters Transformer text
cross-attention. Prompt dropout is applied once per synchronized multi-view
sample, not independently per camera. This preserves one scene description
across all views.

## Training Stages

### Stage 1

- 37 frames, stride 2 by default.
- Train OCC and Box side adapters.
- Train learnable `full_ref` tokens.
- Train native register cross-view modules.
- Train configured Transformer LoRA, normally `self_attn`.

The objective is stable geometry and camera-view layout control.

### Stage 2

- Load a complete Stage 1 checkpoint.
- 81 frames, stride 1 by default.
- Freeze OCC/Box side adapters and native register cross-view weights.
- Train LoRA on `self_attn`, `ffn`, and register cross-view attention.

The objective is long-sequence temporal adaptation without relearning the
structure branches.

### Detail Stage

The optional detail stage trains low-learning-rate LoRA on `self_attn`, text
`cross_attn`, and `ffn` while freezing structure modules. It is an experimental
ablation, not the default path and not evidence of improved perceptual quality
without held-out evaluation.

## Checkpoint Contract

A resumable checkpoint can contain:

```text
checkpoint-N/
├── transformer/
├── lora.safetensors
├── optimizer/scheduler state (when retained)
└── training metadata and sampler state
```

Model-only resume is appropriate when optimizer parameter groups changed. A
full-state resume must validate optimizer, scheduler, sampler, and trainable
parameter topology before use.

## Invariants

The following must match between training and inference:

1. Camera count and order.
2. Spatial resolution and frame count.
3. OCC and Box prefixes.
4. Side-adapter width, depth, and condition scale.
5. Cross-view mode and block interval.
6. LoRA rank, alpha, target modules, and skip modules.
7. Prompt handling and text-drop behavior.
