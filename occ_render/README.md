# Exo2World Video Pipeline

This directory contains the Wan2.2-Fun-Control data, training, and inference
implementation used by Exo2World. Start with the repository-level
[README](../README.md) and the [architecture document](../docs/architecture.md).

## Supported Public Entrypoints

| Task | Entrypoint |
| --- | --- |
| Prepare RGB/OCC/Box conditions | `data_processing/prepare_condition_dataset.py` |
| Audit a condition dataset | `data_processing/audit_condition_dataset.py` |
| Stage 1/2 training | `scripts/wan2.2_fun/train_occ_box_two_stage.sh` |
| Direct training configuration | `scripts/wan2.2_fun/train_occ_box_prompt_side_adapter.sh` |
| Check VAE reconstruction ceiling | `scripts/wan2.2_fun/audit_vae_roundtrip.py` |
| Inference | `examples/wan2.2_fun/predict_occ_side_adapter.py` |

Cluster-specific Slurm jobs, storage paths, and experiment IDs are not public
entrypoints.

## Installation

Install a CUDA-compatible PyTorch build first, then:

```bash
pip install -r requirements.txt
pip install -e .
pip install ../occ_rasterizer/diff-gaussian-rasterization
```

The default model configuration is:

```text
config/wan2.2/wan_civitai_5b.yaml
```

The upstream base model must be obtained separately and passed through
`MODEL_NAME` or `--base_model_path`.

## Data Preparation

Production four-view conditions are generated directly at 1280 x 704:

```bash
python data_processing/prepare_condition_dataset.py \
  --mode single_frame \
  --dataset_path /path/to/Exo2World-Dataset \
  --eval_mode train \
  --final_output_name videos_train_single_frame_occ_box_1280x704 \
  --camera_names CAM_FRONT,CAM_RIGHT,CAM_BACK,CAM_LEFT \
  --coarse_origin -64 -64 -6 \
  --coarse_res 0.1 0.1 0.1 \
  --width 1280 \
  --height 704
```

The output metadata must declare one consistent camera order and reference RGB,
Semantic OCC, and Box Gaussian for every camera. Validate it before training:

```bash
python data_processing/audit_condition_dataset.py \
  --root /path/to/conditions \
  --meta /path/to/conditions/meta_single_frame_occ_box_prompt.json \
  --min-frames 37 \
  --split-file /path/to/Exo2World-Dataset/v1.0-trainval/split.json \
  --allowed-splits train,val \
  --grid-output /path/to/audits/train_first_frame_grid.jpg
```

The command verifies split membership and writes a grid for manual geometric
alignment review. Passing the command does not by itself certify visual
alignment; inspect the saved grid before training.

See [Data Contract](../docs/data-contract.md) for required fields and split
rules.

## Two-Stage Training

The wrapper resolves common defaults and prints the effective stage topology
before launching `train_control.py`.

### Common Defaults

```text
TRAIN_MODE=control
FIX_SAMPLE_HEIGHT=704
FIX_SAMPLE_WIDTH=1280
NUM_CAMERA_VIEWS=4
MIXED_PRECISION=bf16
TRAIN_BATCH_SIZE=1
NUM_PROCESSES=8
OCC_SIDE_WIDTH=640
OCC_SIDE_NUM_BLOCKS=8
BOX_SIDE_WIDTH=640
BOX_SIDE_NUM_BLOCKS=8
ENABLE_CROSS_VIEW_ATTN=1
CROSS_VIEW_ATTN_MODE=register
CROSS_VIEW_ATTN_EVERY_N=2
REGISTER_CROSS_VIEW_USE_GATE=0
ENABLE_VIEW_EMBEDDING=0
FINETUNE_TYPE=lora
LORA_RANK=32
LORA_ALPHA=64
LORA_DROPOUT=0.05
```

### Stage 1

```text
VIDEO_SAMPLE_N_FRAMES=37
VIDEO_SAMPLE_STRIDE=2
GRADIENT_ACCUMULATION_STEPS=2
FREEZE_SIDE_ADAPTERS=0
TRAIN_LEARNABLE_FULL_REF=1
TRAIN_CROSS_VIEW_NATIVE=1
LORA_TARGET_NAME=self_attn
```

```bash
STAGE=stage1 \
MODEL_NAME=/path/to/Wan2.2-Fun-5B-Control \
DATASET_NAME=/path/to/train-conditions \
DATASET_META_NAME=/path/to/train-conditions/meta_single_frame_occ_box_prompt.json \
OUTPUT_DIR=/path/to/experiments/stage1 \
MAX_TRAIN_STEPS=12000 \
CHECKPOINTING_STEPS=500 \
bash scripts/wan2.2_fun/train_occ_box_two_stage.sh
```

### Stage 2

```text
VIDEO_SAMPLE_N_FRAMES=81
VIDEO_SAMPLE_STRIDE=1
GRADIENT_ACCUMULATION_STEPS=1
FREEZE_SIDE_ADAPTERS=1
TRAIN_LEARNABLE_FULL_REF=0
TRAIN_CROSS_VIEW_NATIVE=0
LORA_TARGET_NAME=self_attn,register_cross_view_block.attn,ffn
LORA_SKIP_NAME=side_adapter,register_cross_view_block.ffn
STRICT_LORA_ONLY_TRAINABLES=1
```

```bash
STAGE=stage2 \
MODEL_NAME=/path/to/Wan2.2-Fun-5B-Control \
DATASET_NAME=/path/to/train-conditions \
DATASET_META_NAME=/path/to/train-conditions/meta_single_frame_occ_box_prompt.json \
STAGE1_CHECKPOINT_DIR=/path/to/experiments/stage1/checkpoint-8000 \
OUTPUT_DIR=/path/to/experiments/stage2 \
MAX_TRAIN_STEPS=8000 \
CHECKPOINTING_STEPS=500 \
bash scripts/wan2.2_fun/train_occ_box_two_stage.sh
```

`TRAIN_CROSS_VIEW_NATIVE=0` freezes native register cross-view weights but keeps
the module active in the forward pass. Stage 2 updates its attention through
LoRA.

### Optional Detail Ablation

`STAGE=stage_detail` freezes structure control and trains LoRA on
`self_attn,cross_attn,ffn`. It is maintained for controlled experiments, not as
the default quality-improvement claim. Use held-out data to determine whether it
helps.

## Inference

```bash
python examples/wan2.2_fun/predict_occ_side_adapter.py \
  --base_model_path /path/to/Wan2.2-Fun-5B-Control \
  --transformer_path /path/to/checkpoint/transformer \
  --lora_path /path/to/checkpoint/lora.safetensors \
  --condition_dir /path/to/test-conditions \
  --meta_path /path/to/test-conditions/meta_single_frame_occ_box_prompt.json \
  --condition_prefix SEMANTIC \
  --box_condition_prefix BOX_GAUSSIAN_NUSC_FRONTNESS \
  --camera_names CAM_FRONT,CAM_RIGHT,CAM_BACK,CAM_LEFT \
  --sample_idx 0 \
  --video_length 81 \
  --height 704 \
  --width 1280 \
  --num_inference_steps 50 \
  --guidance_scale 5.0 \
  --shift 5.0 \
  --dtype bf16 \
  --save_path samples/exo2world_test
```

Do not override LoRA targets, cross-view settings, or learnable `full_ref`
topology without matching the checkpoint. The predictor reads compatible values
from checkpoint metadata when available.

## Checkpoint and Input Audits

Before interpreting results:

1. Confirm checkpoint shards are complete and non-empty.
2. Confirm missing/unexpected key reports are understood.
3. Inspect `debug_inputs.png` for RGB/OCC/Box alignment.
4. Decode every per-view output and verify frame count.
5. Compare checkpoints with the same sample, seed, prompt, denoise schedule, and
   guidance.

## Tests

Pure utility tests:

```bash
python -m unittest discover -s tests -v
```

Full preprocessing and training smokes require licensed data, model weights,
CUDA, and the Gaussian rasterizer extension.
