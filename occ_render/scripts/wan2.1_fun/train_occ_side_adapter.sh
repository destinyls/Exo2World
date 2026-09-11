#!/usr/bin/env bash
set -euo pipefail

export MODEL_NAME="${MODEL_NAME:-models/Diffusion_Transformer/Wan2.1-Fun-V1.1-1.3B-Control}"
export DATASET_NAME="${DATASET_NAME:-data/videos_train}"
export DATASET_META_NAME="${DATASET_META_NAME:-data/videos_train/meta.json}"

MIXED_PRECISION="${MIXED_PRECISION:-bf16}"
DEEPSPEED_CONFIG_FILE="${DEEPSPEED_CONFIG_FILE:-config/zero_stage2_config.json}"
OUTPUT_DIR="${OUTPUT_DIR:-model_training_occ_side_adapter}"
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-200}"
CHECKPOINTING_STEPS="${CHECKPOINTING_STEPS:-100}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-1}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-2}"
DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-2}"
VIDEO_SAMPLE_N_FRAMES="${VIDEO_SAMPLE_N_FRAMES:-37}"
MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-2345}"
NUM_PROCESSES="${NUM_PROCESSES:-8}"
USE_DEEPSPEED="${USE_DEEPSPEED:-1}"
MAX_GRAD_NORM="${MAX_GRAD_NORM:-0.5}"
OCC_SIDE_WIDTH="${OCC_SIDE_WIDTH:-640}"
OCC_SIDE_NUM_BLOCKS="${OCC_SIDE_NUM_BLOCKS:-8}"
OCC_SIDE_GRAD_CLIP_VALUE="${OCC_SIDE_GRAD_CLIP_VALUE:-0}"
FINETUNE_TYPE="${FINETUNE_TYPE:-adapter}"
LORA_RANK="${LORA_RANK:-32}"
LORA_ALPHA="${LORA_ALPHA:-32}"
LORA_DROPOUT="${LORA_DROPOUT:-0.05}"
LORA_LEARNING_RATE="${LORA_LEARNING_RATE:-1e-4}"
LORA_WEIGHT_DECAY="${LORA_WEIGHT_DECAY:-0.0}"
LORA_SKIP_NAME="${LORA_SKIP_NAME:-side_adapter}"
TEXT_DROP_RATIO="${TEXT_DROP_RATIO:-0.1}"
LOG_PROMPT_MAX_CHARS="${LOG_PROMPT_MAX_CHARS:-120}"

EXTRA_ARGS=()
LAUNCH_ARGS=()
TRAIN_ARGS=()
SAMPLING_ARGS=()
CHECKPOINT_ARGS=()

if [[ "${USE_DEEPSPEED}" == "1" ]]; then
  LAUNCH_ARGS+=(
    --use_deepspeed
    --deepspeed_config_file "${DEEPSPEED_CONFIG_FILE}"
    --deepspeed_multinode_launcher standard
  )
  TRAIN_ARGS+=(--use_deepspeed)
fi
if [[ "${OCC_SIDE_VAE_FP32:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--occ_side_vae_fp32)
fi
if [[ "${DEBUG_NONFINITE:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--debug_nonfinite)
fi
if [[ "${DDP_FIND_UNUSED_PARAMETERS:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--ddp_find_unused_parameters)
fi
if [[ "${ALLOW_TF32:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--allow_tf32)
fi
if [[ "${OCC_SIDE_SANITIZE_GRAD:-1}" == "1" ]]; then
  EXTRA_ARGS+=(--occ_side_sanitize_grad)
fi
if [[ "${CONTROL_BOX_SIDE_ADAPTER:-0}" == "1" ]]; then
  EXTRA_ARGS+=(
    --control_box_side_adapter
    --box_control_prefix="${BOX_CONTROL_PREFIX:-BOX_GAUSSIAN_OCC005}"
    --box_condition_scale="${BOX_CONDITION_SCALE:-1.0}"
    --box_condition_dropout="${BOX_CONDITION_DROPOUT:-0.0}"
    --box_side_width="${BOX_SIDE_WIDTH:-${OCC_SIDE_WIDTH}}"
    --box_side_num_blocks="${BOX_SIDE_NUM_BLOCKS:-${OCC_SIDE_NUM_BLOCKS}}"
    --box_side_layers="${BOX_SIDE_LAYERS:-${OCC_SIDE_LAYERS:-0,3,6,9,12,15,18,21,24,27,30,31}}"
    --box_side_grad_clip_value="${BOX_SIDE_GRAD_CLIP_VALUE:-${OCC_SIDE_GRAD_CLIP_VALUE}}"
    --box_latent_clip_value="${BOX_LATENT_CLIP_VALUE:-10.0}"
  )
fi
if [[ "${BOX_SIDE_SANITIZE_GRAD:-${OCC_SIDE_SANITIZE_GRAD:-1}}" == "1" ]]; then
  EXTRA_ARGS+=(--box_side_sanitize_grad)
fi
if [[ "${BOX_SIDE_VAE_FP32:-${OCC_SIDE_VAE_FP32:-0}}" == "1" ]]; then
  EXTRA_ARGS+=(--box_side_vae_fp32)
fi
if [[ -n "${TRANSFORMER_PATH:-}" ]]; then
  EXTRA_ARGS+=(--transformer_path="${TRANSFORMER_PATH}")
fi
if [[ -n "${VAE_PATH:-}" ]]; then
  EXTRA_ARGS+=(--vae_path="${VAE_PATH}")
fi
if [[ -n "${LORA_PATH:-}" ]]; then
  EXTRA_ARGS+=(--lora_path="${LORA_PATH}")
fi
if [[ "${SKIP_FINAL_CHECKPOINT:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--skip_final_checkpoint)
fi
if [[ "${ENABLE_TEXT_ENCODER_IN_DATALOADER:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--enable_text_encoder_in_dataloader)
fi
if [[ "${UNIFORM_SAMPLING:-1}" == "1" ]]; then
  SAMPLING_ARGS+=(--uniform_sampling)
fi
if [[ "${GRADIENT_CHECKPOINTING:-1}" == "1" ]]; then
  CHECKPOINT_ARGS+=(--gradient_checkpointing)
fi

accelerate launch \
  --mixed_precision="${MIXED_PRECISION}" \
  --num_processes="${NUM_PROCESSES}" \
  --num_machines=1 \
  --main_process_port="${MAIN_PROCESS_PORT}" \
  "${LAUNCH_ARGS[@]}" \
  scripts/wan2.1_fun/train_control.py \
  --config_path="config/wan2.1/wan_civitai.yaml" \
  --pretrained_model_name_or_path="${MODEL_NAME}" \
  --train_data_dir="${DATASET_NAME}" \
  --train_data_meta="${DATASET_META_NAME}" \
  --image_sample_size=1024 \
  --video_sample_size=512 \
  --token_sample_size=512 \
  --video_sample_stride=2 \
  --video_sample_n_frames="${VIDEO_SAMPLE_N_FRAMES}" \
  --train_batch_size="${TRAIN_BATCH_SIZE}" \
  --video_repeat=1 \
  --gradient_accumulation_steps="${GRADIENT_ACCUMULATION_STEPS}" \
  --dataloader_num_workers="${DATALOADER_NUM_WORKERS}" \
  --text_drop_ratio="${TEXT_DROP_RATIO}" \
  --log_prompt_max_chars="${LOG_PROMPT_MAX_CHARS}" \
  --num_train_epochs=100 \
  --max_train_steps="${MAX_TRAIN_STEPS}" \
  --checkpointing_steps="${CHECKPOINTING_STEPS}" \
  --learning_rate=2e-5 \
  --lr_scheduler="constant_with_warmup" \
  --lr_warmup_steps=100 \
  --seed=42 \
  --output_dir="${OUTPUT_DIR}" \
  "${CHECKPOINT_ARGS[@]}" \
  --mixed_precision="${MIXED_PRECISION}" \
  --adam_weight_decay=3e-2 \
  --adam_epsilon="${ADAM_EPSILON:-1e-8}" \
  --vae_mini_batch=1 \
  --max_grad_norm="${MAX_GRAD_NORM}" \
  --fix_sample_size 256 512 \
  --training_with_video_token_length \
  --enable_bucket \
  "${SAMPLING_ARGS[@]}" \
  --low_vram \
  "${TRAIN_ARGS[@]}" \
  --train_mode="control" \
  --control_occ_side_adapter \
  --finetune_type="${FINETUNE_TYPE}" \
  --lora_rank="${LORA_RANK}" \
  --lora_alpha="${LORA_ALPHA}" \
  --lora_dropout="${LORA_DROPOUT}" \
  --lora_learning_rate="${LORA_LEARNING_RATE}" \
  --lora_weight_decay="${LORA_WEIGHT_DECAY}" \
  --lora_skip_name="${LORA_SKIP_NAME}" \
  --occ_condition_scale="${OCC_CONDITION_SCALE:-1.0}" \
  --occ_side_width="${OCC_SIDE_WIDTH}" \
  --occ_side_num_blocks="${OCC_SIDE_NUM_BLOCKS}" \
  --occ_side_layers="${OCC_SIDE_LAYERS:-0,3,6,9,12,15,18,21,24,27,30,31}" \
  --occ_side_grad_clip_value="${OCC_SIDE_GRAD_CLIP_VALUE}" \
  --occ_latent_clip_value="${OCC_LATENT_CLIP_VALUE:-10.0}" \
  "${EXTRA_ARGS[@]}"
