#!/usr/bin/env bash
set -euo pipefail

export MODEL_NAME="${MODEL_NAME:-models/Diffusion_Transformer/Wan2.2-Fun-5B-Control}"
export DATASET_NAME="${DATASET_NAME:?Set DATASET_NAME to the intended condition dataset}"
export DATASET_META_NAME="${DATASET_META_NAME:?Set DATASET_META_NAME to its explicit metadata file}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

CONFIG_PATH="${CONFIG_PATH:-config/wan2.2/wan_civitai_5b.yaml}"
MIXED_PRECISION="${MIXED_PRECISION:-bf16}"
DEEPSPEED_CONFIG_FILE="${DEEPSPEED_CONFIG_FILE:-config/zero_stage2_config.json}"
OUTPUT_DIR="${OUTPUT_DIR:-model_training_wan22_fun_control_occ_box_lora_37f}"
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-200}"
CHECKPOINTING_STEPS="${CHECKPOINTING_STEPS:-100}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-1}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-2}"
DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-2}"
DATALOADER_PREFETCH_FACTOR="${DATALOADER_PREFETCH_FACTOR:-2}"
DATALOADER_PIN_MEMORY="${DATALOADER_PIN_MEMORY:-1}"
VIDEO_SAMPLE_N_FRAMES="${VIDEO_SAMPLE_N_FRAMES:-37}"
VIDEO_SAMPLE_STRIDE="${VIDEO_SAMPLE_STRIDE:-2}"
FIX_SAMPLE_HEIGHT="${FIX_SAMPLE_HEIGHT:-704}"
FIX_SAMPLE_WIDTH="${FIX_SAMPLE_WIDTH:-1280}"
MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-2345}"
NUM_PROCESSES="${NUM_PROCESSES:-8}"
USE_DEEPSPEED="${USE_DEEPSPEED:-0}"
MAX_GRAD_NORM="${MAX_GRAD_NORM:-0.5}"
LEARNING_RATE="${LEARNING_RATE:-2e-5}"
LR_WARMUP_STEPS="${LR_WARMUP_STEPS:-100}"
ADAM_WEIGHT_DECAY="${ADAM_WEIGHT_DECAY:-3e-2}"
ADAM_EPSILON="${ADAM_EPSILON:-1e-8}"
FINETUNE_TYPE="${FINETUNE_TYPE:-lora}"
LORA_RANK="${LORA_RANK:-16}"
LORA_ALPHA="${LORA_ALPHA:-16}"
LORA_DROPOUT="${LORA_DROPOUT:-0.05}"
LORA_LEARNING_RATE="${LORA_LEARNING_RATE:-1e-4}"
LORA_WEIGHT_DECAY="${LORA_WEIGHT_DECAY:-0.0}"
LORA_TARGET_NAME="${LORA_TARGET_NAME:-self_attn}"
LORA_SKIP_NAME="${LORA_SKIP_NAME:-ffn,side_adapter,cross_view_attn}"
TEXT_DROP_RATIO="${TEXT_DROP_RATIO:-0.1}"
LOG_PROMPT_MAX_CHARS="${LOG_PROMPT_MAX_CHARS:-160}"
MAX_TRAIN_SAMPLES="${MAX_TRAIN_SAMPLES:-}"
TRAIN_SAMPLE_INDICES="${TRAIN_SAMPLE_INDICES:-}"
TRAIN_SAMPLING_START_INDEX="${TRAIN_SAMPLING_START_INDEX:-0}"
TRAIN_SAMPLING_STEPS="${TRAIN_SAMPLING_STEPS:-1000}"

EXTRA_ARGS=()
LAUNCH_ARGS=()
TRAIN_ARGS=()
SAMPLING_ARGS=()
CHECKPOINT_ARGS=()
DATALOADER_ARGS=()

if [[ "${USE_DEEPSPEED}" == "1" ]]; then
  LAUNCH_ARGS+=(
    --use_deepspeed
    --deepspeed_config_file "${DEEPSPEED_CONFIG_FILE}"
    --deepspeed_multinode_launcher standard
  )
  TRAIN_ARGS+=(--use_deepspeed)
fi
if [[ "${DDP_FIND_UNUSED_PARAMETERS:-1}" == "1" ]]; then
  EXTRA_ARGS+=(--ddp_find_unused_parameters)
fi
if [[ "${ALLOW_TF32:-1}" == "1" ]]; then
  EXTRA_ARGS+=(--allow_tf32)
fi
if [[ "${DEBUG_NONFINITE:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--debug_nonfinite)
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
if [[ -n "${DATALOADER_PREFETCH_FACTOR}" ]]; then
  DATALOADER_ARGS+=(--dataloader_prefetch_factor="${DATALOADER_PREFETCH_FACTOR}")
fi
if [[ "${DATALOADER_PIN_MEMORY}" == "1" ]]; then
  DATALOADER_ARGS+=(--dataloader_pin_memory)
fi

accelerate launch \
  --mixed_precision="${MIXED_PRECISION}" \
  --num_processes="${NUM_PROCESSES}" \
  --num_machines=1 \
  --main_process_port="${MAIN_PROCESS_PORT}" \
  "${LAUNCH_ARGS[@]}" \
  scripts/wan2.2_fun/train_control.py \
  --config_path="${CONFIG_PATH}" \
  --transformer_class="Wan2_2Transformer3DModel" \
  --vae_class="AutoencoderKLWan3_8" \
  --pretrained_model_name_or_path="${MODEL_NAME}" \
  --train_data_dir="${DATASET_NAME}" \
  --train_data_meta="${DATASET_META_NAME}" \
  --image_sample_size="${FIX_SAMPLE_WIDTH}" \
  --video_sample_size="${FIX_SAMPLE_WIDTH}" \
  --token_sample_size=512 \
  --video_sample_stride="${VIDEO_SAMPLE_STRIDE}" \
  --video_sample_n_frames="${VIDEO_SAMPLE_N_FRAMES}" \
  ${MAX_TRAIN_SAMPLES:+--max_train_samples="${MAX_TRAIN_SAMPLES}"} \
  ${TRAIN_SAMPLE_INDICES:+--train_sample_indices="${TRAIN_SAMPLE_INDICES}"} \
  --train_batch_size="${TRAIN_BATCH_SIZE}" \
  --video_repeat=1 \
  --gradient_accumulation_steps="${GRADIENT_ACCUMULATION_STEPS}" \
  --dataloader_num_workers="${DATALOADER_NUM_WORKERS}" \
  "${DATALOADER_ARGS[@]}" \
  --text_drop_ratio="${TEXT_DROP_RATIO}" \
  --log_prompt_max_chars="${LOG_PROMPT_MAX_CHARS}" \
  --num_train_epochs=100 \
  --max_train_steps="${MAX_TRAIN_STEPS}" \
  --checkpointing_steps="${CHECKPOINTING_STEPS}" \
  --learning_rate="${LEARNING_RATE}" \
  --lr_scheduler="constant_with_warmup" \
  --lr_warmup_steps="${LR_WARMUP_STEPS}" \
  --seed=42 \
  --output_dir="${OUTPUT_DIR}" \
  "${CHECKPOINT_ARGS[@]}" \
  --mixed_precision="${MIXED_PRECISION}" \
  --adam_weight_decay="${ADAM_WEIGHT_DECAY}" \
  --adam_epsilon="${ADAM_EPSILON}" \
  --vae_mini_batch=1 \
  --max_grad_norm="${MAX_GRAD_NORM}" \
  --fix_sample_size "${FIX_SAMPLE_HEIGHT}" "${FIX_SAMPLE_WIDTH}" \
  --training_with_video_token_length \
  --enable_bucket \
  "${SAMPLING_ARGS[@]}" \
  --train_sampling_start_index="${TRAIN_SAMPLING_START_INDEX}" \
  --train_sampling_steps="${TRAIN_SAMPLING_STEPS}" \
  --low_vram \
  "${TRAIN_ARGS[@]}" \
  --train_mode="control" \
  --finetune_type="${FINETUNE_TYPE}" \
  --lora_rank="${LORA_RANK}" \
  --lora_alpha="${LORA_ALPHA}" \
  --lora_dropout="${LORA_DROPOUT}" \
  --lora_learning_rate="${LORA_LEARNING_RATE}" \
  --lora_weight_decay="${LORA_WEIGHT_DECAY}" \
  --lora_target_name="${LORA_TARGET_NAME}" \
  --lora_skip_name="${LORA_SKIP_NAME}" \
  "${EXTRA_ARGS[@]}"
