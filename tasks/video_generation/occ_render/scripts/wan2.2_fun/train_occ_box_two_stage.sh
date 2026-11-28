#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ ! -f "${SCRIPT_DIR}/train_occ_box_prompt_side_adapter.sh" ]]; then
  if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/scripts/wan2.2_fun/train_occ_box_prompt_side_adapter.sh" ]]; then
    SCRIPT_DIR="${SLURM_SUBMIT_DIR}/scripts/wan2.2_fun"
  elif [[ -f "scripts/wan2.2_fun/train_occ_box_prompt_side_adapter.sh" ]]; then
    SCRIPT_DIR="$(pwd)/scripts/wan2.2_fun"
  fi
fi
BASE_TRAIN_SCRIPT="${SCRIPT_DIR}/train_occ_box_prompt_side_adapter.sh"
RUN_TS="${RUN_TS:-$(date +%Y%m%d_%H%M%S)}"
STAGE="${STAGE:-${1:-stage1}}"

export MODEL_NAME="${MODEL_NAME:-models/Diffusion_Transformer/Wan2.2-Fun-5B-Control}"
export DATASET_NAME="${DATASET_NAME:-data/videos_train_single_frame_occ_box_1920x1080}"
export DATASET_META_NAME="${DATASET_META_NAME:-${DATASET_NAME}/meta_single_frame_occ_box_prompt.json}"
export BOX_CONTROL_PREFIX="${BOX_CONTROL_PREFIX:-BOX_GAUSSIAN_NUSC_FRONTNESS}"
export CONFIG_PATH="${CONFIG_PATH:-config/wan2.2/wan_civitai_5b.yaml}"
export TRAIN_MODE="${TRAIN_MODE:-control}"
export CONTROL_REF_IMAGE="${CONTROL_REF_IMAGE:-first_frame}"
export ENABLE_REF_CLIP_CONTEXT="${ENABLE_REF_CLIP_CONTEXT:-0}"
export TEXT_DROP_RATIO="${TEXT_DROP_RATIO:-0.1}"
export FIX_SAMPLE_HEIGHT="${FIX_SAMPLE_HEIGHT:-704}"
export FIX_SAMPLE_WIDTH="${FIX_SAMPLE_WIDTH:-1280}"
export NUM_CAMERA_VIEWS="${NUM_CAMERA_VIEWS:-4}"
export MIXED_PRECISION="${MIXED_PRECISION:-bf16}"
export NUM_PROCESSES="${NUM_PROCESSES:-8}"
export USE_DEEPSPEED="${USE_DEEPSPEED:-0}"
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-1}"
export DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-2}"
export DATALOADER_PREFETCH_FACTOR="${DATALOADER_PREFETCH_FACTOR:-2}"
export DATALOADER_PIN_MEMORY="${DATALOADER_PIN_MEMORY:-1}"
export GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-1}"
export SIDE_ADAPTER_CHECKPOINTING="${SIDE_ADAPTER_CHECKPOINTING:-1}"
export OCC_SIDE_VAE_FP32="${OCC_SIDE_VAE_FP32:-1}"
export BOX_SIDE_VAE_FP32="${BOX_SIDE_VAE_FP32:-1}"
export ENABLE_CROSS_VIEW_ATTN="${ENABLE_CROSS_VIEW_ATTN:-1}"
export CROSS_VIEW_ATTN_MODE="${CROSS_VIEW_ATTN_MODE:-register}"
export CROSS_VIEW_ATTN_EVERY_N="${CROSS_VIEW_ATTN_EVERY_N:-2}"
export REGISTER_CROSS_VIEW_USE_GATE="${REGISTER_CROSS_VIEW_USE_GATE:-0}"
export REGISTER_CROSS_VIEW_GATE_INIT="${REGISTER_CROSS_VIEW_GATE_INIT:-0.001}"
export REGISTER_CROSS_VIEW_WITH_FFN="${REGISTER_CROSS_VIEW_WITH_FFN:-1}"
export ENABLE_VIEW_EMBEDDING="${ENABLE_VIEW_EMBEDDING:-0}"
export ADD_LEARNABLE_FULL_REF_IN_SELF_ATTENTION="${ADD_LEARNABLE_FULL_REF_IN_SELF_ATTENTION:-1}"
export LEARNABLE_FULL_REF_BASE_HEIGHT="${LEARNABLE_FULL_REF_BASE_HEIGHT:-22}"
export LEARNABLE_FULL_REF_BASE_WIDTH="${LEARNABLE_FULL_REF_BASE_WIDTH:-40}"
export OCC_SIDE_WIDTH="${OCC_SIDE_WIDTH:-640}"
export OCC_SIDE_NUM_BLOCKS="${OCC_SIDE_NUM_BLOCKS:-8}"
export BOX_SIDE_WIDTH="${BOX_SIDE_WIDTH:-${OCC_SIDE_WIDTH}}"
export BOX_SIDE_NUM_BLOCKS="${BOX_SIDE_NUM_BLOCKS:-${OCC_SIDE_NUM_BLOCKS}}"
export FINETUNE_TYPE="${FINETUNE_TYPE:-lora}"
export LORA_RANK="${LORA_RANK:-32}"
export LORA_ALPHA="${LORA_ALPHA:-64}"
export LORA_DROPOUT="${LORA_DROPOUT:-0.05}"
export LORA_LEARNING_RATE="${LORA_LEARNING_RATE:-1e-4}"
export LEARNING_RATE="${LEARNING_RATE:-2e-5}"
export LR_WARMUP_STEPS="${LR_WARMUP_STEPS:-100}"
export MAX_GRAD_NORM="${MAX_GRAD_NORM:-0.5}"

resolve_stage1_checkpoint() {
  if [[ -n "${STAGE1_CHECKPOINT_DIR:-}" ]]; then
    echo "${STAGE1_CHECKPOINT_DIR}"
    return 0
  fi
  if [[ -z "${STAGE1_OUTPUT_DIR:-}" ]]; then
    return 1
  fi
  if [[ -n "${STAGE1_CHECKPOINT_STEP:-}" && -d "${STAGE1_OUTPUT_DIR}/checkpoint-${STAGE1_CHECKPOINT_STEP}" ]]; then
    echo "${STAGE1_OUTPUT_DIR}/checkpoint-${STAGE1_CHECKPOINT_STEP}"
    return 0
  fi
  find "${STAGE1_OUTPUT_DIR}" -maxdepth 1 -type d -name 'checkpoint-*' 2>/dev/null | sort -V | tail -n 1
}

prepare_stage1() {
  export OUTPUT_DIR="${STAGE1_OUTPUT_DIR:-${OUTPUT_DIR:-model_training_exo_stage1_37f_register_cv_${RUN_TS}}}"
  export VIDEO_SAMPLE_N_FRAMES="${STAGE1_VIDEO_SAMPLE_N_FRAMES:-37}"
  export VIDEO_SAMPLE_STRIDE="${STAGE1_VIDEO_SAMPLE_STRIDE:-2}"
  export MAX_TRAIN_STEPS="${STAGE1_MAX_TRAIN_STEPS:-${MAX_TRAIN_STEPS:-3000}}"
  export CHECKPOINTING_STEPS="${STAGE1_CHECKPOINTING_STEPS:-${CHECKPOINTING_STEPS:-500}}"
  export GRADIENT_ACCUMULATION_STEPS="${STAGE1_GRADIENT_ACCUMULATION_STEPS:-${GRADIENT_ACCUMULATION_STEPS:-2}}"
  export FREEZE_SIDE_ADAPTERS="${STAGE1_FREEZE_SIDE_ADAPTERS:-0}"
  export TRAIN_LEARNABLE_FULL_REF="${STAGE1_TRAIN_LEARNABLE_FULL_REF:-1}"
  export TRAIN_CROSS_VIEW_NATIVE="${STAGE1_TRAIN_CROSS_VIEW_NATIVE:-1}"
  export FINETUNE_TYPE="${STAGE1_FINETUNE_TYPE:-${FINETUNE_TYPE:-lora}}"
  export LORA_TARGET_NAME="${STAGE1_LORA_TARGET_NAME:-self_attn}"
  export LORA_SKIP_NAME="${STAGE1_LORA_SKIP_NAME:-ffn,side_adapter,register_cross_view_block,cross_view_attn}"
}

prepare_stage2() {
  local checkpoint_dir
  checkpoint_dir="$(resolve_stage1_checkpoint || true)"
  if [[ -z "${checkpoint_dir}" || ! -d "${checkpoint_dir}" ]]; then
    echo "Stage 2 requires STAGE1_CHECKPOINT_DIR or STAGE1_OUTPUT_DIR with checkpoints." >&2
    exit 2
  fi

  export OUTPUT_DIR="${STAGE2_OUTPUT_DIR:-${OUTPUT_DIR:-model_training_exo_stage2_81f_lora_cv_from37f_${RUN_TS}}}"
  export VIDEO_SAMPLE_N_FRAMES="${STAGE2_VIDEO_SAMPLE_N_FRAMES:-81}"
  export VIDEO_SAMPLE_STRIDE="${STAGE2_VIDEO_SAMPLE_STRIDE:-1}"
  export MAX_TRAIN_STEPS="${STAGE2_MAX_TRAIN_STEPS:-${MAX_TRAIN_STEPS:-1000}}"
  export CHECKPOINTING_STEPS="${STAGE2_CHECKPOINTING_STEPS:-${CHECKPOINTING_STEPS:-500}}"
  export GRADIENT_ACCUMULATION_STEPS="${STAGE2_GRADIENT_ACCUMULATION_STEPS:-${GRADIENT_ACCUMULATION_STEPS:-1}}"
  export FREEZE_SIDE_ADAPTERS="${STAGE2_FREEZE_SIDE_ADAPTERS:-1}"
  export TRAIN_LEARNABLE_FULL_REF="${STAGE2_TRAIN_LEARNABLE_FULL_REF:-0}"
  export TRAIN_CROSS_VIEW_NATIVE="${STAGE2_TRAIN_CROSS_VIEW_NATIVE:-0}"
  export FINETUNE_TYPE=lora
  export LORA_TARGET_NAME="${STAGE2_LORA_TARGET_NAME:-self_attn,register_cross_view_block.attn,ffn}"
  export LORA_SKIP_NAME="${STAGE2_LORA_SKIP_NAME:-side_adapter,register_cross_view_block.ffn}"
  export LORA_LEARNING_RATE="${STAGE2_LORA_LEARNING_RATE:-5e-6}"
  export LORA_SELF_ATTN_LEARNING_RATE="${STAGE2_LORA_SELF_ATTN_LEARNING_RATE:-5e-6}"
  export LORA_FFN_LEARNING_RATE="${STAGE2_LORA_FFN_LEARNING_RATE:-5e-6}"
  export LORA_REGISTER_CROSS_VIEW_LEARNING_RATE="${STAGE2_LORA_REGISTER_CROSS_VIEW_LEARNING_RATE:-1e-5}"
  export LORA_WEIGHT_DECAY="${STAGE2_LORA_WEIGHT_DECAY:-0.0}"
  export STRICT_LORA_ONLY_TRAINABLES="${STAGE2_STRICT_LORA_ONLY_TRAINABLES:-1}"
  export REQUIRED_LORA_GROUPS="${STAGE2_REQUIRED_LORA_GROUPS:-self_attn,ffn,register_cross_view}"
  export LR_SCHEDULER="${STAGE2_LR_SCHEDULER:-cosine}"
  export LR_WARMUP_STEPS="${STAGE2_LR_WARMUP_STEPS:-100}"
  export MAX_GRAD_NORM="${STAGE2_MAX_GRAD_NORM:-0.5}"

  if [[ -z "${TRANSFORMER_PATH:-}" ]]; then
    if [[ -d "${checkpoint_dir}/transformer" ]]; then
      export TRANSFORMER_PATH="${checkpoint_dir}/transformer"
    else
      export TRANSFORMER_PATH="${checkpoint_dir}"
    fi
  fi
  if [[ -z "${LORA_PATH:-}" && -f "${checkpoint_dir}/lora.safetensors" ]]; then
    export LORA_PATH="${checkpoint_dir}/lora.safetensors"
  fi
}

prepare_stage_detail() {
  local checkpoint_dir
  checkpoint_dir="$(resolve_stage1_checkpoint || true)"
  if [[ -z "${checkpoint_dir}" || ! -d "${checkpoint_dir}" ]]; then
    echo "Stage Detail requires STAGE1_CHECKPOINT_DIR or STAGE1_OUTPUT_DIR with checkpoints." >&2
    exit 2
  fi

  export OUTPUT_DIR="${DETAIL_OUTPUT_DIR:-${OUTPUT_DIR:-model_training_exo_stage_detail_37f_lora_${RUN_TS}}}"
  export VIDEO_SAMPLE_N_FRAMES="${DETAIL_VIDEO_SAMPLE_N_FRAMES:-37}"
  export VIDEO_SAMPLE_STRIDE="${DETAIL_VIDEO_SAMPLE_STRIDE:-2}"
  export MAX_TRAIN_STEPS="${DETAIL_MAX_TRAIN_STEPS:-${MAX_TRAIN_STEPS:-1000}}"
  export CHECKPOINTING_STEPS="${DETAIL_CHECKPOINTING_STEPS:-${CHECKPOINTING_STEPS:-250}}"
  export GRADIENT_ACCUMULATION_STEPS="${DETAIL_GRADIENT_ACCUMULATION_STEPS:-${GRADIENT_ACCUMULATION_STEPS:-2}}"

  export FREEZE_SIDE_ADAPTERS=1
  export TRAIN_LEARNABLE_FULL_REF=0
  export TRAIN_CROSS_VIEW_NATIVE=0
  export TRAINABLE_MODULES=""

  export FINETUNE_TYPE=lora
  export LORA_TARGET_NAME="${DETAIL_LORA_TARGET_NAME:-self_attn,cross_attn,ffn}"
  export LORA_SKIP_NAME="${DETAIL_LORA_SKIP_NAME:-side_adapter,register_cross_view_block,cross_view_attn}"
  export LORA_SELF_ATTN_LEARNING_RATE="${DETAIL_LORA_SELF_ATTN_LEARNING_RATE:-5e-6}"
  export LORA_CROSS_ATTN_LEARNING_RATE="${DETAIL_LORA_CROSS_ATTN_LEARNING_RATE:-1e-5}"
  export LORA_FFN_LEARNING_RATE="${DETAIL_LORA_FFN_LEARNING_RATE:-1e-5}"
  export LORA_LEARNING_RATE="${DETAIL_LORA_LEARNING_RATE:-1e-5}"
  export LORA_WEIGHT_DECAY="${DETAIL_LORA_WEIGHT_DECAY:-0.0}"
  export STRICT_LORA_ONLY_TRAINABLES=1
  export REQUIRED_LORA_GROUPS="self_attn,cross_attn,ffn"

  export TEXT_DROP_RATIO="${DETAIL_TEXT_DROP_RATIO:-0.1}"
  export SIGMA_STRATIFIED_SAMPLING=1
  export SIGMA_STRATIFIED_RATIOS="${DETAIL_SIGMA_STRATIFIED_RATIOS:-0.5 0.25 0.25}"
  export SIGMA_STRATIFIED_LOW_MAX="${DETAIL_SIGMA_STRATIFIED_LOW_MAX:-0.3}"
  export SIGMA_STRATIFIED_MID_MAX="${DETAIL_SIGMA_STRATIFIED_MID_MAX:-0.7}"
  export WEIGHTING_SCHEME=none
  export UNIFORM_SAMPLING=0
  export LR_SCHEDULER="${DETAIL_LR_SCHEDULER:-cosine}"
  export LR_WARMUP_STEPS="${DETAIL_LR_WARMUP_STEPS:-50}"
  export MAX_GRAD_NORM="${DETAIL_MAX_GRAD_NORM:-0.5}"

  if [[ -z "${TRANSFORMER_PATH:-}" ]]; then
    if [[ -d "${checkpoint_dir}/transformer" ]]; then
      export TRANSFORMER_PATH="${checkpoint_dir}/transformer"
    else
      export TRANSFORMER_PATH="${checkpoint_dir}"
    fi
  fi
  if [[ -z "${LORA_PATH:-}" ]]; then
    if [[ ! -f "${checkpoint_dir}/lora.safetensors" ]]; then
      echo "Stage Detail requires ${checkpoint_dir}/lora.safetensors." >&2
      exit 2
    fi
    export LORA_PATH="${checkpoint_dir}/lora.safetensors"
  fi
}

run_current_stage() {
  echo "[two-stage] stage=${STAGE}"
  echo "[two-stage] output_dir=${OUTPUT_DIR}"
  echo "[two-stage] frames=${VIDEO_SAMPLE_N_FRAMES}, stride=${VIDEO_SAMPLE_STRIDE}, ga=${GRADIENT_ACCUMULATION_STEPS}"
  echo "[two-stage] cross_view=${ENABLE_CROSS_VIEW_ATTN}/${CROSS_VIEW_ATTN_MODE}/every${CROSS_VIEW_ATTN_EVERY_N}"
  echo "[two-stage] train_native_cv=${TRAIN_CROSS_VIEW_NATIVE}, train_full_ref=${TRAIN_LEARNABLE_FULL_REF}"
  echo "[two-stage] finetune_type=${FINETUNE_TYPE}, full_backbone_lr=${FULL_BACKBONE_LEARNING_RATE:-NA}, control_lr=${LEARNING_RATE:-NA}"
  echo "[two-stage] lora_target=${LORA_TARGET_NAME}, lora_skip=${LORA_SKIP_NAME}"
  echo "[two-stage] lora_lr=self:${LORA_SELF_ATTN_LEARNING_RATE:-default},cross:${LORA_CROSS_ATTN_LEARNING_RATE:-default},ffn:${LORA_FFN_LEARNING_RATE:-default},register_cv:${LORA_REGISTER_CROSS_VIEW_LEARNING_RATE:-default}"
  echo "[two-stage] sigma_stratified=${SIGMA_STRATIFIED_SAMPLING:-0}, ratios=${SIGMA_STRATIFIED_RATIOS:-NA}"
  echo "[two-stage] text_drop_ratio=${TEXT_DROP_RATIO}, strict_lora_only=${STRICT_LORA_ONLY_TRAINABLES:-0}"
  bash "${BASE_TRAIN_SCRIPT}"
}

case "${STAGE}" in
  1|stage1)
    STAGE="stage1"
    prepare_stage1
    run_current_stage
    ;;
  2|stage2)
    STAGE="stage2"
    prepare_stage2
    run_current_stage
    ;;
  detail|stage_detail)
    STAGE="stage_detail"
    prepare_stage_detail
    run_current_stage
    ;;
  both)
    STAGE="stage1"
    prepare_stage1
    export STAGE1_OUTPUT_DIR="${OUTPUT_DIR}"
    run_current_stage
    STAGE="stage2"
    export STAGE1_CHECKPOINT_DIR="${STAGE1_OUTPUT_DIR}/checkpoint-${MAX_TRAIN_STEPS}"
    unset OUTPUT_DIR TRANSFORMER_PATH LORA_PATH
    unset VIDEO_SAMPLE_N_FRAMES VIDEO_SAMPLE_STRIDE MAX_TRAIN_STEPS CHECKPOINTING_STEPS
    unset GRADIENT_ACCUMULATION_STEPS FREEZE_SIDE_ADAPTERS TRAIN_LEARNABLE_FULL_REF
    unset TRAIN_CROSS_VIEW_NATIVE LORA_TARGET_NAME LORA_SKIP_NAME
    prepare_stage2
    run_current_stage
    ;;
  *)
    echo "Unknown STAGE=${STAGE}. Use stage1, stage2, stage_detail, or both." >&2
    exit 2
    ;;
esac
