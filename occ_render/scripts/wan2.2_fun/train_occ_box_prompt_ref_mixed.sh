#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_TS="${RUN_TS:-$(date +%Y%m%d_%H%M%S)}"

export TRAIN_MODE="${TRAIN_MODE:-control_ref}"
export CONTROL_REF_IMAGE="${CONTROL_REF_IMAGE:-random}"
export ADD_FULL_REF_IMAGE_IN_SELF_ATTENTION="${ADD_FULL_REF_IMAGE_IN_SELF_ATTENTION:-1}"
export ENABLE_REF_CLIP_CONTEXT="${ENABLE_REF_CLIP_CONTEXT:-1}"

# Sequence-level Ref Img dropout. 0.3 means 70% with Ref, 30% without Ref.
export REF_IMAGE_DROPOUT="${REF_IMAGE_DROPOUT:-0.3}"
export REF_LATENT_DROPOUT="${REF_LATENT_DROPOUT:-0.0}"
export REF_FULL_DROPOUT="${REF_FULL_DROPOUT:-0.1}"
export REF_CLIP_DROPOUT="${REF_CLIP_DROPOUT:-0.1}"

export VIDEO_SAMPLE_N_FRAMES="${VIDEO_SAMPLE_N_FRAMES:-17}"
export ENABLE_CROSS_VIEW_ATTN="${ENABLE_CROSS_VIEW_ATTN:-1}"
export ENABLE_VIEW_EMBEDDING="${ENABLE_VIEW_EMBEDDING:-0}"
export FINETUNE_TYPE="${FINETUNE_TYPE:-lora}"
export LORA_TARGET_NAME="${LORA_TARGET_NAME:-self_attn,cross_attn}"
export LORA_SKIP_NAME="${LORA_SKIP_NAME:-ffn,side_adapter,cross_view_attn}"

export OUTPUT_DIR="${OUTPUT_DIR:-model_training_wan22_occ_box_prompt_ref_mixed_17f_bf16_${RUN_TS}}"

exec "${SCRIPT_DIR}/train_occ_box_prompt_side_adapter.sh"
