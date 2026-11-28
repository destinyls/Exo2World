#!/usr/bin/env bash
set -euo pipefail

CONDA_ENV_NAME="${CONDA_ENV_NAME:-geniedrive}"
if ! command -v accelerate >/dev/null 2>&1; then
  # Slurm batch shells do not always inherit the interactive conda setup.
  if [[ -f "${HOME}/.bashrc" ]]; then
    # shellcheck disable=SC1090
    set +e +u
    source "${HOME}/.bashrc" >/dev/null 2>&1
    set -euo pipefail
  fi
  if command -v conda >/dev/null 2>&1; then
    set +e +u
    conda activate "${CONDA_ENV_NAME}" >/dev/null 2>&1
    set -euo pipefail
  fi
fi
if ! command -v accelerate >/dev/null 2>&1; then
  echo "accelerate command not found. Activate the training environment or set CONDA_ENV_NAME." >&2
  exit 127
fi

export MODEL_NAME="${MODEL_NAME:-models/Diffusion_Transformer/Wan2.2-Fun-5B-Control}"
export DATASET_NAME="${DATASET_NAME:-data/videos_train_single_frame_occ_box_1920x1080}"
export DATASET_META_NAME="${DATASET_META_NAME:-${DATASET_NAME}/meta_single_frame_occ_box_prompt.json}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-${PYTORCH_ALLOC_CONF}}"

CONFIG_PATH="${CONFIG_PATH:-config/wan2.2/wan_civitai_5b.yaml}"
MIXED_PRECISION="${MIXED_PRECISION:-bf16}"
DEEPSPEED_CONFIG_FILE="${DEEPSPEED_CONFIG_FILE:-config/zero_stage2_config.json}"
OUTPUT_DIR="${OUTPUT_DIR:-model_training_wan22_fun_occ_box_prompt_side_lora_attn640}"
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-200}"
CHECKPOINTING_STEPS="${CHECKPOINTING_STEPS:-100}"
CHECKPOINTS_TOTAL_LIMIT="${CHECKPOINTS_TOTAL_LIMIT:-6}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-1}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-2}"
DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-2}"
DATALOADER_PREFETCH_FACTOR="${DATALOADER_PREFETCH_FACTOR:-2}"
DATALOADER_PIN_MEMORY="${DATALOADER_PIN_MEMORY:-1}"
VIDEO_SAMPLE_N_FRAMES="${VIDEO_SAMPLE_N_FRAMES:-37}"
VIDEO_SAMPLE_STRIDE="${VIDEO_SAMPLE_STRIDE:-2}"
FIX_SAMPLE_HEIGHT="${FIX_SAMPLE_HEIGHT:-704}"
FIX_SAMPLE_WIDTH="${FIX_SAMPLE_WIDTH:-1280}"
TRAIN_MODE="${TRAIN_MODE:-control}"
CONTROL_REF_IMAGE="${CONTROL_REF_IMAGE:-first_frame}"
ADD_FULL_REF_IMAGE_IN_SELF_ATTENTION="${ADD_FULL_REF_IMAGE_IN_SELF_ATTENTION:-}"
ENABLE_REF_CLIP_CONTEXT="${ENABLE_REF_CLIP_CONTEXT:-1}"
REF_IMAGE_DROPOUT="${REF_IMAGE_DROPOUT:-0.0}"
REF_LATENT_DROPOUT="${REF_LATENT_DROPOUT:-0.1}"
REF_FULL_DROPOUT="${REF_FULL_DROPOUT:-0.1}"
REF_CLIP_DROPOUT="${REF_CLIP_DROPOUT:-0.1}"
MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-2345}"
NUM_PROCESSES="${NUM_PROCESSES:-8}"
NUM_MACHINES="${NUM_MACHINES:-1}"
MACHINE_RANK="${MACHINE_RANK:-0}"
MAIN_PROCESS_IP="${MAIN_PROCESS_IP:-}"
USE_DEEPSPEED="${USE_DEEPSPEED:-0}"
MAX_GRAD_NORM="${MAX_GRAD_NORM:-0.5}"
LEARNING_RATE="${LEARNING_RATE:-2e-5}"
FULL_BACKBONE_LEARNING_RATE="${FULL_BACKBONE_LEARNING_RATE:-5e-7}"
LR_SCHEDULER="${LR_SCHEDULER:-constant_with_warmup}"
LR_WARMUP_STEPS="${LR_WARMUP_STEPS:-100}"
LOGGING_DIR="${LOGGING_DIR:-logs}"
ADAM_WEIGHT_DECAY="${ADAM_WEIGHT_DECAY:-3e-2}"
ADAM_EPSILON="${ADAM_EPSILON:-1e-8}"
SIDE_ADAPTER_DTYPE="${SIDE_ADAPTER_DTYPE:-weight_dtype}"
SIDE_ADAPTER_CHECKPOINTING="${SIDE_ADAPTER_CHECKPOINTING:-1}"
ENABLE_CROSS_VIEW_ATTN="${ENABLE_CROSS_VIEW_ATTN:-0}"
CROSS_VIEW_ATTN_MODE="${CROSS_VIEW_ATTN_MODE:-row}"
CROSS_VIEW_ATTN_EVERY_N="${CROSS_VIEW_ATTN_EVERY_N:-1}"
REGISTER_CROSS_VIEW_USE_GATE="${REGISTER_CROSS_VIEW_USE_GATE:-1}"
REGISTER_CROSS_VIEW_GATE_INIT="${REGISTER_CROSS_VIEW_GATE_INIT:-0.001}"
REGISTER_CROSS_VIEW_WITH_FFN="${REGISTER_CROSS_VIEW_WITH_FFN:-1}"
if [[ -z "${TRAIN_CROSS_VIEW_NATIVE+x}" && -n "${TRAIN_REGISTER_CROSS_VIEW_NATIVE:-}" ]]; then
  TRAIN_CROSS_VIEW_NATIVE="${TRAIN_REGISTER_CROSS_VIEW_NATIVE}"
fi
TRAIN_CROSS_VIEW_NATIVE="${TRAIN_CROSS_VIEW_NATIVE:-1}"
ENABLE_VIEW_EMBEDDING="${ENABLE_VIEW_EMBEDDING:-0}"
VIEW_EMBEDDING_SCALE="${VIEW_EMBEDDING_SCALE:-1.0}"
ADD_LEARNABLE_FULL_REF_IN_SELF_ATTENTION="${ADD_LEARNABLE_FULL_REF_IN_SELF_ATTENTION:-}"
TRAIN_LEARNABLE_FULL_REF="${TRAIN_LEARNABLE_FULL_REF:-1}"
LEARNABLE_FULL_REF_BASE_HEIGHT="${LEARNABLE_FULL_REF_BASE_HEIGHT:-22}"
LEARNABLE_FULL_REF_BASE_WIDTH="${LEARNABLE_FULL_REF_BASE_WIDTH:-40}"
LEARNABLE_FULL_REF_INIT_STD="${LEARNABLE_FULL_REF_INIT_STD:-0.001}"
LEARNABLE_FULL_REF_SCALE="${LEARNABLE_FULL_REF_SCALE:-1.0}"
NUM_CAMERA_VIEWS="${NUM_CAMERA_VIEWS:-4}"
CAMERA_NAMES="${CAMERA_NAMES:-CAM_FRONT,CAM_RIGHT,CAM_BACK,CAM_LEFT}"
FREEZE_SIDE_ADAPTERS="${FREEZE_SIDE_ADAPTERS:-0}"
OCC_SIDE_WIDTH="${OCC_SIDE_WIDTH:-640}"
OCC_SIDE_NUM_BLOCKS="${OCC_SIDE_NUM_BLOCKS:-8}"
OCC_SIDE_LAYERS="${OCC_SIDE_LAYERS:-0,3,5,8,11,13,16,19,21,24,27,29}"
OCC_CONDITION_SCALE="${OCC_CONDITION_SCALE:-2.0}"
OCC_SIDE_GRAD_CLIP_VALUE="${OCC_SIDE_GRAD_CLIP_VALUE:-0}"
OCC_LATENT_CLIP_VALUE="${OCC_LATENT_CLIP_VALUE:-10.0}"
BOX_SIDE_WIDTH="${BOX_SIDE_WIDTH:-${OCC_SIDE_WIDTH}}"
BOX_SIDE_NUM_BLOCKS="${BOX_SIDE_NUM_BLOCKS:-${OCC_SIDE_NUM_BLOCKS}}"
BOX_SIDE_LAYERS="${BOX_SIDE_LAYERS:-${OCC_SIDE_LAYERS}}"
BOX_CONDITION_SCALE="${BOX_CONDITION_SCALE:-${OCC_CONDITION_SCALE}}"
BOX_SIDE_GRAD_CLIP_VALUE="${BOX_SIDE_GRAD_CLIP_VALUE:-${OCC_SIDE_GRAD_CLIP_VALUE}}"
BOX_LATENT_CLIP_VALUE="${BOX_LATENT_CLIP_VALUE:-10.0}"
FINETUNE_TYPE="${FINETUNE_TYPE:-lora}"
LORA_RANK="${LORA_RANK:-32}"
LORA_ALPHA="${LORA_ALPHA:-64}"
LORA_DROPOUT="${LORA_DROPOUT:-0.05}"
LORA_LEARNING_RATE="${LORA_LEARNING_RATE:-1e-4}"
LORA_SELF_ATTN_LEARNING_RATE="${LORA_SELF_ATTN_LEARNING_RATE:-}"
LORA_CROSS_ATTN_LEARNING_RATE="${LORA_CROSS_ATTN_LEARNING_RATE:-}"
LORA_FFN_LEARNING_RATE="${LORA_FFN_LEARNING_RATE:-}"
LORA_REGISTER_CROSS_VIEW_LEARNING_RATE="${LORA_REGISTER_CROSS_VIEW_LEARNING_RATE:-}"
LORA_WEIGHT_DECAY="${LORA_WEIGHT_DECAY:-0.0}"
LORA_TARGET_NAME="${LORA_TARGET_NAME:-self_attn,cross_attn}"
LORA_SKIP_NAME="${LORA_SKIP_NAME:-ffn,side_adapter,cross_view_attn}"
LORA_TRAINABLE_NAME="${LORA_TRAINABLE_NAME:-}"
TEXT_DROP_RATIO="${TEXT_DROP_RATIO:-0.1}"
LOG_PROMPT_MAX_CHARS="${LOG_PROMPT_MAX_CHARS:-160}"
MAX_TRAIN_SAMPLES="${MAX_TRAIN_SAMPLES:-}"
TRAIN_SAMPLE_INDICES="${TRAIN_SAMPLE_INDICES:-}"
TRAIN_SAMPLING_START_INDEX="${TRAIN_SAMPLING_START_INDEX:-0}"
TRAIN_SAMPLING_STEPS="${TRAIN_SAMPLING_STEPS:-1000}"
SIGMA_STRATIFIED_SAMPLING="${SIGMA_STRATIFIED_SAMPLING:-0}"
SIGMA_STRATIFIED_RATIOS="${SIGMA_STRATIFIED_RATIOS:-0.5 0.25 0.25}"
SIGMA_STRATIFIED_LOW_MAX="${SIGMA_STRATIFIED_LOW_MAX:-0.3}"
SIGMA_STRATIFIED_MID_MAX="${SIGMA_STRATIFIED_MID_MAX:-0.7}"
LOW_SIGMA_MIXTURE_SAMPLING="${LOW_SIGMA_MIXTURE_SAMPLING:-0}"
LOW_SIGMA_MIXTURE_RATIO="${LOW_SIGMA_MIXTURE_RATIO:-0.7}"
LOW_SIGMA_MIXTURE_MAX="${LOW_SIGMA_MIXTURE_MAX:-0.3}"
LOW_SIGMA_FLOW_LOSS_WEIGHT="${LOW_SIGMA_FLOW_LOSS_WEIGHT:-1.0}"
DETAIL_LORA_SIGMA_GATE="${DETAIL_LORA_SIGMA_GATE:-0}"
DETAIL_LORA_FULL_MAX_SIGMA="${DETAIL_LORA_FULL_MAX_SIGMA:-0.3}"
DETAIL_LORA_ZERO_MIN_SIGMA="${DETAIL_LORA_ZERO_MIN_SIGMA:-0.6}"
DETAIL_LORA_GATE_TYPE="${DETAIL_LORA_GATE_TYPE:-cosine}"
DETAIL_GRADIENT_LOSS_WEIGHT="${DETAIL_GRADIENT_LOSS_WEIGHT:-0.0}"
DETAIL_LAPLACIAN_LOSS_WEIGHT="${DETAIL_LAPLACIAN_LOSS_WEIGHT:-0.0}"
DETAIL_OBSERVABILITY="${DETAIL_OBSERVABILITY:-0}"
DETAIL_UPDATE_SAMPLE_ELEMENTS="${DETAIL_UPDATE_SAMPLE_ELEMENTS:-4096}"
WEIGHTING_SCHEME="${WEIGHTING_SCHEME:-none}"
SEED="${SEED:-42}"
STRICT_LORA_ONLY_TRAINABLES="${STRICT_LORA_ONLY_TRAINABLES:-0}"
REQUIRED_LORA_GROUPS="${REQUIRED_LORA_GROUPS:-self_attn,cross_attn,ffn}"
TRAINABLE_MODULES="${TRAINABLE_MODULES:-}"
RESUME_REBASE_LR_SCHEDULER="${RESUME_REBASE_LR_SCHEDULER:-0}"

EXTRA_ARGS=()
LAUNCH_ARGS=()
TRAIN_ARGS=()
SAMPLING_ARGS=()
CHECKPOINT_ARGS=()
DATALOADER_ARGS=()
TRAINABLE_ARGS=()
REF_ARGS=()

if (( NUM_MACHINES < 1 )); then
  echo "NUM_MACHINES must be at least 1, got ${NUM_MACHINES}." >&2
  exit 2
fi
if (( MACHINE_RANK < 0 || MACHINE_RANK >= NUM_MACHINES )); then
  echo "MACHINE_RANK=${MACHINE_RANK} is invalid for NUM_MACHINES=${NUM_MACHINES}." >&2
  exit 2
fi
if (( NUM_PROCESSES < NUM_MACHINES || NUM_PROCESSES % NUM_MACHINES != 0 )); then
  echo "NUM_PROCESSES=${NUM_PROCESSES} must be divisible by NUM_MACHINES=${NUM_MACHINES}." >&2
  exit 2
fi
if (( NUM_MACHINES > 1 )) && [[ -z "${MAIN_PROCESS_IP}" ]]; then
  echo "MAIN_PROCESS_IP is required when NUM_MACHINES=${NUM_MACHINES}." >&2
  exit 2
fi

LAUNCH_ARGS+=(
  --num_machines="${NUM_MACHINES}"
  --machine_rank="${MACHINE_RANK}"
)
if (( NUM_MACHINES > 1 )); then
  LAUNCH_ARGS+=(--main_process_ip="${MAIN_PROCESS_IP}")
fi

if [[ -z "${ADD_LEARNABLE_FULL_REF_IN_SELF_ATTENTION}" ]]; then
  if [[ "${TRAIN_MODE}" == "control" ]]; then
    ADD_LEARNABLE_FULL_REF_IN_SELF_ATTENTION=1
  else
    ADD_LEARNABLE_FULL_REF_IN_SELF_ATTENTION=0
  fi
fi
if [[ -z "${ADD_FULL_REF_IMAGE_IN_SELF_ATTENTION}" ]]; then
  if [[ "${TRAIN_MODE}" == "normal" ]]; then
    ADD_FULL_REF_IMAGE_IN_SELF_ATTENTION=1
  else
    ADD_FULL_REF_IMAGE_IN_SELF_ATTENTION=0
  fi
fi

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
if [[ "${OCC_SIDE_SANITIZE_GRAD:-1}" == "1" ]]; then
  EXTRA_ARGS+=(--occ_side_sanitize_grad)
fi
if [[ "${BOX_SIDE_SANITIZE_GRAD:-1}" == "1" ]]; then
  EXTRA_ARGS+=(--box_side_sanitize_grad)
fi
if [[ "${OCC_SIDE_VAE_FP32:-1}" == "1" ]]; then
  EXTRA_ARGS+=(--occ_side_vae_fp32)
fi
if [[ "${BOX_SIDE_VAE_FP32:-1}" == "1" ]]; then
  EXTRA_ARGS+=(--box_side_vae_fp32)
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
if [[ -n "${RESUME_FROM_CHECKPOINT:-}" ]]; then
  EXTRA_ARGS+=(--resume_from_checkpoint="${RESUME_FROM_CHECKPOINT}")
fi
if [[ "${RESUME_MODEL_ONLY:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--resume_model_only)
fi
if [[ "${RESUME_REBASE_LR_SCHEDULER}" == "1" ]]; then
  EXTRA_ARGS+=(--resume_rebase_lr_scheduler)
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
if [[ "${SIGMA_STRATIFIED_SAMPLING}" == "1" ]]; then
  read -r -a SIGMA_STRATIFIED_RATIO_ARRAY <<< "${SIGMA_STRATIFIED_RATIOS}"
  if [[ "${#SIGMA_STRATIFIED_RATIO_ARRAY[@]}" -ne 3 ]]; then
    echo "SIGMA_STRATIFIED_RATIOS must contain exactly three values." >&2
    exit 2
  fi
  SAMPLING_ARGS+=(
    --sigma_stratified_sampling
    --sigma_stratified_ratios "${SIGMA_STRATIFIED_RATIO_ARRAY[@]}"
    --sigma_stratified_low_max="${SIGMA_STRATIFIED_LOW_MAX}"
    --sigma_stratified_mid_max="${SIGMA_STRATIFIED_MID_MAX}"
  )
fi
if [[ "${SIGMA_STRATIFIED_SAMPLING}" == "1" && "${LOW_SIGMA_MIXTURE_SAMPLING}" == "1" ]]; then
  echo "SIGMA_STRATIFIED_SAMPLING and LOW_SIGMA_MIXTURE_SAMPLING are mutually exclusive." >&2
  exit 2
fi
if [[ "${LOW_SIGMA_MIXTURE_SAMPLING}" == "1" ]]; then
  SAMPLING_ARGS+=(
    --low_sigma_mixture_sampling
    --low_sigma_mixture_ratio="${LOW_SIGMA_MIXTURE_RATIO}"
    --low_sigma_mixture_max="${LOW_SIGMA_MIXTURE_MAX}"
  )
fi
if [[ "${DETAIL_LORA_SIGMA_GATE}" == "1" ]]; then
  EXTRA_ARGS+=(--detail_lora_sigma_gate)
fi
if [[ "${DETAIL_OBSERVABILITY}" == "1" ]]; then
  EXTRA_ARGS+=(--detail_observability)
fi
EXTRA_ARGS+=(
  --low_sigma_flow_loss_weight="${LOW_SIGMA_FLOW_LOSS_WEIGHT}"
  --detail_lora_full_max_sigma="${DETAIL_LORA_FULL_MAX_SIGMA}"
  --detail_lora_zero_min_sigma="${DETAIL_LORA_ZERO_MIN_SIGMA}"
  --detail_lora_gate_type="${DETAIL_LORA_GATE_TYPE}"
  --detail_gradient_loss_weight="${DETAIL_GRADIENT_LOSS_WEIGHT}"
  --detail_laplacian_loss_weight="${DETAIL_LAPLACIAN_LOSS_WEIGHT}"
  --detail_update_sample_elements="${DETAIL_UPDATE_SAMPLE_ELEMENTS}"
)
if [[ "${GRADIENT_CHECKPOINTING:-1}" == "1" ]]; then
  CHECKPOINT_ARGS+=(--gradient_checkpointing)
fi
if [[ "${SIDE_ADAPTER_CHECKPOINTING}" == "1" ]]; then
  CHECKPOINT_ARGS+=(--side_adapter_checkpointing)
fi
if [[ "${ENABLE_CROSS_VIEW_ATTN}" == "1" ]]; then
  EXTRA_ARGS+=(--enable_cross_view_attn)
fi
if [[ "${ENABLE_VIEW_EMBEDDING}" == "1" ]]; then
  EXTRA_ARGS+=(--enable_view_embedding)
else
  EXTRA_ARGS+=(--disable_view_embedding)
fi
if [[ "${FREEZE_SIDE_ADAPTERS}" == "1" ]]; then
  EXTRA_ARGS+=(--freeze_side_adapters)
fi
if [[ "${STRICT_LORA_ONLY_TRAINABLES}" == "1" ]]; then
  EXTRA_ARGS+=(
    --strict_lora_only_trainables
    --required_lora_groups="${REQUIRED_LORA_GROUPS}"
  )
fi
if [[ -n "${LORA_SELF_ATTN_LEARNING_RATE}" ]]; then
  EXTRA_ARGS+=(--lora_self_attn_learning_rate="${LORA_SELF_ATTN_LEARNING_RATE}")
fi
if [[ -n "${LORA_CROSS_ATTN_LEARNING_RATE}" ]]; then
  EXTRA_ARGS+=(--lora_cross_attn_learning_rate="${LORA_CROSS_ATTN_LEARNING_RATE}")
fi
if [[ -n "${LORA_FFN_LEARNING_RATE}" ]]; then
  EXTRA_ARGS+=(--lora_ffn_learning_rate="${LORA_FFN_LEARNING_RATE}")
fi
if [[ -n "${LORA_REGISTER_CROSS_VIEW_LEARNING_RATE}" ]]; then
  EXTRA_ARGS+=(--lora_register_cross_view_learning_rate="${LORA_REGISTER_CROSS_VIEW_LEARNING_RATE}")
fi
EXTRA_ARGS+=(
  --cross_view_attn_mode="${CROSS_VIEW_ATTN_MODE}"
  --cross_view_attn_every_n="${CROSS_VIEW_ATTN_EVERY_N}"
  --register_cross_view_gate_init="${REGISTER_CROSS_VIEW_GATE_INIT}"
  --register_cross_view_with_ffn="${REGISTER_CROSS_VIEW_WITH_FFN}"
  --train_cross_view_native="${TRAIN_CROSS_VIEW_NATIVE}"
  --view_embedding_scale="${VIEW_EMBEDDING_SCALE}"
  --num_camera_views="${NUM_CAMERA_VIEWS}"
)
if [[ -n "${CAMERA_NAMES}" ]]; then
  EXTRA_ARGS+=(--camera_names="${CAMERA_NAMES}")
fi
if [[ "${REGISTER_CROSS_VIEW_USE_GATE}" == "1" ]]; then
  EXTRA_ARGS+=(--register_cross_view_use_gate)
fi
if [[ "${ADD_LEARNABLE_FULL_REF_IN_SELF_ATTENTION}" == "1" ]]; then
  EXTRA_ARGS+=(
    --add_learnable_full_ref_in_self_attention
    --learnable_full_ref_base_height="${LEARNABLE_FULL_REF_BASE_HEIGHT}"
    --learnable_full_ref_base_width="${LEARNABLE_FULL_REF_BASE_WIDTH}"
    --learnable_full_ref_init_std="${LEARNABLE_FULL_REF_INIT_STD}"
    --learnable_full_ref_scale="${LEARNABLE_FULL_REF_SCALE}"
    --train_learnable_full_ref="${TRAIN_LEARNABLE_FULL_REF}"
  )
fi
REF_ARGS+=(
  --control_ref_image="${CONTROL_REF_IMAGE}"
  --ref_image_dropout="${REF_IMAGE_DROPOUT}"
  --ref_latent_dropout="${REF_LATENT_DROPOUT}"
  --ref_full_dropout="${REF_FULL_DROPOUT}"
  --ref_clip_dropout="${REF_CLIP_DROPOUT}"
)
if [[ "${ADD_FULL_REF_IMAGE_IN_SELF_ATTENTION}" == "1" ]]; then
  REF_ARGS+=(--add_full_ref_image_in_self_attention)
fi
if [[ "${ENABLE_REF_CLIP_CONTEXT}" != "1" ]]; then
  REF_ARGS+=(--disable_ref_clip_context)
fi
if [[ -n "${DATALOADER_PREFETCH_FACTOR}" ]]; then
  DATALOADER_ARGS+=(--dataloader_prefetch_factor="${DATALOADER_PREFETCH_FACTOR}")
fi
if [[ "${DATALOADER_PIN_MEMORY}" == "1" ]]; then
  DATALOADER_ARGS+=(--dataloader_pin_memory)
fi
if [[ -n "${TRAINABLE_MODULES}" ]]; then
  IFS=',' read -r -a TRAINABLE_MODULE_ARRAY <<< "${TRAINABLE_MODULES}"
  TRAINABLE_ARGS+=(--trainable_modules "${TRAINABLE_MODULE_ARRAY[@]}")
fi

echo "[DISTRIBUTED] num_machines=${NUM_MACHINES} machine_rank=${MACHINE_RANK} num_processes=${NUM_PROCESSES} processes_per_machine=$((NUM_PROCESSES / NUM_MACHINES))"
echo "[DISTRIBUTED] main_process_ip=${MAIN_PROCESS_IP:-local} main_process_port=${MAIN_PROCESS_PORT}"
echo "[TRAIN_CONFIG] dataset=${DATASET_NAME} meta=${DATASET_META_NAME} output=${OUTPUT_DIR}"
echo "[TRAIN_CONFIG] steps=${MAX_TRAIN_STEPS} batch=${TRAIN_BATCH_SIZE} grad_accum=${GRADIENT_ACCUMULATION_STEPS} global_batch=$((NUM_PROCESSES * TRAIN_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS))"

accelerate launch \
  --mixed_precision="${MIXED_PRECISION}" \
  --num_processes="${NUM_PROCESSES}" \
  --main_process_port="${MAIN_PROCESS_PORT}" \
  "${LAUNCH_ARGS[@]}" \
  scripts/wan2.2_fun/train_control.py \
  --config_path="${CONFIG_PATH}" \
  --transformer_class="Wan2_2Transformer3DModel" \
  --vae_class="AutoencoderKLWan3_8" \
  --side_adapter_in_channels=48 \
  --side_adapter_dtype="${SIDE_ADAPTER_DTYPE}" \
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
  --checkpoints_total_limit="${CHECKPOINTS_TOTAL_LIMIT}" \
  --resume_checkpoints_total_limit="${RESUME_CHECKPOINTS_TOTAL_LIMIT:-1}" \
  --learning_rate="${LEARNING_RATE}" \
  --lr_scheduler="${LR_SCHEDULER}" \
  --lr_warmup_steps="${LR_WARMUP_STEPS}" \
  --seed="${SEED}" \
  --output_dir="${OUTPUT_DIR}" \
  --logging_dir="${LOGGING_DIR}" \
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
  --weighting_scheme="${WEIGHTING_SCHEME}" \
  --low_vram \
  "${TRAIN_ARGS[@]}" \
  "${TRAINABLE_ARGS[@]}" \
  --train_mode="${TRAIN_MODE}" \
  "${REF_ARGS[@]}" \
  --control_occ_side_adapter \
  --control_box_side_adapter \
  --box_control_prefix="${BOX_CONTROL_PREFIX:-BOX_GAUSSIAN_OCC005}" \
  --box_condition_scale="${BOX_CONDITION_SCALE}" \
  --box_condition_dropout="${BOX_CONDITION_DROPOUT:-0.0}" \
  --box_side_width="${BOX_SIDE_WIDTH}" \
  --box_side_num_blocks="${BOX_SIDE_NUM_BLOCKS}" \
  --box_side_layers="${BOX_SIDE_LAYERS}" \
  --box_side_grad_clip_value="${BOX_SIDE_GRAD_CLIP_VALUE}" \
  --box_latent_clip_value="${BOX_LATENT_CLIP_VALUE}" \
  --finetune_type="${FINETUNE_TYPE}" \
  --full_backbone_learning_rate="${FULL_BACKBONE_LEARNING_RATE}" \
  --lora_rank="${LORA_RANK}" \
  --lora_alpha="${LORA_ALPHA}" \
  --lora_dropout="${LORA_DROPOUT}" \
  --lora_learning_rate="${LORA_LEARNING_RATE}" \
  --lora_weight_decay="${LORA_WEIGHT_DECAY}" \
  --lora_target_name="${LORA_TARGET_NAME}" \
  --lora_skip_name="${LORA_SKIP_NAME}" \
  ${LORA_TRAINABLE_NAME:+--lora_trainable_name="${LORA_TRAINABLE_NAME}"} \
  --occ_condition_scale="${OCC_CONDITION_SCALE}" \
  --occ_side_width="${OCC_SIDE_WIDTH}" \
  --occ_side_num_blocks="${OCC_SIDE_NUM_BLOCKS}" \
  --occ_side_layers="${OCC_SIDE_LAYERS}" \
  --occ_side_grad_clip_value="${OCC_SIDE_GRAD_CLIP_VALUE}" \
  --occ_latent_clip_value="${OCC_LATENT_CLIP_VALUE}" \
  "${EXTRA_ARGS[@]}"
