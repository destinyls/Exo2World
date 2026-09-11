#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE="${1:-smoke}"

DATA_ROOT="${DATA_ROOT:-data}"
EVAL_MODE="${EVAL_MODE:-train}"
INFO_FILE="${INFO_FILE:-$DATA_ROOT/nuscenes_interp_12Hz_infos_${EVAL_MODE}.pkl}"
SOURCE_VIDEOS_DIR="${SOURCE_VIDEOS_DIR:-$DATA_ROOT/videos_${EVAL_MODE}}"
STATIC_ROOT="${STATIC_ROOT:-$DATA_ROOT/refined_static_occ005_${EVAL_MODE}}"
TRACKS_ROOT="${TRACKS_ROOT:-$DATA_ROOT/nuscenes_keyframe_tracks_occ005_${EVAL_MODE}}"
DYNAMIC_ROOT="${DYNAMIC_ROOT:-$DATA_ROOT/refined_dynamic_occ005_${EVAL_MODE}}"
OUTPUT_DIR="${OUTPUT_DIR:-$DATA_ROOT/videos_${EVAL_MODE}_occ005}"
RENDER_ROOT="${RENDER_ROOT:-$DATA_ROOT/render_cache_occ005_${EVAL_MODE}}"
LOGS_ROOT="${LOGS_ROOT:-$DATA_ROOT/videos_${EVAL_MODE}_occ005_logs}"

NUM_WORKERS="${NUM_WORKERS:-8}"
SCENE_START="${SCENE_START:-0}"
NUM_SCENES="${NUM_SCENES:-1}"
GPU_IDS="${GPU_IDS:-0,1,2,3,4,5,6,7}"
FRAME_STRIDE="${FRAME_STRIDE:-6}"
MAX_KEYFRAMES="${MAX_KEYFRAMES:-40}"

THREADS_PER_WORKER="${THREADS_PER_WORKER:-2}"
RENDER_CLASS_MIN_VOTE_RATIOS="${RENDER_CLASS_MIN_VOTE_RATIOS:-1:0.35,8:0.35,11:0.35,12:0.35,13:0.30,14:0.30,15:0.30,16:0.30,2:0.30,3:0.30,4:0.30,5:0.30,6:0.30,7:0.30,9:0.30,10:0.30}"
DYNAMIC_MIN_VALID_VOTE_RATIO="${DYNAMIC_MIN_VALID_VOTE_RATIO:-0.40}"
DEPTH_ONLY_UPDATE="${DEPTH_ONLY_UPDATE:-0}"

mkdir -p "$LOGS_ROOT"

IFS=',' read -r -a GPU_LIST <<< "$GPU_IDS"
GPU_COUNT="${#GPU_LIST[@]}"
if [[ "$GPU_COUNT" -eq 0 ]]; then
  echo "GPU_IDS must contain at least one GPU id." >&2
  exit 2
fi

COMMON_ARGS=(
  --dataset_path "$DATA_ROOT"
  --eval_mode "$EVAL_MODE"
  --info_file "$INFO_FILE"
  --source_videos_dir "$SOURCE_VIDEOS_DIR"
  --static_root "$STATIC_ROOT"
  --tracks_root "$TRACKS_ROOT"
  --dynamic_root "$DYNAMIC_ROOT"
  --output_dir "$OUTPUT_DIR"
  --render_root "$RENDER_ROOT"
  --logs_root "$LOGS_ROOT"
  --fine_res 0.05
  --frame_stride "$FRAME_STRIDE"
  --max_keyframes "$MAX_KEYFRAMES"
  --render_class_min_vote_ratios "$RENDER_CLASS_MIN_VOTE_RATIOS"
  --dynamic_min_valid_vote_ratio "$DYNAMIC_MIN_VALID_VOTE_RATIO"
  --skip_existing
)

if [[ "$DEPTH_ONLY_UPDATE" == "1" ]]; then
  COMMON_ARGS+=(--depth_only_update)
fi

run_worker() {
  local worker_id="$1"
  local gpu_id="${GPU_LIST[$((worker_id % GPU_COUNT))]}"
  CUDA_VISIBLE_DEVICES="$gpu_id" \
  OMP_NUM_THREADS="$THREADS_PER_WORKER" \
  MKL_NUM_THREADS="$THREADS_PER_WORKER" \
  OPENBLAS_NUM_THREADS="$THREADS_PER_WORKER" \
  python "$SCRIPT_DIR/build_videos_train_occ005.py" \
    "${COMMON_ARGS[@]}" \
    --worker_id "$worker_id" \
    --num_workers "$NUM_WORKERS"
}

case "$MODE" in
  smoke)
    CUDA_VISIBLE_DEVICES="${GPU_LIST[0]}" \
    OMP_NUM_THREADS="$THREADS_PER_WORKER" \
    MKL_NUM_THREADS="$THREADS_PER_WORKER" \
    OPENBLAS_NUM_THREADS="$THREADS_PER_WORKER" \
    python "$SCRIPT_DIR/build_videos_train_occ005.py" \
      "${COMMON_ARGS[@]}" \
      --scene_start "$SCENE_START" \
      --num_scenes "$NUM_SCENES"
    ;;
  full)
    for worker_id in $(seq 0 "$((NUM_WORKERS - 1))"); do
      run_worker "$worker_id" > "$LOGS_ROOT/render_worker_${worker_id}.out" 2>&1 &
    done
    wait
    python "$SCRIPT_DIR/build_videos_train_occ005.py" \
      "${COMMON_ARGS[@]}" \
      --write_meta_only \
      --strict_meta
    ;;
  *)
    echo "Usage: $0 [smoke|full]" >&2
    exit 2
    ;;
esac

echo "OCC005 production pipeline done: $MODE"
echo "Output dir: $OUTPUT_DIR"
echo "Render cache: $RENDER_ROOT"
echo "Logs root: $LOGS_ROOT"
