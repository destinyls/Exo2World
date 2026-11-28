#!/usr/bin/env bash
set -euo pipefail
: "${DD_SMOKE_DATASET:?Set DD_SMOKE_DATASET to the exported pilot dataset}"
source /opt/hyhal/env.sh
export PYTHONPATH=/workspace/code
export PYTHONPYCACHEPREFIX=/tmp/virtual-rgb-smoke-pycache
export MPLCONFIGDIR=/tmp/virtual-rgb-smoke-mpl
export CUDA_VISIBLE_DEVICES=0
export HIP_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
cd /workspace/code
exec /workspace/env/nusc/bin/python /audit/code/scripts/smoke_virtual_rgb_diffusiondrive.py \
  --base-config /workspace/code/projects/configs/diffusiondrive_configs/gt_vehicle_fourcam_6000.py \
  --code-root /workspace/code \
  --infos-root /audit/model_infos \
  --dataset-root "$DD_SMOKE_DATASET" \
  --output-dir /audit/model_smoke
