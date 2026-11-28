#!/usr/bin/env bash
set -euo pipefail
ROOT=${BEVFORMER_ROOT:?Set BEVFORMER_ROOT to the isolated experiment directory}
source /opt/hyhal/env.sh
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT/python_deps:$ROOT/code/mmdetection3d:$ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="$ROOT/cache/matplotlib"
export TORCH_HOME="$ROOT/cache/torch"
export XDG_CACHE_HOME="$ROOT/cache"
exec /workspace/env/nusc/bin/python "$@"
