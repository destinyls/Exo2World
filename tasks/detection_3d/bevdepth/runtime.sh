#!/usr/bin/env bash
set -euo pipefail
ROOT=${BEVDEPTH_ROOT:?Set new isolated experiment root}
PARENT=${BEVFORMER_PARENT:?Set read-only compatible dependency root}
source /opt/hyhal/env.sh
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT/code:$ROOT/code/upstream:$ROOT/scripts:$ROOT/shared:$PARENT/python_deps:$PARENT/code/mmdetection3d${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="$ROOT/cache/matplotlib" TORCH_HOME="$ROOT/cache/torch"
export XDG_CACHE_HOME="$ROOT/cache" NUMBA_CACHE_DIR="$ROOT/cache/numba"
exec /workspace/env/nusc/bin/python "$@"
