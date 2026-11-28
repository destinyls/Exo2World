#!/usr/bin/env bash
set -euo pipefail
ROOT=${BEVFORMER_ROOT:?Set the new continuation experiment root}
PARENT=${BEVFORMER_PARENT:?Set the read-only original experiment root}
source /opt/hyhal/env.sh
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PARENT/python_deps:$ROOT/code/mmdetection3d:$ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="$ROOT/cache/matplotlib"
export TORCH_HOME="$ROOT/cache/torch"
export XDG_CACHE_HOME="$ROOT/cache"
exec /workspace/env/nusc/bin/python "$@"
