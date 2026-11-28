#!/usr/bin/env bash
set -euo pipefail
ROOT=${OCC_QUALIFICATION_ROOT:?Set OCC_QUALIFICATION_ROOT to the isolated output root}
BASE=${OCC_BASE_RUNTIME:?Set OCC_BASE_RUNTIME to the read-only compatible dependency root}
source /opt/hyhal/env.sh
export PYTHONDONTWRITEBYTECODE=1 PYTHONFAULTHANDLER=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="${OCC_CODE_ROOT:-$ROOT/code}:$ROOT/env:${BASE}/python_deps:${BASE}/code/mmdetection3d${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="$ROOT/cache/matplotlib" XDG_CACHE_HOME="$ROOT/cache"
export NUMBA_CACHE_DIR="$ROOT/cache/numba" TORCH_HOME="$ROOT/cache/torch"
export TORCH_EXTENSIONS_DIR="$ROOT/cache/extensions" TRITON_CACHE_DIR="$ROOT/cache/triton"
exec /workspace/env/nusc/bin/python "$@"
