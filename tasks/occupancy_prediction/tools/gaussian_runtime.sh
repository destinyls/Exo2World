#!/usr/bin/env bash
set -euo pipefail
ROOT=${OCC_QUALIFICATION_ROOT:?Set the isolated output root}
source /opt/hyhal/env.sh
export PYTHONDONTWRITEBYTECODE=1 PYTHONFAULTHANDLER=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MAX_JOBS=4
export SPCONV_COALESCE_DUPLICATE_INDICES=1 SPCONV_COALESCE_DUP_MIN_N=0
export PYTHONPATH="${OCC_CODE_ROOT:?Set the frozen adapter revision}"
export MPLCONFIGDIR="$ROOT/gaussian_cache/matplotlib" XDG_CACHE_HOME="$ROOT/gaussian_cache"
export NUMBA_CACHE_DIR="$ROOT/gaussian_cache/numba" TORCH_HOME="$ROOT/gaussian_cache/torch"
export TORCH_EXTENSIONS_DIR="$ROOT/gaussian_cache/extensions" TRITON_CACHE_DIR="$ROOT/gaussian_cache/triton"
exec "${OCC_GAUSSIAN_ENV:-$ROOT/gaussian_env}/bin/python" "$@"
