#!/usr/bin/env bash
# Build in the new environment only; never patch the image's packages.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_DIR="${1:?Pass the new environment directory}"
PY="$ENV_DIR/bin/python"
BUILD="$ENV_DIR/mmcv-build"
mkdir "$BUILD"
"$PY" -m pip download --no-deps --no-binary :all: mmcv-full==1.7.2 -d "$BUILD"
tar -xzf "$BUILD/mmcv-full-1.7.2.tar.gz" -C "$BUILD"
patch --batch --forward -d "$BUILD/mmcv-full-1.7.2" -p1 < "$ROOT/mmcv-1.7.2-hip-half.patch"
sha256sum "$BUILD/mmcv-full-1.7.2.tar.gz" "$ROOT/mmcv-1.7.2-hip-half.patch" > "$BUILD/inputs.sha256"
MMCV_WITH_OPS=1 FORCE_CUDA=1 MAX_JOBS="${MAX_JOBS:-4}" \
  "$PY" -m pip wheel --no-build-isolation --no-deps "$BUILD/mmcv-full-1.7.2" -w "$BUILD/wheels"
"$PY" -m pip install --no-deps "$BUILD"/wheels/mmcv_full-1.7.2-*.whl
sha256sum "$BUILD"/wheels/*.whl > "$BUILD/wheels.sha256"
