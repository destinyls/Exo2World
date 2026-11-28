#!/usr/bin/env bash
# New environments only. Never installs into an active experiment environment.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TASK="${1:?Usage: setup_env.sh video|planning|detection NEW_ENV cuda|vendor}"
ENV_DIR="${2:?Set a new absolute environment directory}"
PLATFORM="${3:?Choose cuda or vendor explicitly}"
PYTHON="${PYTHON:-python3.10}"
case "$TASK" in
  video) REQUIREMENTS="$ROOT/tasks/video_generation/occ_render/requirements-reproduce.txt" ;;
  planning) REQUIREMENTS="$ROOT/tasks/planning/diffusiondrive/requirements-reproduce.txt" ;;
  detection) REQUIREMENTS="$ROOT/tasks/detection_3d/bevformer/requirements-reproduce.txt" ;;
  *) echo "Unknown task: $TASK" >&2; exit 2 ;;
esac
[[ "$ENV_DIR" = /* && ! -e "$ENV_DIR" ]] || { echo 'Use a new absolute ENV_DIR' >&2; exit 2; }
"$PYTHON" -c 'import sys; assert sys.version_info[:2] == (3, 10), sys.version'
case "$PLATFORM" in
  vendor)
    "$PYTHON" -c 'import torch; assert torch.version.hip, "Use a supported vendor HIP runtime"'
    "$PYTHON" -m venv --without-pip "$ENV_DIR"
    "$PYTHON" "$ROOT/scripts/reproduction/vendor_bridge.py" --environment "$ENV_DIR"
    "$PYTHON" -m pip --python "$ENV_DIR/bin/python" install 'pip==24.3.1'
    ;;
  cuda) "$PYTHON" -m venv "$ENV_DIR" ;;
  *) echo 'Choose cuda or vendor' >&2; exit 2 ;;
esac
PY="$ENV_DIR/bin/python"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PIP_NO_COMPILE=1
"$PY" -m pip install 'pip==24.3.1' 'setuptools==69.5.1' 'wheel==0.45.1' 'ninja==1.11.1.3'
if [[ "$PLATFORM" = cuda ]]; then
  if [[ "$TASK" = video ]]; then
    "$PY" -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
  else
    "$PY" -m pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 --index-url https://download.pytorch.org/whl/cu117
  fi
fi
# Prevent a transitive requirement from replacing the selected accelerator build.
"$PY" - "$ENV_DIR/accelerator-constraints.txt" <<'PY'
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import sys
pins = []
for name in ("torch", "torchvision", "triton", "flash-attn"):
    try:
        pins.append(f"{name}=={version(name)}")
    except PackageNotFoundError:
        if name not in ("triton", "flash-attn"):
            raise
Path(sys.argv[1]).write_text("\n".join(pins) + "\n")
PY
"$PY" -m pip install -c "$ENV_DIR/accelerator-constraints.txt" torch torchvision
"$PY" -m pip install -c "$ENV_DIR/accelerator-constraints.txt" -r "$REQUIREMENTS"
if [[ "$TASK" = video ]]; then
  "$PY" "$ROOT/scripts/reproduction/repair_decord_metadata.py"
fi
if [[ "$TASK" != video ]]; then
  if [[ "$PLATFORM" = cuda ]]; then
    "$PY" -m pip install mmcv-full==1.7.2 -f https://download.openmmlab.com/mmcv/dist/cu117/torch1.13.0/index.html
  elif [[ -n "${MMCV_WHEEL:-}" ]]; then
    "$PY" -m pip install --no-deps "$MMCV_WHEEL"
  else
    # The compiler/toolkit must be from the same vendor image as PyTorch.
    bash "$ROOT/scripts/reproduction/build_mmcv_hip.sh" "$ENV_DIR"
  fi
fi
"$PY" -m pip freeze --all > "$ENV_DIR/resolved-packages.txt"
"$PY" -m pip check
"$PY" "$ROOT/scripts/reproduction/check_env.py" --task "$TASK" --output "$ENV_DIR/environment.json"
