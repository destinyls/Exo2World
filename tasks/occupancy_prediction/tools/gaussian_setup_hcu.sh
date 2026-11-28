#!/usr/bin/env bash
# Run inside the isolated qualification container. Existing environments stay read-only.
set -euo pipefail
ROOT=${OCC_QUALIFICATION_ROOT:?Set isolated output root}
CODE=${OCC_CODE_ROOT:?Set frozen adapter revision}
source /opt/hyhal/env.sh
export PYTHONDONTWRITEBYTECODE=1 MAX_JOBS=4 OMP_NUM_THREADS=4
export PIP_CACHE_DIR="$ROOT/gaussian_cache/pip" XDG_CACHE_HOME="$ROOT/gaussian_cache"
INDEX=${OCC_PIP_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}
unset PYTHONPATH
test ! -e "$ROOT/gaussian_env"
python3 -m venv --without-pip --system-site-packages "$ROOT/gaussian_env"
PY="$ROOT/gaussian_env/bin/python"
"$PY" -m pip install --index-url "$INDEX" mmengine==0.10.7 mmdet==3.0.0 \
  mmsegmentation==1.0.0 yapf==0.40.1 prettytable==3.10.2 ftfy==6.2.3 \
  setuptools==75.8.0 wheel opencv-python==4.11.0.86 'numpy<2' \
  huggingface-hub==0.26.5 safetensors==0.4.5 jaxtyping==0.2.36 typeguard==2.13.3 \
  tensorboard==2.18.0
"$PY" -m pip install --index-url "$INDEX" --no-deps \
  -r "$CODE/tasks/occupancy_prediction/gaussianformer/requirements-hcu.txt"
export PYTORCH_ROCM_ARCH=${PYTORCH_ROCM_ARCH:-$("$PY" -c 'import torch; print(torch.cuda.get_device_properties(0).gcnArchName.split(":")[0])')}
PYTHONPATH="$CODE" "$PY" -m tasks.occupancy_prediction.gaussianformer.dependencies \
  --source "$ROOT/gaussian_deps/mmcv2" --work "$ROOT/gaussian_deps/mmcv2_build"
cd "$ROOT/gaussian_deps/spconv-das"
CXX=hipcc "$PY" -m pip install --no-deps --no-build-isolation .
"$PY" -m pip freeze --local
