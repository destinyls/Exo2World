#!/usr/bin/env bash
set -euo pipefail
ROOT=${BEVFORMER_ROOT:?Set BEVFORMER_ROOT}
source /opt/hyhal/env.sh
PY=/workspace/env/nusc/bin/python
"$PY" -m pip install --disable-pip-version-check --no-cache-dir --no-deps \
  --target "$ROOT/python_deps" \
  mmsegmentation==0.30.0 lyft-dataset-sdk==0.0.8 trimesh==3.9.29 \
  plyfile==1.0.3 terminaltables==3.1.10 yapf==0.40.1
bash "$ROOT/code/runtime.sh" -c \
  'from bootstrap import register, model_config; register(); from mmdet3d.models import build_model; cfg=model_config(); model=build_model(cfg.model); print("BEVFORMER_MODEL_BUILD_OK", sum(p.numel() for p in model.parameters()))'
