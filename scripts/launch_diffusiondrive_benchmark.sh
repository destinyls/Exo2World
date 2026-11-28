#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/diffusiondrive_deployment.sh"
NAME=diffusiondrive-gtvirtual-benchmark-${DD_RUN_TAG}
: "${DD_PRIOR_BENCHMARK:?Set DD_PRIOR_BENCHMARK to the read-only preparation cache}"

test -s "$ROOT/code/scripts/run_diffusiondrive_benchmark.py"
command -v fuser >/dev/null
if docker inspect "$NAME" >/dev/null 2>&1; then
    printf 'Existing benchmark container; inspect its status, do not duplicate.\n' >&2
    exit 2
fi
if fuser /dev/kfd >/dev/null 2>&1; then
    printf 'HCU device is in use; refusing to contend with another task.\n' >&2
    exit 3
fi
EVAL_TMP_ROOT="$ROOT/runtime/$NAME/dist_test"
mkdir -p "$EVAL_TMP_ROOT"
docker run -d --pull=never --name "$NAME" --network host --shm-size 32g \
    --device /dev/kfd --device /dev/dri \
    -v /opt/hyhal:/opt/hyhal:ro -v /etc/hfm:/etc/hfm:ro \
    -v "$BASE:/workspace:ro" -v "$PRIOR:/prior:ro" -v "$SIX:/sixslot:ro" \
    -v "$DD_DATASETS:$DD_DATASETS:ro" \
    -v "$ROOT:/benchmark:rw" \
    --mount "type=bind,src=$EVAL_TMP_ROOT,dst=/workspace/code/.dist_test" \
    -v "$DD_PRIOR_BENCHMARK:/prior_benchmark:ro" \
    -e DD_DATASETS \
    -e PYTHONPATH=/benchmark/code/scripts:/workspace/code \
    -e PYTHONPYCACHEPREFIX=/tmp/dd-benchmark-pycache \
    -e MPLCONFIGDIR=/tmp/dd-benchmark-mpl \
    -e TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 -e OMP_NUM_THREADS=4 \
    -e HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 -e CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
    -e NCCL_TOPO_FILE=/prior/provenance/topology_8hcu.xml \
    "$IMAGE" \
    bash -c 'source /opt/hyhal/env.sh; exec /workspace/env/nusc/bin/python -u /benchmark/code/scripts/run_diffusiondrive_benchmark.py --root /benchmark'
