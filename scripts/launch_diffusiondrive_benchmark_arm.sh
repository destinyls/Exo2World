#!/usr/bin/env bash
set -euo pipefail

ARM=${1:?Provide gt_only or gt_virtual}
source "$(dirname "${BASH_SOURCE[0]}")/diffusiondrive_deployment.sh"
case "$ARM" in
    gt_only) NODE=$DD_NODE_GT ;;
    gt_virtual) NODE=$DD_NODE_MIXED ;;
    *) printf 'Invalid benchmark arm\n' >&2; exit 2 ;;
esac
NAME=diffusiondrive-${ARM//_/-}-parallel-${DD_RUN_TAG}
QUALIFY=${DD_EVAL8_QUALIFY:-0}
if [ "$QUALIFY" = 1 ]; then
    NAME=$NAME-eval8-qualification
fi
test -s "$ROOT/parallel_assignment.json"
hostname -I | tr ' ' '\n' | grep -Fx "$NODE" >/dev/null
if docker inspect "$NAME" >/dev/null 2>&1; then
    printf 'Existing arm container; inspect its state, do not duplicate.\n' >&2
    exit 2
fi
if [ "$ARM" = gt_virtual ] || [ "$QUALIFY" = 1 ] || [ -f "$ROOT/parallel/evaluation_execution.json" ]; then
    command -v fuser >/dev/null
    if fuser /dev/kfd >/dev/null 2>&1; then
        printf 'Device is in use; refusing to contend with another task.\n' >&2
        exit 3
    fi
fi
docker image inspect "$IMAGE" >/dev/null
EVAL_TMP_ROOT="$ROOT/runtime/$NAME/dist_test"
mkdir -p "$EVAL_TMP_ROOT"
RUNNER=run_diffusiondrive_benchmark_arm.py
if [ -f "$ROOT/parallel/evaluation_execution.json" ] || [ "$QUALIFY" = 1 ]; then
    RUNNER=run_diffusiondrive_eval8_benchmark.py
fi
docker run -d --pull=never --name "$NAME" --network host --shm-size 32g \
    --device /dev/kfd --device /dev/dri \
    -v /opt/hyhal:/opt/hyhal:ro -v /etc/hfm:/etc/hfm:ro \
    -v "$BASE:/workspace:ro" -v "$PRIOR:/prior:ro" -v "$SIX:/sixslot:ro" \
    -v "$DD_DATASETS:$DD_DATASETS:ro" \
    -v "$ROOT:/benchmark:rw" \
    --mount "type=bind,src=$EVAL_TMP_ROOT,dst=/workspace/code/.dist_test" \
    -e DD_BENCHMARK_NODE="$NODE" -e DD_BENCHMARK_ARM="$ARM" \
    -e DD_BENCHMARK_RUNNER="$RUNNER" \
    -e DD_EVAL8_QUALIFY="$QUALIFY" \
    -e PYTHONPATH=/benchmark/code/scripts:/workspace/code \
    -e PYTHONPYCACHEPREFIX=/tmp/dd-benchmark-pycache \
    -e MPLCONFIGDIR=/tmp/dd-benchmark-mpl \
    -e TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 -e OMP_NUM_THREADS=4 \
    -e HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 -e CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
    -e NCCL_TOPO_FILE=/prior/provenance/topology_8hcu.xml \
    "$IMAGE" \
    bash -c 'source /opt/hyhal/env.sh; args=(--root /benchmark --arm "$DD_BENCHMARK_ARM"); if [ "$DD_EVAL8_QUALIFY" = 1 ]; then args+=(--qualify); fi; exec /workspace/env/nusc/bin/python -u "/benchmark/code/scripts/$DD_BENCHMARK_RUNNER" "${args[@]}"'
