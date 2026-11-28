#!/usr/bin/env bash
set -euo pipefail

ROLE=${1:?Provide gt, mixed, or configure}
source "$(dirname "${BASH_SOURCE[0]}")/diffusiondrive_deployment.sh"
REFERENCE=${DD_REFERENCE:?Set DD_REFERENCE to the accepted reference experiment}
case "$ROLE" in
    gt|configure) NODE=$DD_NODE_GT ;;
    mixed) NODE=$DD_NODE_MIXED ;;
    *) printf 'Invalid formal role\n' >&2; exit 2 ;;
esac
NAME=diffusiondrive-formal-${ROLE}-${DD_RUN_TAG}
hostname -I | tr ' ' '\n' | grep -Fx "$NODE" >/dev/null
if docker inspect "$NAME" >/dev/null 2>&1; then
    printf 'Container already exists; do not duplicate.\n' >&2
    exit 2
fi
if [ "$ROLE" != configure ]; then
    test -s "$ROOT/preflight.json"
    command -v fuser >/dev/null
    if fuser /dev/kfd >/dev/null 2>&1; then
        printf 'Device is in use; refusing to contend with another task.\n' >&2
        exit 3
    fi
fi
docker image inspect "$IMAGE" >/dev/null
EVAL_TMP_ROOT="$ROOT/runtime/$NAME/dist_test"
mkdir -p "$EVAL_TMP_ROOT"
docker run -d --pull=never --name "$NAME" --network host --shm-size 32g \
    --device /dev/kfd --device /dev/dri \
    -v /opt/hyhal:/opt/hyhal:ro -v /etc/hfm:/etc/hfm:ro \
    -v "$BASE:/workspace:ro" -v "$PRIOR:/prior:ro" -v "$SIX:/sixslot:ro" \
    -v "$DD_DATASETS:$DD_DATASETS:ro" \
    -v "$REFERENCE:/pilot_reference:ro" -v "$ROOT:/benchmark:rw" \
    --mount "type=bind,src=$EVAL_TMP_ROOT,dst=/workspace/code/.dist_test" \
    -e DD_BENCHMARK_NODE="$NODE" -e DD_FORMAL_ROLE="$ROLE" \
    -e DD_NODE_GT -e DD_NODE_MIXED -e DD_DATASETS \
    -e PYTHONPATH=/benchmark/code/scripts:/workspace/code \
    -e PYTHONPYCACHEPREFIX=/tmp/dd-formal-pycache -e MPLCONFIGDIR=/tmp/dd-formal-mpl \
    -e TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 -e OMP_NUM_THREADS=4 \
    -e HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 -e CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
    -e NCCL_TOPO_FILE=/prior/provenance/topology_8hcu.xml \
    "$IMAGE" bash -c '
        set -eo pipefail
        source /opt/hyhal/env.sh
        PYTHON=/workspace/env/nusc/bin/python
        if [ "$DD_FORMAL_ROLE" = configure ]; then
            "$PYTHON" /benchmark/code/scripts/configure_diffusiondrive_benchmark.py --root /benchmark --profile formal_10k_40k
            exec "$PYTHON" /benchmark/code/scripts/check_diffusiondrive_formal.py --root /benchmark --reference /pilot_reference
        fi
        exec "$PYTHON" -u /benchmark/code/scripts/run_diffusiondrive_formal_benchmark.py --root /benchmark --role "$DD_FORMAL_ROLE"
    '
