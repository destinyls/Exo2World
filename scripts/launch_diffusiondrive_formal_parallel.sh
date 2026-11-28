#!/usr/bin/env bash
set -euo pipefail
ROLE=${1:?Provide gt_long or gt_short}
source "$(dirname "${BASH_SOURCE[0]}")/diffusiondrive_deployment.sh"
REFERENCE=${DD_REFERENCE:?Set DD_REFERENCE to the accepted reference experiment}
: "${DD_NODE_GT_LONG:?Set DD_NODE_GT_LONG to the independent long-budget node}"
export DD_NODE_GT_LONG
case "$ROLE" in
    gt_short) NODE=$DD_NODE_GT ;;
    gt_long) NODE=$DD_NODE_GT_LONG ;;
    *) printf 'Invalid parallel formal role\n' >&2; exit 2 ;;
esac
NAME=diffusiondrive-formal-${ROLE}-${DD_RUN_TAG}
hostname -I | tr ' ' '\n' | grep -Fx "$NODE" >/dev/null
if docker inspect "$NAME" >/dev/null 2>&1; then
    printf 'Container already exists; refusing duplicate launch.\n' >&2
    exit 2
fi
test -s "$ROOT/parallel/three_node_assignment.json"
test -s "$ROOT/logs/gt_only_40k_seed0_train.log"
if [ "$ROLE" = gt_long ]; then
    command -v fuser >/dev/null
    if fuser /dev/kfd >/dev/null 2>&1; then
        printf 'Devices are occupied; refusing contention.\n' >&2
        exit 3
    fi
else
    # This role waits without opening devices until the old coordinator releases gt.lock.
    test "$(docker inspect --format '{{.State.Running}}' "diffusiondrive-formal-gt-${DD_RUN_TAG}")" = true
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
    -e DD_NODE_GT -e DD_NODE_MIXED -e DD_NODE_GT_LONG \
    -e PYTHONPATH=/benchmark/code/scripts:/workspace/code \
    -e PYTHONPYCACHEPREFIX=/tmp/dd-formal-pycache -e MPLCONFIGDIR=/tmp/dd-formal-mpl \
    -e TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 -e OMP_NUM_THREADS=4 \
    -e HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 -e CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
    -e NCCL_TOPO_FILE=/prior/provenance/topology_8hcu.xml \
    "$IMAGE" bash -c '
        set -eo pipefail
        source /opt/hyhal/env.sh
        exec /workspace/env/nusc/bin/python -u /benchmark/parallel/three_node_code/run_diffusiondrive_formal_parallel.py --root /benchmark --role "$DD_FORMAL_ROLE"
    '
