# E2E: Installation to Evaluation

This guide is for the adapted four-camera, open-loop models, not the original
six-camera nuScenes leaderboard configurations. Execute only on reserved devices.
`WORK`, `REPO`, `E2E_INFOS`, `GT` and `DATASETS` are defined in
[environment setup](environments.md) and [data preparation](data.md).
All paths below must be absolute. Keep outputs outside the checkout.

## 1. Source, Environment and Initializer

Select the model in its individual README and use
`python scripts/reproduction/assets.py list --model MODEL` to inspect its assets.
Obtain the initializer through [the asset guide](assets.md), then set
`BACKBONE` to its downloaded `.pth` file. A trained experiment checkpoint is
not an interchangeable backbone initializer. Follow the legacy planning or
modern Gaussian environment instructions before building a runtime.

BEV-Planner and GaussianAD require a separate, pinned upstream checkout:

```bash
python tasks/e2e/common/fetch_sources.py --model "$MODEL" --accept-upstream-terms
```

Only use that command for an externally fetched model. Bundled adapted sources
have their provenance recorded in the source manifests. GenAD and GaussianAD
use explicitly named **map-free** variants; they do not fabricate vector maps.

## 2. Two-Stage Models

For DiffusionDrive set `MODEL=diffusiondrive`, then:

```bash
export RUNTIME="$WORK/runtime-$MODEL"
python tasks/e2e/diffusiondrive/build_two_stage.py \
  --destination "$RUNTIME" --image-protocol gt_virtual_fourcam_native_v2
```

For SparseDrive-S or MomAD set `MODEL=sparsedrive` or `MODEL=momad` instead:

```bash
export RUNTIME="$WORK/runtime-$MODEL"
python tasks/e2e/common/build_sparse_formal.py --model "$MODEL" --destination "$RUNTIME"
```

Build the native operators inside this disposable runtime, not a deployed copy:

```bash
cd "$RUNTIME/projects/mmdet3d_plugin/ops"
MAX_JOBS=2 python setup.py build_ext --inplace
cd "$RUNTIME"
export RUN="$WORK/results-$MODEL"
export ENTRY=two_stage_run.py  # DiffusionDrive
# For SparseDrive-S/MomAD use: export ENTRY=formal.py
python "$ENTRY" prepare --root "$RUN" --runtime "$RUNTIME" \
  --infos "$E2E_INFOS" --datasets "$DATASETS" --backbone "$BACKBONE"
python "$ENTRY" qualify --root "$RUN" --runtime "$RUNTIME" \
  --infos "$E2E_INFOS" --datasets "$DATASETS" --arm gt_only
python "$ENTRY" qualify --root "$RUN" --runtime "$RUNTIME" \
  --infos "$E2E_INFOS" --datasets "$DATASETS" --arm gt_virtual
```

Stop here for a bounded reproduction. Qualification weights are not formal
initialization. To start an explicitly requested campaign, run the following
once per arm, on separate reserved eight-device nodes or sequentially:

```bash
python "$ENTRY" run --root "$RUN" --runtime "$RUNTIME" \
  --infos "$E2E_INFOS" --datasets "$DATASETS" --arm gt_only
# Second arm: the identical command with --arm gt_virtual
```

The fresh protocol is Stage 1 100K and Stage 2 40K, with validation every 2K.
Stage 2 takes **that arm's validation-best Stage 1 model**, not its last model;
optimizer/scheduler initialization follows the stage contract. Record the
selected parent and actual stop step. Historical early stops are not fresh
100K/40K results. Mixed uses pooled proportional sampling; do not compare it
as though it were the older 1:1 experiment. Coordinators perform validation
selection and final Test; never use Test to select a checkpoint.

## 3. Single-Stage Models

For SSR, LAW, BEV-Planner, GenAD map-free or GaussianAD map-free:

```bash
export RUNTIME="$WORK/runtime-$MODEL"
python tasks/e2e/common/build_native_runtime.py --model "$MODEL" \
  --destination "$RUNTIME" --image-protocol gt_virtual_fourcam_native_v2
cd "$RUNTIME"
# GaussianAD only: MAX_JOBS=2 python ops.py --work "$WORK/ops-gaussianad"
python -m e2e_common.qualify --infos "$E2E_INFOS" \
  --output "$WORK/qualification-$MODEL" --master-port 29661
python -m e2e_common.qualification_summary \
  --root "$WORK/qualification-$MODEL" --runtime "$RUNTIME" \
  --output "$WORK/qualification-$MODEL/summary.json"
```

This performs two updates, a new-process full-state recovery to four updates,
and all 340 validation predictions (220 complete futures), separately for each
arm on eight devices. `status.json=passed` and all phase exits must succeed.
The summary converter checks those receipts; it does not manufacture acceptance
or prove long-run convergence. Never hand-write a passing summary.

For LAW, BEV-Planner, GenAD and GaussianAD, the formal sequence is:

```bash
export RUN="$WORK/results-$MODEL"
python formal.py prepare --root "$RUN" --infos "$E2E_INFOS" \
  --backbone "$BACKBONE" --qualification "$WORK/qualification-$MODEL/summary.json"
python formal.py run --root "$RUN" --arm gt_only --scope startup
python formal.py run --root "$RUN" --arm gt_virtual --scope startup
# Only after both startup checks pass, and only when formal training is intended:
python formal.py run --root "$RUN" --arm gt_only --scope formal
# Run the matching gt_virtual command on its reserved node (or sequentially).
```

These four profiles use 100K, proportional pooled sampling and 2K validation.
They automatically evaluate the validation-selected model on Test. Native image
geometry is identity at 1280 x 704; this is not merely the stored image size.

### SSR's Additional Performance Gate

SSR's existing formal entry requires a bounded performance comparison as well
as the qualification summary. It is not provided by a clean clone. Generate it
in this runtime instead of copying an unrelated environment's success:

```bash
for MODE in baseline prefetch_bucket_view; do
  python -m torch.distributed.run --standalone --nproc_per_node=8 \
    -m e2e_common.benchmark --infos "$E2E_INFOS" \
    --output "$WORK/performance/ssr/$MODE" --mode "$MODE"
done
python - "$WORK/performance/ssr" "$WORK/performance/summary.json" <<'PY'
import json, sys
from pathlib import Path
from e2e_common.performance import compare
result = compare(Path(sys.argv[1]))
if not result['numerical_comparison_passed']:
    raise SystemExit('Numerical comparison failed; do not prepare SSR formal training')
with Path(sys.argv[2]).open('x') as stream:
    json.dump({'models': [result]}, stream, indent=2)
PY
python formal.py prepare --root "$WORK/results-ssr" --infos "$E2E_INFOS" \
  --backbone "$BACKBONE" --qualification "$WORK/qualification-ssr/summary.json" \
  --performance "$WORK/performance/summary.json" --image-qualification-at-startup
```

Then use the same `run --scope startup` and `run --scope formal` pair as above.
SSR's default fresh schedule is **40K**, not the historical extended 100K run.
Replaying an authorized 100K schedule requires its exact frozen template via
`--fresh-schedule-template`; do not invent one or silently extend the default.
The comparison above checks short loss/gradient behavior, not long-run accuracy.
The native-image formal profile does not automatically enable prefetch/bucket
optimization. This guide does not change any optimization gate or default.

## 4. Evaluation, Recovery and Released Weights

Retain the run's protocol, runtime identity, complete checkpoints and evaluation
receipts. Accept final results only after successful train/eval exits, complete
rank coverage and validation-only selection. Evaluation uses eight ranks with
scene-atomic collection; changing world size is a new protocol.

Report prefix and pointwise L2 in metres, box collision fractions as percentages,
and percentage-point changes separately from relative percentage changes.
Historical `obj_col` is the GT-footprint diagnostic, not a newly measured model
center collision. These are custom open-loop results, not closed-loop driving
or official nuScenes scores. See [the shared protocol](../../tasks/e2e/common/README.md).

The [22 released packages](assets.md#trained-weights) contain model weights,
configuration and metrics, but **no optimizer/scheduler/per-rank RNG state**.
They cannot satisfy a full-state `--resume`. Match `release.json`, `config.json`,
image protocol, stage and source revision before using one. There is not yet a
universal model-only evaluator that accepts all 22 historical package schemas;
the native campaign evaluators expect their original run context/full-state
manifests. Thus training-through-evaluation is documented above, but a clean
clone plus a model-only package does not by itself reproduce every published
historical number. Do not fabricate missing manifests to get past this check.
