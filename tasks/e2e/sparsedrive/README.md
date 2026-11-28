# SparseDrive: Map-Free GT / Virtual Comparison

## Reproduce from a Fresh Checkout

Model key: `sparsedrive`. Initializer catalog key: `resnet50_legacy`.

1. Create the model's isolated [environment](../../../docs/reproduction/environments.md); install its native operators and retain the resolved package versions.
2. Acquire authorized [GT/RGB Virtual data and the initializer](../../../docs/reproduction/assets.md), then generate the shared [infos and frozen splits](../../../docs/reproduction/data.md).
3. Set the following model selection, then follow the complete [installation-to-evaluation workflow](../../../docs/reproduction/e2e.md). Follow the two-stage section (100K Stage 1, 40K Stage 2) and preserve each arm's validation-best parent.
4. Keep outputs outside the checkout. Accept recovery/evaluation receipts before launching a formal run; select on Val and report Test separately.

```bash
export MODEL=sparsedrive
python scripts/reproduction/assets.py list --model "$MODEL"
python scripts/reproduction/assets.py show --asset resnet50_legacy
```

Trained packages: `sparsedrive-s_gt_only_stage1`, `sparsedrive-s_gt_only_best`, `sparsedrive-s_gt_virtual_stage1`, `sparsedrive-s_gt_virtual_best`. These require owner authorization and do not include full recovery state.

[Current verification scope](../../../docs/reproduction/validation.md) distinguishes CPU contracts, historical HCU evidence and new accelerator checks. The detailed sections below retain their original variant, schedule and resolution; do not mix historical recipes with the explicit native-image workflow above.


## Native 100K + 40K Campaign

The opt-in [formal builder](../common/build_sparse_formal.py) preserves the native
SparseDrive-S planner and builds a new runtime with 1280 x 704 input, Stage1
100,000 updates and Stage2 40,000 updates. Both arms start from ImageNet-only
backbone initialization. Mixed traverses randomized pooled temporal groups in
chronological order, giving sample-count-proportional exposure, not fixed 1:1 slots.
Global batches remain 64 / 48 for the two stages. Every 2,000 updates the runner
saves full state, validates on eight ranks, then resumes. Stage2 uses its own
Stage1's best validation detection mAP checkpoint with fresh optimizer/scheduler.
Stage2 selection uses lowest validation mean prefix-L2; the held-out test is run
once. Older entrypoints and the historical budgets below are unchanged.

```bash
python tasks/e2e/common/build_sparse_formal.py --model sparsedrive --destination /new/runtime
# In the deployed environment, run formal.py prepare, qualify (both arms), then run.
python /new/runtime/formal.py --help
```

The two paired qualification receipts must pass before either formal arm starts.
Native-image accelerator qualification is not implied by the older low-resolution receipts.

**Native images:** `build_runtime.py --image-protocol gt_virtual_fourcam_native_v2`
creates a separate 1280 x 704 runtime for both stages.
See [image protocols](../common/IMAGE_PROTOCOL.md) for geometry and recovery rules.
Existing examples/results below retain v1 unless explicitly labeled otherwise.

The [common E2E protocol](../common/README.md) documents the exact data split,
coordinates, eligibility and metrics also used by DiffusionDrive and the new
MomAD adapter. Existing runs keep their immutable configs and entrypoints.

This module adapts SparseDrive-S to the project's four-camera GT Vehicle and
Virtual datasets. It is **not a reproduction of full-map SparseDrive on nuScenes**.
Source is pinned to upstream commit `fbadea693cbef3f3daea7705e521c0dd3321605c`
under its MIT license. Existing DiffusionDrive and BEVFormer runs are not modified.

## Training Contract

- Both arms train Stage1 on their own training split. Stage2 loads only the same
  arm's newly trained Stage1, with a new optimizer and Stage2 schedule.
- No nuScenes-trained model checkpoint or nuScenes-fitted anchor is permitted.
  ImageNet-only ResNet-50 pretraining remains allowed and must be recorded by hash.
- Stage1 trains detection, tracking, image features and auxiliary depth. Stage2
  additionally trains the native SparseDrive motion and planning heads jointly.
- There are no reliable vector-map labels. The map head, map losses, map
  vectorization and all planner cross-map attention are removed, not frozen.
- Missing measured CAN remains the existing explicit zero ego-status fallback.
  This is not measured CAN and limits comparison with the original paper.
- Physical cameras: FRONT, RIGHT, LEFT, BACK. Source images are 1280 x 704;
  model images are 704 x 256 after the established resize/crop augmentation.
- Use the existing recording-disjoint train/val/test contract. Train uses all
  five interleaved 2 Hz phases. Only held-out GT validation selects checkpoints;
  test is used once after selection. No Virtual test data enters anchor fitting.

## Budgets

The paper's SparseDrive-S schedules are Stage1 100 epochs and Stage2 10 epochs.
The user-approved budget is **120 / 20 pooled-count-equivalent epochs** per arm.
`configure.py --policy equal_pooled_epochs` freezes that policy before launch.

| Arm | Training anchors | Stage1, batch 64 | Stage2, batch 48 |
| --- | ---: | ---: | ---: |
| GT-only | 10,368 | 19,440 steps | 4,320 steps |
| GT+Virtual | 53,379 | 100,086 steps | 22,242 steps |

These are pooled-count-equivalent epochs, not claims of uniform unique coverage.
Mixed batches use exact 1:1 chronological GT/Virtual slots. At the above budgets,
GT and Virtual have different repetition rates. The alternative `equal_steps`
uses the longer mixed budget for **both** arms. Neither policy equates GT exposure
or wall-clock time; reports must state both stage budgets and sampling exposures.

Under the approved balanced sampling, mixed Stage1 corresponds to approximately
308.91 GT passes and 74.46 Virtual passes; mixed Stage2 to 51.49 GT passes and
12.41 Virtual passes. These are draw-count equivalents, not unique coverage.
The GT-only equivalents are 120 and 20. Training sufficiency is assessed from
convergence and validation, not guaranteed by the epoch label.

Stage2 uses 20 equally spaced validation candidates, minimum mean prefix-L2,
earlier step on ties, then one held-out test. Report 1/2/3-second and mean L2,
prefix and pointwise center/box collisions, not just an average. Paired seed0 is
an initial comparison, not evidence of statistical significance or closed-loop gain.
Stage1 passes its final checkpoint to the same arm's Stage2; no public Stage1 or
smoke checkpoint initializes a formal run.

## Isolated Runtime

`upstream/` contains the pinned model and a small optional-map guard in
`motion_planning_head.py`. `build_runtime.py` copies it into a **new** runtime and
overlays the tested dataset, sampler, full-state runner, evaluation and HCU
attention/ops infrastructure from the sibling DiffusionDrive module. It never
copies the DiffusionDrive planner, task checkpoints or fitted anchors. The
runtime manifest records all source hashes and overlay paths.

The builder also installs `stable_depth.py` for supervised depth training. It
preserves the exponential forward and ordinary gradients, but returns the
mathematical zero derivative when a finite log-depth overflows `exp` and the
downstream clipping or mask supplies zero gradient. This avoids `0 * inf = NaN`
without skipping samples, changing loss scaling, or disabling non-finite guards.
Active overflow and non-finite inputs still fail. Inference uses the original
path. Existing installed runtimes are never modified by this builder.

```bash
python tasks/e2e/sparsedrive/build_runtime.py --destination <new-runtime>
```

Use the existing isolated legacy MMCV 1.7.2 / MMDetection environment with a
matching native aggregation extension. The tested Lingchu environment is Python
3.10 / vendor PyTorch 2.7.1; this is not a generic CUDA installation recipe.
CUDA users should follow `upstream/docs/quick_start.md` and compile native ops for
their own Torch/CUDA ABI. Run from the new runtime; never insert a sibling model's
`projects/` package ahead of it on `PYTHONPATH`.

## Train-Only Anchors

Run once per arm, with `gt_train.pkl` or `mixed_train.pkl` respectively:

```bash
python <new-runtime>/fit_anchors.py --infos <frozen-infos>/gt_train.pkl \
  --output <new-experiment>/anchors/gt_only
python <new-runtime>/fit_anchors.py --infos <frozen-infos>/mixed_train.pkl \
  --output <new-experiment>/anchors/gt_virtual
```

Receipts record split hashes, class/command observation counts and array hashes.
Clustering is deterministic MiniBatchKMeans. Missing motion classes have an
explicit stationary prior, not fabricated labels; missing commands use pooled
training-only trajectories and are flagged. Neither reads validation/test or
public nuScenes anchors. Coordinate conversion is the existing single transform
`model_x=-native_y, model_y=native_x`; do not rotate converted labels again.

## Qualification Before Launch

`qualify.py` uses an isolated `qualification/<attempt>/<arm>/` directory. It requires a real
accelerator and native ops, runs two updates in each stage, performs full-state
resume to step three, transfers the smoke Stage1 to smoke Stage2, and checks two
finite six-waypoint predictions. Formal per-rank batches are preserved (8 / 6).
Successful exit, all rank checkpoint/restore receipts and prediction receipts
are required. Qualification weights must never initialize formal runs.

CPU contracts: `python -m unittest discover -s tests -p 'test_sparsedrive_map_free.py'`.
CPU checks alone do not prove GPU correctness or convergence. Formal training
and benchmark results are not claimed until their separate receipts exist.

Legacy reentrant ResNet activation checkpointing is disabled in this adaptation:
it conflicts with the current DDP unused-parameter detection. Both arms use the
same setting. This trades recomputation for memory; original model widths and
per-rank batch sizes are unchanged.

## Formal Entry Points

After qualification has produced the matching runtime receipt:

```bash
python configure.py --root <experiment> --runtime <runtime> --infos <frozen-infos> \
  --datasets <dataset-parent> --backbone <assets>/resnet50-19c8e357.pth \
  --policy equal_pooled_epochs
python run_experiment.py --root <experiment> --runtime <runtime> --arm gt_only
python run_experiment.py --root <experiment> --runtime <runtime> --arm gt_virtual
```

Run each arm on an independently assigned idle eight-device node, or sequentially
on one idle node. Never overlap the two arms on the same eight devices. Configuration
and runtime hashes are checked before launching. Full model/optimizer/scheduler,
AMP, sampler, RNG and temporal states are saved every 500 steps and at candidate
and final steps. Failures stop without silent retries. `evaluate.py` uses native
SparseDrive predictions, without DiffusionDrive's noise-stream modification, and
checks eight-rank ordered, scene-atomic coverage.

### Input Throughput

`parallel_input.py` optionally runs image decoding, resize/crop and depth-map
projection across four camera threads. It retains the pinned geometry/depth
implementation and joins every camera operation before returning the sample.
Photometric randomness, chronological sampling, batch size and `workers_per_gpu=0`
are unchanged. There is no batch prefetch whose state would escape a checkpoint.

Before enabling it, check real GT and Virtual samples in the deployment environment:

```bash
python validate_parallel_input.py --runtime <qualified-runtime> \
  --config <experiment>/configs/gt_virtual_stage1_seed0.py \
  --output <experiment>/performance/validation.json
```

The receipt checks complete input tensors/metadata and CPU random streams for
serial, two-thread and four-thread processing, records paired timings, and pins
the implementation hashes. `run_experiment.py --input-threads 4
--input-validation <receipt>` refuses missing or changed evidence. For an existing
run, stop only its assigned container after checking its full-state bundle, preserve
its logs/configuration, and use a separate operational root with the same frozen
protocol and output directories. Pass `--resume-stage1 <full_iter_N/manifest.json>`
to restore optimizer, scheduler, RNG, sampler and temporal state; do not use a
model-only restart or change the LR horizon. Uncheckpointed updates are replayed.
Stage2 subsequently uses the same optimized input path with its original budget.
Evaluation still uses the original implementation.

The 2026-10-16 paired CPU check covered 12 GT and 12 Virtual samples with exact
output/RNG equality. Mean preprocessing time was 0.278 seconds serial versus
0.096 seconds with four threads; this is an input-path benchmark, not a claim of
2.9x end-to-end training acceleration. Subsequent live Stage1 windows measured
GT-only at 3.85 -> 2.13 seconds/step and Mixed at 3.58 -> 2.02 seconds/step, about
1.8x throughput on each arm's unchanged eight-device node. These are adjacent
training windows excluding resume warmup and checkpoint records, not a controlled
whole-run benchmark or evidence of improved planning accuracy. Both arms restored
all eight ranks' full state; Stage2 throughput has not yet been measured.

For additional CPU overlap, `batch_input.py` supports synchronous processing of
the current batch. Augmentation decisions are made in the original sample order
on the main thread. Each photometric transform then uses an isolated copy of its
recorded NumPy random state while preserving the original transform arithmetic.
Four sample threads share eight camera threads and join before the batch returns.
There is no future-batch prefetch, sampler lookahead or change to model precision,
batch size, domain ratio, optimizer or schedule. The implementation rejects an
unknown transform pipeline instead of silently parallelizing it.

```bash
python validate_batch_input.py --runtime <qualified-runtime> --root <experiment> \
  --camera-threads 8 --batch-threads 4 \
  --output <experiment>/performance/batch-validation.json
# Use a separate operational root when handing off an existing experiment.
python run_experiment.py --root <operational-root> --runtime <qualified-runtime> \
  --arm gt_virtual --input-threads 8 --batch-threads 4 \
  --input-validation <experiment>/performance/batch-validation.json \
  --resume-stage1 <full_iter_N/manifest.json>
```

The batch validator exercises both stages and both arms through the real sampler
and DataLoader, including reconstruction at a batch boundary. The 2026-10-16 CPU
check covered 112 sample instances: all input tensors/metadata, Python/NumPy/CPU
Torch RNG and sampler states matched native serial loading and camera-only v1.
Mean input time was 0.736 seconds/batch with camera-only v1 and 0.335 seconds/batch
with batch parallelism; these timings alone do not establish GPU training speed.
`benchmark_batch_input.py` separately compares 50 eight-rank updates per mode from
one full-state checkpoint, keeping the original LR horizon. Benchmark updates
are isolated from the formal run. It checks input hashes, RNG, sampler, LR and
finite near-equal initial losses, and excludes warmup/checkpoint timing windows.
Require an end-to-end gain before deployment; retain the qualified camera-only
path as a fallback. Evaluation continues to use the original implementation.

The qualified Mixed Stage1 A/B run resumed both modes from step 3000 and stopped
at 3050. Post-warmup windows measured 1.988 seconds/step for camera-only v1 versus
1.521 for batch-parallel v2: 30.8% higher throughput, or 23.5% less time per step.
Data time fell from 0.830 to 0.380 seconds/step. All eight ranks matched audited
image hashes and final RNG/sampler/LR states. Initial losses were finite and
within the configured tolerance (maximum absolute difference 0.0124); HCU
training is not claimed to be bitwise identical. These results qualify input
execution, not final accuracy or Stage2 GPU throughput. The formal run resumed
again from the original step-3000 bundle, without reusing benchmark updates.

`compact_input.py` is an optional further candidate. It keeps native uint8 pixels
until the unchanged PIL resize, avoiding the full-resolution uint8 -> float32 ->
uint8 round trip, and distributes the original normalization calls across camera
threads. Only the qualified camera8/batch4 pipeline is accepted; missing resize,
non-uint8 sources and unqualified receipts are rejected. To qualify it, add
`--compact-input` to `validate_batch_input.py`, then pass the matching receipt and
flag to the training coordinator. Compare against the current batch-parallel
baseline with `benchmark_batch_input.py --baseline input_v2 --compact-input
--updates 100` before deployment. CPU input savings alone are insufficient to
select this candidate; retain the preceding qualified implementation when the
eight-rank throughput gain is below the benchmark's 5% threshold.

This candidate was **not selected for the formal experiment**. The 2026-10-16
CPU check passed all 112 sample instances, but the isolated eight-rank,
100-update-per-mode comparison from step 4000 measured only 1.525 -> 1.494
seconds/step (2.1% higher throughput, below the 5% gate). Audited initial image,
LR and scaler values matched, but rank 2 at step 4002 exceeded the existing loss
tolerance: 13.20444 versus 13.16922, an absolute difference of 0.03522. This does
not establish the cause of numerical divergence; no tolerance was relaxed.
Both benchmark modes exited successfully, but qualification failed. Mixed
therefore resumed the qualified v2 implementation from the original step-4000
full-state bundle; GT-only remained on v2 throughout. Benchmark updates are not
part of either formal training run. Keep compact input experimental and off by
default; the CPU receipt alone does not qualify it for this formal experiment.

The 2026-10-16 Lingchu qualification passed both arms' eight-device Stage1 and
Stage2 updates, full-state resumption, within-arm stage transfer and two-frame
native prediction. A separate eight-rank validation check produced all 340
predictions with 220 complete-future examples entering metrics. Those smoke
weights are not formal initializations or benchmark results. The local launch
record is under `outputs/sparsedrive-benchmark/20261016/`.

The experiment directory owns `anchors/`, `assets/`, `configs/`, `runs/`,
`qualification/`, `execution/` and `evaluation/`. Do not place these in source or
commit private paths/data/weights. Existing experiments remain read-only.

References: [SparseDrive paper](https://arxiv.org/html/2405.19620v2),
[official code](https://github.com/swc-17/SparseDrive).
