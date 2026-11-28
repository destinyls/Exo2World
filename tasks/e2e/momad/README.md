# MomAD: Four-Camera GT / Virtual Adapter

## Reproduce from a Fresh Checkout

Model key: `momad`. Initializer catalog key: `resnet50_legacy`.

1. Create the model's isolated [environment](../../../docs/reproduction/environments.md); install its native operators and retain the resolved package versions.
2. Acquire authorized [GT/RGB Virtual data and the initializer](../../../docs/reproduction/assets.md), then generate the shared [infos and frozen splits](../../../docs/reproduction/data.md).
3. Set the following model selection, then follow the complete [installation-to-evaluation workflow](../../../docs/reproduction/e2e.md). Follow the two-stage section (100K Stage 1, 40K Stage 2) and preserve each arm's validation-best parent.
4. Keep outputs outside the checkout. Accept recovery/evaluation receipts before launching a formal run; select on Val and report Test separately.

```bash
export MODEL=momad
python scripts/reproduction/assets.py list --model "$MODEL"
python scripts/reproduction/assets.py show --asset resnet50_legacy
```

Trained packages: `momad_gt_only_stage1`, `momad_gt_only_best`, `momad_gt_virtual_stage1`, `momad_gt_virtual_best`. These require owner authorization and do not include full recovery state.

[Current verification scope](../../../docs/reproduction/validation.md) distinguishes CPU contracts, historical HCU evidence and new accelerator checks. The detailed sections below retain their original variant, schedule and resolution; do not mix historical recipes with the explicit native-image workflow above.


## Native 100K + 40K Campaign

Use `python tasks/e2e/common/build_sparse_formal.py --model momad --destination /new/runtime`
for the new, opt-in formal entrypoint. It retains MomAD's native detector,
momentum planner and full-state history restoration. Input is 1280 x 704;
Stage1 / Stage2 budgets are 100K / 40K and global batches are 64 / 48.
Mixed uses sample-count-proportional pooled temporal sampling, not the historical
1:1 qualification recipe below. Stage1's best validation detection mAP checkpoint
initializes Stage2 with fresh optimizer/scheduler. Full-state saving and eight-rank
validation happen every 2K; Stage2 selects lowest validation mean prefix-L2,
then evaluates the held-out test once.

The new runtime exposes `formal.py prepare`, `qualify` and `run`; both arms must
pass native-image eight-rank training/resume/evaluation before formal dispatch.
Install `requirements-fourcam.txt` in an isolated environment or task-local overlay.
The historical 704 x 256 receipts below do not establish native-image readiness.

**Native images:** `build_runtime.py --image-protocol gt_virtual_fourcam_native_v2`
creates a separate 1280 x 704 runtime for both stages.
See [image protocols](../common/IMAGE_PROTOCOL.md); existing experiments stay frozen.

The new isolated adapter uses MomAD's metadata-guided `Sparse4DHead` and
`MotionPlanningHeadroboAD`, using the [common E2E protocol](../common/README.md).
Historical nuScenes reproduction remains separate; it is not a GT/Virtual result.

## Four-Camera Workflow

`build_runtime.py` copies the historical HCU snapshot into a **new** runtime,
overlays the existing data/runner/metric infrastructure and records source hashes.
It refuses an existing directory or an unexpected source revision. Existing
snapshots and running experiments are never patched in place.

The adapter removes unavailable map supervision and cross-map attention. It
replaces the hardcoded nuScenes singleton and first-item-only history reset with
per-slot scene/phase/time identity. It registers the next-token predictor once,
fixes slot-local query indexing and adds momentum state to full-state recovery.
These are declared changes, not bitwise equivalence to the historical model.
The native decoder's unrefined planning output remains the metric target;
refined outputs remain auxiliary training outputs. HCU retains the historical
`grid_sample` aggregation fallback, not a claim of native CUDA equivalence.

The detector follows the historical validated checkpoint metadata, not the
unfinished public Stage1 `denoise` experiment (which creates an unregistered
module inside forward and enters `pdb`). Original files remain unchanged.

```bash
python tasks/e2e/momad/build_runtime.py --destination /absolute/new-runtime
# In an independent model environment, from the new runtime:
python fit_anchors.py --infos /absolute/frozen-infos/gt_train.pkl \
  --output /absolute/new-priors/gt_only
python fit_anchors.py --infos /absolute/frozen-infos/mixed_train.pkl \
  --output /absolute/new-priors/gt_virtual
python qualify.py --root /absolute/new-qualification \
  --runtime /absolute/new-runtime --infos /absolute/frozen-infos \
  --datasets /absolute/datasets --backbone /absolute/resnet50-19c8e357.pth \
  --priors /absolute/new-priors --attempt first
```

Install `requirements-fourcam.txt` only in the independent environment or a
task-specific target; it adds `fastdtw==0.3.4`. Reuse immutable common infos and
ImageNet R50, not nuScenes task weights. Raw data and existing environments should
be read-only. Verified train-only priors may be reused only with matching hashes.

Qualification reserves eight idle devices, uses the existing chronological 1:1
Mixed sampler, global batches 64/48, seed zero and workers zero. Each arm performs
**four updates per stage**, saving at two and resuming to four; each Stage2 loads
only its own new Stage1. Both arms then run complete eight-rank validation:
340 predictions, 220 complete-future anchors. Test is not used for tuning.

Logs, configs, full states, real tensor shapes, per-rank restoration/coverage and
metrics live under `qualification/<attempt>/`. Only both arms passing produces a
final receipt. Use a new attempt after failure; preserve failed evidence. This is
interface qualification, not useful planning quality or a formal training run.

`configure.make_config(...)` accepts explicit budgets and initialization for
future comparisons. Agree budgets, seeds, sampling and validation candidates
before formal runs; never extend the qualification schedule into a real study.
`launch_qualification.py` supports the shared batch interface without starting
a formal campaign. Historical train/evaluate entries remain nuScenes-only.

## Source and Provenance

Local source directories were moved without rewriting model files:

```text
momad/
  upstream/                   # Original checkout and upstream subprojects
  adapted/open_loop/          # HCU-adapted open-loop implementation
  patches/                    # Historical compatibility patches
  README.md
```

Upstream is `adept-thu/MomAD`, revision
`7d2247605364e1aba8d7ba4e99f57d01fc452f8c`. Preserve its license and authorship.
Prior `reproductions/momad/{upstream,adapted,patches}` paths remain local aliases.
Historical configs, scripts, reports and logs stay in that reproduction directory;
they are not portable templates for a new public deployment.

The source release includes the portable adapter and `adapted/open_loop/`, with
the original MIT notice at `adapted/LICENSE`. It excludes the historical
`upstream/` clone, private patch archives, closed-loop assets and deployment
settings. The four-camera builder consumes the included adapted tree; a second
MomAD clone is not required for it. A vanilla upstream clone is not equivalent
to this adapted runtime. Legacy nuScenes commands may require external assets.

## Environment and Data

Use an independent legacy MMCV/MMDetection environment. Historical HCU training
used vendor PyTorch 2.7.1/DTK25 and operator adaptations, not a portable CUDA
lockfile or proof of native-operator parity. Local
`adapted/open_loop/requirement.txt` and `adapted/open_loop/docs/quick_start.md`
describe upstream dependencies. Do not install over an active model environment.

Prepare nuScenes images, annotations, temporal infos and training-only anchors
for the chosen config. Record initializer hashes, geometry, temporal cadence
and sample eligibility. The historical trained recipe used checkpoint metadata,
not the different public default recipe. Do not silently substitute either.

## Historical Entrypoints

Native tools run from `adapted/open_loop/`, with absolute config and output paths.
See `tasks/e2e/examples/momad.json` and the [E2E guide](../README.md).

- `train`: `tools/train.py`, eight ranks, explicit config, work-dir and seed.
- `evaluate`: `tools/test.py`, one device, explicit config, checkpoint and output.

Training and evaluation are separate jobs. The launcher does not select a
checkpoint or certify scientific success. The historical MomAD checkpoint did
not preserve all RNG/DataLoader state; its resume is not equivalent to the
new full-state runner. Its single-device evaluation entry remains separate from
the qualified eight-rank four-camera path.

## Evidence and Remaining Work

### Four-Camera Qualification, 2026-10-21

The isolated HCU run passed for both arms with Python 3.10.12, vendor Torch
2.7.1 / HIP 6.3.25405 and eight BW devices. Existing model environments and
datasets were mounted read-only; the added dependency used a task-local target.

| Check | GT-only | GT+Virtual |
| --- | --- | --- |
| Stage1 forward/backward | 4 updates, finite loss/gradient | 4 updates, finite loss/gradient |
| Stage2 forward/backward | 4 updates, native MomAD planner | 4 updates, native MomAD planner |
| Full-state resume | Both stages, 2 -> 4, all 8 ranks | Both stages, 2 -> 4, all 8 ranks |
| Validation prediction coverage | 340, no duplicates/missing | 340, no duplicates/missing |
| Complete future / excluded anchors | 220 / 120 | 220 / 120 |

Actual tensors were `[8,4,3,256,704]` per rank in Stage1 and
`[6,4,3,256,704]` in Stage2. Restored state includes optimizer, scheduler,
RNG, sampler, rank-local buffers and MomAD temporal memory. All ten training,
resume and validation commands exited zero. Test was not run.

Local evidence: `outputs/e2e/momad-fourcam-qualification-20261021/summary.json`,
with frozen input hashes, runtime manifest, configs, per-rank restoration and
coverage records alongside it. The successful runtime is `runtime-v5`, attempt
`v5`; prior failed attempts are preserved, not counted as passed runs.

This verifies the adapted MomAD pipeline, not planning accuracy, long-run
stability, uninterrupted/resumed numerical equivalence or NVIDIA CUDA support.
The short-run metrics must not be reported as a trained-model benchmark.
DiffusionDrive and SparseDrive retain their prior accelerator evidence; their
formal experiments were not rerun or modified in this qualification.

### Historical Evidence

Local historical receipts record 29,300 training updates and complete 6,019-output
offline planning evaluation. This is not exact paper reproduction, closed-loop
validation or a GT/Virtual comparison. Historical trained weights were subject
to later cleanup; verify availability before reuse.

The new adapter has its own qualification receipts; historical nuScenes metrics
do not validate it. A formal GT/Virtual study still requires separately approved
budgets, seeds and initialization, followed by training and held-out selection.
