# BEVFormer: Four-Camera 3D Detection

## Reproduce from a Fresh Checkout

Model key: `bevformer`. Initializer catalog key: `resnet50_v1`.

1. Create the model's isolated [environment](../../../docs/reproduction/environments.md); install its native operators and retain the resolved package versions.
2. Acquire authorized [GT/RGB Virtual data and the initializer](../../../docs/reproduction/assets.md), then generate the shared [infos and frozen splits](../../../docs/reproduction/data.md).
3. Set the following model selection, then follow the complete [installation-to-evaluation workflow](../../../docs/reproduction/detection.md). Follow the common detector qualification and formal commands.
4. Keep outputs outside the checkout. Accept recovery/evaluation receipts before launching a formal run; select on Val and report Test separately.

```bash
export MODEL=bevformer
python scripts/reproduction/assets.py list --model "$MODEL"
python scripts/reproduction/assets.py show --asset resnet50_v1
```

No trained checkpoint package is listed for distribution; train from the documented public initializer.

[Current verification scope](../../../docs/reproduction/validation.md) distinguishes CPU contracts, historical HCU evidence and new accelerator checks. The detailed sections below retain their original variant, schedule and resolution; do not mix historical recipes with the explicit native-image workflow above.


This module evaluates the effect of Virtual RGB on camera-only 3D detection,
using the same recording-aware GT/Virtual split as the planning comparison.
It contains the model source, not only an experiment launcher.
The canonical source is `tasks/detection_3d/bevformer/`; `reproductions/bevformer/` remains
a relative compatibility alias. Experiment outputs, weights and run-specific
configuration do not belong in the published source tree.

The new opt-in [`temporal_adapter.py`](temporal_adapter.py) reads the
[shared temporal infos](../common/README.md), allows unlabelled 10 Hz history and
provides independent fixed-window evaluation. The original `data.py` and
`benchmark.py` paths below remain unchanged. The separate
`common.benchmark --model bevformer` runner connects this adapter with fresh 40k
training and fixed-window evaluation. It passed its own eight-HCU, 20-update
Mixed qualification with full-state resume and 16 validation windows on
2026-10-17. This is not a formal accuracy result; a matching qualification is
still required when data/code/protocol changes. Legacy smoke is not sufficient.

## Layout

| Path | Responsibility |
| --- | --- |
| `upstream/` | Official BEVFormer model/configuration source plus documented empty-GT fix |
| `mmdetection3d/` | MMDetection3D dependency source plus documented version compatibility change |
| `bootstrap.py` | Register BEVFormer V1 and adapt Tiny to four cameras |
| `data.py` | Converted infos, temporal scene/phase queues and domain-balanced sampling |
| `benchmark.py` | Training, full-state checkpoints, validation selection and final test |
| `evaluation.py` | Temporal distributed inference and adapted nuScenes detection metrics |
| `qualify.py`, `check_empty_targets.py` | Short-run and empty/nonempty-target validation |
| `profile_input.py`, `benchmark_thread_cap.py` | Input profiling and OpenCV thread cap |
| `launch*.py`, `runtime.sh`, `setup_runtime.sh`, `switch_thread_cap.py` | Existing cluster operations; not portable quick-start commands |

Model entrypoints are
[`upstream/projects/mmdet3d_plugin/bevformer/detectors/bevformer.py`](upstream/projects/mmdet3d_plugin/bevformer/detectors/bevformer.py)
and
[`upstream/projects/mmdet3d_plugin/bevformer/dense_heads/bevformer_head.py`](upstream/projects/mmdet3d_plugin/bevformer/dense_heads/bevformer_head.py).

## Source Versions and Changes

- BEVFormer base commit: `66b65f3a1f58caf0507cb2a971b9c0e7f842376c`.
- MMDetection3D v1.0.0rc6 base commit: `47285b3f1e9dba358e98fcd12e523cfd0769c876`.
- Empty ground truth: assign 3D regression targets only when positives exist;
  retain empty scenes for background classification.
- Dependency compatibility: allow MMCV 1.7.2; avoid unrelated V2/DD3D imports.
- Throughput: limit OpenCV input threads without changing model, batch,
  resolution, augmentation RNG, schedule or sampling ratio.

Keep both upstream Apache-2.0 licenses and all bundled notices. Local upstream
folders may be nested Git checkouts. A plain `git add tasks/` can record
gitlinks instead of source; use the source-bundle tool in the
[module release guide](../../../docs/model-modules.md) before publication.

## Model and Data Contract

BEVFormer-Tiny V1 uses ResNet-50, a 50 x 50 BEV grid, 900 queries, three encoder
layers, six decoder layers and a three-frame history queue. Camera order is
FRONT, RIGHT, LEFT, BACK. Input 1280 x 704 is resized to 800 x 440, then padded
to 800 x 448 with projection matrices scaled consistently.

Training uses five interleaved 2 Hz phases of the 10 Hz source. A temporal queue
must stay within one scene and phase. Use measured ego pose for temporal
alignment; unavailable CAN dynamics are zero placeholders, not observations.

The two 40k arms use global batch 8; Mixed takes 4 GT + 4 Virtual per step.
Select among 20 checkpoints using common GT validation mAP, then test the
selected checkpoint on common GT test. Do not substitute training loss for mAP.
See the [full experiment protocol](../../../docs/bevformer-gt-virtual-benchmark.md).

## Environment and Entry Points

The [reproduction quickstart](../../../docs/reproduction-quickstart.md) provides
a dedicated pinned environment, ResNet-50 download, shared canonical-info
conversion and a bounded qualification command. Use
`qualify.py --steps 2 --verify-resume-update` to rebuild the model after update 1,
restore weights/optimizer/all RNG states, perform update 2 and run temporal
predictions. This is a smoke, not the 40k benchmark or a statistical result.
Custom four-camera data and the final experiment checkpoints are not publicly
distributed in this source release; their availability is stated in that guide.

The isolated 2026-10-16 HCU run passed one GT update, a fresh model/optimizer/RNG
restore, one Virtual update and six temporal validation predictions. The
[validation record](../../../docs/reproducibility.md#isolated-accelerator-validation-2026-10-16)
separates this smoke and the oracle-box evaluator check from learned mAP.

Use a dedicated Linux accelerator environment with compatible PyTorch, compiled
MMCV 1.x and MMDetection 2.x. The dependency version is the bundled
MMDetection3D source, not a current 1.x release from pip. Follow the upstream
dependency requirements and build the target-platform operators. `runtime.sh`
describes the existing HCU container contract; it is not a macOS setup script.
VideoGeneration and DiffusionDrive must not share this module's plugin path.

After installing dependencies and obtaining ImageNet ResNet-50 weights:

```bash
cd tasks/detection_3d/bevformer
export PYTHONPATH="$PWD/mmdetection3d:$PWD${PYTHONPATH:+:$PYTHONPATH}"
python qualify.py --help
python benchmark.py --help
```

Use a new output directory and run qualification before full training. Dataset
infos/images, pretrained weights and compiled operators are not bundled. No
remote setup, training or restart is performed by reading/importing this module.

## Validation Boundary

Run the repository CPU suite from the project root with
`make check PYTHON=.venv-release/bin/python` after installing
`requirements-dev.txt` in that environment. It covers camera geometry, temporal
sharding, experiment isolation, checkpoint/handoff guards and source packaging.
It does not import the CUDA/HIP operators or run BEVFormer training. Use the
[source release exporter](../../../docs/model-modules.md#build-a-source-release)
to include both nested source trees and their local changes in a release.

Existing qualification covered real GT/Virtual forward/backward updates,
checkpoint recovery, temporal prediction and distributed evaluation. Final
Virtual gains require completed validation selection and test, not these smokes.

Evaluation uses nuScenes-devkit distance AP/TP calculations with the documented
adaptations: zero point-count metadata must not discard valid boxes, and missing
attributes prevent mAAE/NDS reporting. This is not the official leaderboard
protocol. Current remote progress must be checked separately from this guide.

## Validation-Guided Continuation

`continue_training.py` starts a separate Mixed fine-tuning experiment from the
original validation-selected checkpoint. It does not extend or overwrite the
completed 40k comparison. Model parameters and AdamW moments are restored; a new
explicit cosine budget uses a lower learning rate. The original checkpoint stays
in the candidate set, so a worse continuation is not selected. Validation runs
periodically with early stopping; the test set is evaluated only after selection.

`continuation_data.py` overlaps CPU preparation with GPU work using bounded
spawned workers. Sampling retains four GT and four Virtual anchors per update.
CPU augmentation seeds are indexed by rank/step and isolated from model RNG;
unconsumed prefetch can be regenerated on resume. This is a documented new RNG
protocol, not bitwise continuation of the old synchronous augmentation stream.
Image geometry, temporal queues, precision and evaluation remain unchanged.

In an already qualified eight-device environment, use a new directory:

```bash
export NEW_RUN=/path/to/new_continuation
export SOURCE_RUN=/path/to/completed/gt_virtual_40k_seed0
export INFOS=/path/to/frozen/infos
mkdir -p "$NEW_RUN"
python launch_continuation.py profile --root "$NEW_RUN" \
  --source-run "$SOURCE_RUN" --infos "$INFOS"
python launch_continuation.py train --root "$NEW_RUN" \
  --source-run "$SOURCE_RUN" --infos "$INFOS"
```

The profile compares 40 updates with zero/two loader workers using the same
checkpoint, sampling plan and the first eight input fingerprints on every rank.
Ten warmup updates are excluded from timing. Prefetch is enabled only when it
improves measured throughput by at least 5%; otherwise training uses synchronous
input. The launcher defaults to at most 10k additional steps, LR `2e-5`, validation
every 1k and patience three. Full-state checkpoints contain the consumed cursor,
optimizer, schedule contract, selection history and all eight model RNG states.
Use `continue_training.py --resume <new-checkpoint>` with the same output/protocol
to resume an interrupted continuation; never pass it a completed original run as
its output directory. A final validation/test result is required before claiming
an accuracy improvement, and this new budget is not an equal-40k comparison.
