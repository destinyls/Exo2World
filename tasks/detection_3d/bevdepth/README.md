# BEVDepth: Four-Camera 3D Detection

## Reproduce from a Fresh Checkout

Model key: `bevdepth`. Initializer catalog key: `resnet50_v1`.

1. Create the model's isolated [environment](../../../docs/reproduction/environments.md); install its native operators and retain the resolved package versions.
2. Acquire authorized [GT/RGB Virtual data and the initializer](../../../docs/reproduction/assets.md), then generate the shared [infos and frozen splits](../../../docs/reproduction/data.md).
3. Set the following model selection, then follow the complete [installation-to-evaluation workflow](../../../docs/reproduction/detection.md). Follow the common detector qualification and formal commands.
4. Keep outputs outside the checkout. Accept recovery/evaluation receipts before launching a formal run; select on Val and report Test separately.

```bash
export MODEL=bevdepth
python scripts/reproduction/assets.py list --model "$MODEL"
python scripts/reproduction/assets.py show --asset resnet50_v1
```

No trained checkpoint package is listed for distribution; train from the documented public initializer.

[Current verification scope](../../../docs/reproduction/validation.md) distinguishes CPU contracts, historical HCU evidence and new accelerator checks. The detailed sections below retain their original variant, schedule and resolution; do not mix historical recipes with the explicit native-image workflow above.


This sibling of BEVFormer measures the effect of Virtual RGB on a depth-supervised,
camera-only 3D detector. It uses the official BEVDepth ResNet-50 and CenterHead,
not BEVFormer renamed as another model. LiDAR supervises depth during training;
inference uses four camera images and calibration only.

The descriptions of the single-frame experiment below refer to the legacy
runner. The new opt-in [`temporal_adapter.py`](temporal_adapter.py) consumes the
[shared sensor/anchor/target infos](../common/README.md), aligns historical cameras
to the current frame and uses `build_model(num_frames=T)` for temporal head
channels. It has local contract/tensor tests and a real eight-HCU, 20-update
Mixed qualification with full-state resume and fixed-window validation; this is
not a completed training or accuracy result.
It does not switch existing experiments or the legacy `benchmark.py` loader.
The separate `common.benchmark --model bevdepth` runner uses this adapter, a
an explicit `--budget 100000` or the default 200k schedule and the shared
qualification/selection gates. `--image-input original` keeps 1280 x 704 RGB,
depth supervision and view-transformer geometry aligned without extra resizing.
This option requires its own matching eight-rank qualification; the historical
scaled-input qualification alone is insufficient. See the
[four-model 100K protocol](../../../docs/detection-original-four-100k-campaign.md).

## Source and Layout

- `upstream/`: [Megvii BEVDepth](https://github.com/Megvii-BaseDetection/BEVDepth),
  pinned at `d78c7b58b10b9ada940462ba83ab24d99cae5833`, under its MIT license.
- `prepare.py`: frozen recording split and source JSON to safe detection JSONL.
- `geometry.py`, `dataset.py`: canonical camera/LiDAR transforms, nearest-depth
  targets, balanced deterministic batches and bounded CPU prefetch.
- `targets.py`, `check_targets.py`: reuse the upstream target builder on CPU,
  and compare its outputs to GPU targets before enabling prefetched supervision.
- `model.py`: official network configuration and supervised depth objective.
- `stable_depth.py`: opt-in logit-space depth BCE for isolated numerical
  stability experiments; existing runners retain their historical defaults.
- `check_inputs.py`: real GT/Virtual depth overlays and native pooling checks.
- `benchmark.py`: training, full-state checkpoints, validation selection and test.
- `schedule.py`: fixed budgets and LR-continuous full-state budget extension.
- `sampling.py`: phase indexes and distributed permutation-cycle sampling.
- `launch.py`, `runtime.sh`: guarded operations in the existing isolated HCU setup.

The vendored repository is a nested checkout during development. Publication must
include its actual source and `LICENSE.md`, not only a Git link. Build artifacts,
datasets, weights and experiment outputs do not belong in this source directory.
This module is included in the multi-task source release on `main`. The older
recipes below retain their original settings; use the reproduction entry above
for the shared five-phase infos and explicit original-resolution runner.
The rc6 compatibility adapter explicitly initializes each SeparateHead and checks
its heatmap bias (-2.19); the older constructor does not traverse a torch ModuleList.
The upstream target method has one documented local change: its seven allocations
follow the input box device instead of hard-coding CUDA. Its formulas and GPU
behavior are unchanged. A lightweight attribute holder invokes that same method
on CPU without constructing learned weights in loader workers.

## Data and Experiment Contract

See the [benchmark protocol](../../../docs/bevdepth-gt-virtual-benchmark.md).
GT-only and GT+Virtual use the same seed, initial weights, global batch, precision,
optimizer-update budget, schedule, evaluation code and GT test set. Global
batch is eight (one anchor per rank); Mixed takes four GT and four Virtual.
Throughput qualification chooses common precision/loading settings before either
formal arm starts, without increasing the batch or data exposure.

Both domains provide FRONT, RIGHT, LEFT and BACK at 1280 x 704. Images resize
uniformly to 800 x 440 and are bottom-padded to 800 x 448. Intrinsics and image
augmentation matrices follow that transform. Native LiDAR +X-forward points are
rotated into the existing canonical +Y-forward detection frame before projection.
Nearest positive camera-Z provides sparse depth supervision, with no depth in the
padding. Labels retain valid empty and nonempty scenes, regardless of placeholder
point-count metadata.

This is a **custom single-frame, four-camera matched-budget recipe**, not an exact
reproduction of the official six-camera, epoch-based recipe. It currently uses
fixed resize/pad, without random BDA/IDA. In the original experiment, all five
training phases of the 10 Hz source are retained; validation/test use the frozen
phase-zero anchors.
Counts are 10,368 GT training, 43,011 Virtual training, 340 GT validation and
578 GT test anchors. These are detection counts, not planning-future eligibility.

## Environment and Qualification

Use a dedicated Linux accelerator environment with PyTorch, compiled MMCV 1.x,
MMDetection 2.x, MMDetection3D 1.0.0rc6, OpenCV and nuScenes-devkit. The sibling
[BEVFormer environment guide](../bevformer/README.md#environment-and-entry-points)
documents the shared dependency family. BEVDepth adds its own compiled
`voxel_pooling_train` and `voxel_pooling_inference` operators. It does not require
Lightning for this runner. Do not upgrade an active experiment environment.

The current HCU deployment reuses a qualified interpreter and dependency trees
read-only in a new container. Only the new experiment root is writable. Operator
builds are isolated and use platform HIP translation. This is not a universal
pip installation recipe or a claim that macOS can run training.

For the isolated original-resolution GT-only depth-loss investigation, see
[depth-objective stability](../../../docs/bevdepth-depth-stability.md).
Its probe and short-experiment results are separate from formal benchmarks.

With compatible dependencies installed, from the repository root:

```bash
export PYTHONPATH="$PWD/tasks/detection_3d/bevdepth:$PWD/tasks/detection_3d/bevdepth/upstream:$PWD/tasks/detection_3d/bevformer:$PWD/tasks/detection_3d/bevformer/mmdetection3d:$PWD/scripts${PYTHONPATH:+:$PYTHONPATH}"
cd tasks/detection_3d/bevdepth/upstream
MAX_JOBS=8 python setup.py build_ext --inplace
cd ../../../..
python tasks/detection_3d/bevdepth/prepare.py --help
python tasks/detection_3d/bevdepth/check_inputs.py --help
python tasks/detection_3d/bevdepth/benchmark.py --help
```

Supply authorized GT/Virtual source datasets, frozen split/conversion receipts
and ImageNet ResNet-50 weights. They are not redistributed here. Preparation
checks source-table hashes and split/count agreement, then writes new JSONL;
it never deserializes old pickle indexes or alters the source datasets.

Run native pooling/depth checks, short real-data updates, checkpoint reload and
distributed evaluation before formal training. A finite loss or successful smoke
is not an mAP result. The launcher refuses to overwrite attempts and refuses a
formal batch/precision/worker setting that differs from the qualified eight-rank
configuration.

## Throughput and Results

Measure warmup-excluded update time, scenes/second, loader wait and peak memory;
do not infer throughput from memory occupancy or a single utilization snapshot.
FP16 uses gradient scaling and finite-gradient checks. Checkpoints include model,
optimizer, scaler, protocol and all rank RNG states. Both arms must use the same
chosen settings. Larger batches also change data exposure and LR, so record them
explicitly instead of describing the change as a pure implementation speedup.

Twenty checkpoints are selected by common GT validation ten-class mAP, with an
earlier-step tie break. Only the selected checkpoint is evaluated on common GT
test. The evaluator reuses the documented BEVFormer nuScenes-devkit adaptations;
missing attributes prevent mAAE/NDS. These are custom offline results, not the
official nuScenes leaderboard or closed-loop driving metrics. No accuracy gain
is claimed before completed selection/test artifacts exist.

## Extending the Existing Runs to 100k

The initial arms use 40k budgets and twenty candidates. The user-requested 100k
extension is **full-state continuation**, not an independent 100k run from
ImageNet initialization. Use `gt_only_100k` and `gt_virtual_100k` with
`--extend-from <parent-run>/checkpoint_NNNNNN`. Both arms must start from the same
complete parent step. Original code, outputs and checkpoints remain read-only;
new runs belong in a separate experiment root.

Restore the model, AdamW moments/step, scaler and all saved rank RNG states.
Deterministic sampling continues at parent step + 1. The first update retains
the saved optimizer LR, then a cosine tail decays to 0.001 of base LR at update
100000, without another warmup. The parent path, protocol, step and anchor LR are
recorded in the new manifest. A normal `--resume` still rejects protocol changes.

Keep the original 2k checkpoint cadence. The extended comparison evaluates all
fifty candidates from 2k to 100k, reading pre-handoff candidates from the frozen
parent directory. Selection is common GT validation mAP, with the same earlier
step tie break and one selected test evaluation. Thus both arms have equal
selection opportunity; the earlier 40k protocol had only twenty candidates.

Before formal continuation, run an eight-rank smoke with the same `--extend-from`
and a few `--smoke-steps`. Per-rank `restored_rank_N.json` records loaded optimizer
steps, RNG agreement and saved LR. Check that the first logged update is N+1 with
continuous LR. Formal runs reload the parent again, never the smoke's updates.

Run focused CPU checks in an environment with torch, NumPy, OpenCV and pytest:

```bash
python -m pytest tests/test_bevdepth_geometry.py tasks/detection_3d/bevdepth/tests -q
```

These test projection geometry, exact mixed sampling and resume/prefetch sampling
equivalence. They do not replace the native accelerator qualification.

## Full-Coverage Five-Phase Retraining

This opt-in protocol is separate from the completed phase-zero-evaluation runs.
Keep their results, source data and deployed code unchanged. Prepare a new index
directory with `prepare.py --all-eval-phases`, using the same source datasets and
frozen recording split. All train/validation/test scenes contribute phases 0..4:
frame indices `(p, p+5, p+10, ...)` for each phase `p`. An 81-frame source scene
contributes 17+16+16+16+16 unique anchors, with 0.5 seconds within each stream.
Training counts stay 10,368 GT and 43,011 Virtual; validation/test expand to
1,620/2,754 GT anchors. The preserved split contract describes source lineage;
the new preparation receipt explicitly records the five-phase evaluation view.

Launch the new qualification and formal runs with `--sampling cycle`. Each
domain has an independently shuffled, globally shared permutation. All ranks
consume disjoint positions within that cycle before any new cycle begins.
The mixed eight-rank batch remains exactly four GT and four Virtual. Sampling
is derived from seed, absolute update and global batch slot, so prefetch and
same-protocol resumption do not skip anchors. Domains have different cycle
lengths; a cycle boundary may fall inside a batch. Do not drop a domain's tail
or restart the larger domain when the smaller one finishes.

At each checkpoint, `coverage.json` reports actual consumed exposures, unique
anchors, unseen anchors and complete cycles for each domain. Rank-local counts
are saved alongside RNG state and restored for same-protocol resumption. This
mode requires FP32 and full-phase evaluation; extending an old IID-sampling run
into it is rejected. Fresh 100k arms omit `--extend-from` and reset the optimizer
and the full 100k cosine schedule from the common ImageNet initialization.

BEVDepth remains single-frame: phases organize data coverage, not a new temporal
module. Evaluation merges every phase's predictions before calculating AP; it
does not average five AP values. Validation selection must also use all phases,
followed by one selected-checkpoint test. A temporal detector such as BEVFormer
must additionally keep each scene/phase history and recurrent state isolated.

The opt-in code has local CPU tests; deploying it still requires fresh native
eight-rank qualification. Existing completed metrics are not full-phase results.
