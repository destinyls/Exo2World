# GaussianAD Map-Free Variant

## Reproduce from a Fresh Checkout

Model key: `gaussianad`. Initializer catalog key: `resnet101_imagenet`.

1. Create the model's isolated [environment](../../../docs/reproduction/environments.md); install its native operators and retain the resolved package versions.
2. Acquire authorized [GT/RGB Virtual data and the initializer](../../../docs/reproduction/assets.md), then generate the shared [infos and frozen splits](../../../docs/reproduction/data.md).
3. Set the following model selection, then follow the complete [installation-to-evaluation workflow](../../../docs/reproduction/e2e.md). Follow the single-stage 100K section, including native-image startup and final Test.
4. Keep outputs outside the checkout. Accept recovery/evaluation receipts before launching a formal run; select on Val and report Test separately.

```bash
export MODEL=gaussianad
python scripts/reproduction/assets.py list --model "$MODEL"
python scripts/reproduction/assets.py show --asset resnet101_imagenet
```

Trained packages: `gaussianad-map-free_gt_only_best`, `gaussianad-map-free_gt_virtual_best`. These require owner authorization and do not include full recovery state.

[Current verification scope](../../../docs/reproduction/validation.md) distinguishes CPU contracts, historical HCU evidence and new accelerator checks. The detailed sections below retain their original variant, schedule and resolution; do not mix historical recipes with the explicit native-image workflow above.


**Native images:** opt into 1280 x 704 with
`--image-protocol gt_virtual_fourcam_native_v2` when building a new runtime.
Image-size metadata follows the actual tensor. See [image protocols](../common/IMAGE_PROTOCOL.md).

The user approved a separate map-free fork of
[wzzheng/GaussianAD](https://github.com/wzzheng/GaussianAD). It is not an
unchanged reproduction of the published model. `upstream/` remains untouched.

```bash
python tasks/e2e/common/build_native_runtime.py --model gaussianad \
  --destination /absolute/new-runtime/gaussianad-map-free
```

Implemented fork: remove map decoder and map query fusion; connect the agent
query directly to Gaussian attention; change trajectory-decoder input from
three embeddings to two. Remove map constraints from planning loss, preserving
command/mask-weighted native L1. `map_free.configure` requires all four retained
objectives: Occupancy, OccupancyFlow, detection and planning. It fails if any
of them is omitted. Empty map labels are not used.

## Full-Model Adapter

`adapter.py` connects the native ResNet101/DCNv2, 25,600 Gaussian anchors,
single-frame and 4D temporal encoders, VoxelNeXt, Gaussian planner and
18-class occupancy head. All four losses remain differentiable. Prediction
uses only causal images/poses/calibration and navigation command, not GT
boxes, future trajectories or occupancy labels.

The shared four-camera protocol uses 0.5-second spacing and six future steps.
The legacy image protocol resizes stored 1280x704 RGB to 704x387 and
bottom-crops to **704x256**, with matching calibration. The native protocol
keeps **1280x704** without this resize/crop. Four temporal frames are current-first.
`targets.py` converts true 0.1m gts to the native 120x120x8, 0.5m grid using
full rigid calibration. Occupied-majority labels win, free is 17 only when
all 125 subcells are observed free, and unknown remains ignored as 255.
The mask is annotation validity, not an official camera-visibility mask.
Future supervision uses actual timestamps/poses and current canonical axes
translated along the trajectory, matching the native translation-only flow
head. Raw data remains read-only; caches include source and transform identity.

Generated runtimes fix current-frame selection, trajectory accumulation along
time, sparse duplicate-coordinate reduction/gather, ignored labels, empty
future masks and training-only VoxelNeXt target assignment. Non-reentrant
ResNet checkpointing supports DDP. Logging uses real MMEngine `print_log`
when MMCV no longer exports it; legacy dataset factories are imported only
by the legacy evaluation entry, leaving shared metric formulas unchanged.

## HCU Environment and Verification

The isolated tested stack is Torch 2.7.1 / HIP 6.3.25405, MMCV 2.0.1,
MMEngine 0.10.7, MMDetection 3.0.0, MMSegmentation 1.0.0, MMDetection3D 1.1.1,
and spconv 2.3.8+rocm1. Install `requirements-modern-extra.txt` in that private
environment, never into the legacy SSR/LAW/GenAD environment. The extras file
does not replace the hardware-specific Torch/compiler/native operator stack.

Real 18-channel Gaussian aggregation, deformable aggregation, IoU/NMS and
ROI-aware operators are compiled privately. Do not reuse GaussianFormer's
17-channel aggregation ABI. HCU DCNv2 uses torchvision's native implementation,
checked against CPU with nonzero offsets and gradients. Because the supplied
MMCV HCU hard-voxel kernel has invalid launch bounds, already-nondifferentiable
voxel preprocessing uses native MMCV CPU hard voxelization and returns its
output to HCU; the trainable graph remains on HCU.

In a newly generated runtime, with exactly eight reserved idle devices:

```bash
MAX_JOBS=2 python ops.py --work /absolute/new-operator-build
export GAUSSIANAD_TARGET_CACHE=/absolute/private-target-cache
python -m e2e_common.qualify --infos /absolute/frozen-e2e-infos \
  --output /absolute/new-results/gaussianad --master-port 29679
```

This bounded verification trains two updates, restores model/optimizer/
scheduler/per-rank RNG in a new process, continues to four updates and evaluates
the full GT validation split, for both GT-only and Mixed. Acceptance requires
340 unique predictions and 220 eligible trajectories per arm, eight-rank
coverage and successful stage receipts. Mixed uses 4 GT + 4 Virtual only for
engineering coverage, not as a future formal sampling decision. Current
execution evidence is in
`outputs/e2e/gaussianad-qualification-20261021` (local-only artifact, not distributed).

Four random-initialized updates are not a benchmark or convergence result.
The evaluator covers planning, not standalone detection mAP or occupancy mIoU.
Recovery does not establish uninterrupted bitwise equivalence. These historical
qualification results do not constitute formal training, test-set tuning,
CUDA portability or closed-loop evidence.
The registry exposes source preparation. The separate formal entry below is
gated by new-run training, recovery and full-validation checks.

## Native-Image Paired 100K Training

Build a new runtime with `--image-protocol gt_virtual_fourcam_native_v2`.
It includes `formal.py` and `formal_protocol.py`; existing runtimes and
experiments are never changed. The formal protocol is:

- GT-only and GT+Virtual each train 100,000 optimizer updates, seed 0, eight
  devices, one sample per device, FP32, with identical initialization.
- Initialize R101 from the official torchvision ImageNet-only
  `resnet101-63fe2227.pth`, preserving newly added DCNv2 offset/mask parameters
  at their native zero initialization. Legacy ImageNet weights omit BN tracking
  counters; these retain zero defaults, while missing learned weights are rejected.
  Do not load the upstream nuScenes
  FCOS3D checkpoint. Preserve the native R101/Caffe-style architecture and
  the four-camera adapter's normalization; this is the declared map-free variant.
- Keep all four Occupancy, OccupancyFlow, detection and planning losses.
  Training requires six real same-phase future frames for Flow supervision;
  incomplete-future anchors are excluded, never padded into artificial labels.
  Four causal input frames retain their existing boundary handling.
- Randomly permute the eligible pooled samples without replacement. Mixed
  proportions follow eligible data counts, not a fixed GT:Virtual quota.
  Current frozen infos give 6,528 GT and 27,081 Virtual eligible anchors;
  the Mixed ratio is approximately 19.42% : 80.58%.
- Native AdamW: LR `2e-4`, backbone multiplier `0.1`, weight decay `0.01`,
  gradient clipping `35`, 500-update linear warmup and a 100K cosine schedule.
- Every 2K save model, optimizer, scheduler, per-rank RNG, per-rank buffers
  and consumed sampling cursor, then run the complete frozen GT validation.
  Select the lowest mean prefix-L2 among 50 candidates, breaking ties in favor
  of the earlier step. Evaluate held-out Test once after selection.
- Val remains 340 predictions / 220 complete futures; Test remains
  578 predictions / 374 complete futures. No test-set tuning or official
  nuScenes benchmark claim is implied.

The `numerical_profile.json` packaged with a deployment records the previously
accepted n27 operator settings and exact source hashes. It retains fixed-order
gradients and parameter updates, device-side sparse-pair preparation, no
prefetch and no bucket views. Old low-resolution timing is not a native-image
throughput estimate. Both new-node startup checks must still pass independently:
eight-rank updates 1-2, full-state restoration through update 4, actual
`[1,4,4,3,704,1280]` input and full validation. Formal weights start afresh,
not from these four-update test checkpoints.

```bash
cd /absolute/new-runtime/gaussianad-map-free
python formal.py prepare --root /absolute/new-experiment \
  --infos /absolute/frozen-e2e-infos \
  --backbone /absolute/resnet101-63fe2227.pth \
  --qualification /absolute/accepted-adapter-qualification.json
python formal.py run --root /absolute/new-experiment --arm gt_only --scope startup
# On the other exclusively reserved eight-device node, use --arm gt_virtual.
# Only after BOTH ready.json files pass, start each arm with --scope formal.
```

Use a node lease and the paired coordinator from the common E2E infrastructure
for unattended paired launches; it prevents duplicate workers and holds formal
training until both arms pass. Keep the target cache in a separate writable
directory through `GAUSSIANAD_TARGET_CACHE`; all source datasets remain read-only.

The November 13 deployment uses a separate Python 3.11 / Torch 2.7.1 /
HIP 6.3.26093 environment, privately rebuilt MMCV/spconv and four custom
operators. MMEngine configs explicitly use non-lazy parsing. Newly generated
Modern runtimes import the real MMEngine logger in the frozen planning evaluator;
metric definitions are unchanged. See the
native 100K campaign record (local-only artifact, not distributed)
for actual startup and training status, separate from historical qualification.

The native local aggregation files contain research/non-commercial notices;
no root license file was found in the pinned checkout. Preserve notices and
exclude the clone from public redistribution pending license clarification.
Successful completion is established only by the final qualification receipts.
