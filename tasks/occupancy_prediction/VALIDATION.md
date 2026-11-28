# Qualification Status

This document preserves historical qualification records. FlashOcc was removed
from the maintained integration on 2026-10-26; its results and frozen source
snapshots remain unchanged. See [README.md](README.md) for currently supported models.

## 2026-10-25 Additional Five Models

**FlashOcc, OccFormer, PanoOcc, COTR and OPUS passed eight-HCU real-data
training, independent-process full-state restoration and shared GT evaluation.
No formal training was started during this qualification.**

| Model | Eight-rank updates | Independent full-state restore | GT coverage | Final mean rank loss | Accepted attempt / code |
| --- | --- | --- | --- | ---: | --- |
| FlashOcc R50 M1 | 4, finite loss/gradients | All 8 ranks exact | 16/16 | 2.9155 | `flashocc_attempt2 / code_v4` |
| OccFormer R50 | 4, finite loss/gradients | All 8 ranks exact | 16/16 | 122.7787 | `occformer_attempt3 / code_v11` |
| PanoOcc-small | 4, finite loss/gradients | All 8 ranks exact | 16/16 | 38.4485 | `pano_opus_attempt2 / code_v6` |
| COTR R50 | 4, finite loss/gradients | All 8 ranks exact | 16/16 | 7.9275 | `cotr_attempt3 / code_v10` |
| OPUS V1 tiny | 4, finite loss/gradients | All 8 ranks exact | 16/16 | 97.8585 | `pano_opus_attempt2 / code_v6` |

Every accepted train/resume process exited successfully. All five covered the
same 16 GT anchors, without missing or duplicate frames. Checkpoints contain
model parameters/buffers, optimizer, scheduler, Python/NumPy/Torch/device RNG,
step and sampler cursor; strict state digests matched after loading into new
processes. Parameters were synchronized across all ranks after updates 2 and 4.
Exact restoration is not a claim of bitwise uninterrupted-training equivalence.

The existing qualification protocol was reused: seed 0, random initialization,
global batch 8, 4 GT + 4 Virtual per update, AdamW lr=1e-5, weight decay 0.01,
clip norm 35, constant schedule, save at update 2 and finish at update 4.
Inputs remain four native 1280 x 704 cameras; the common target is ego-frame
200 x 200 x 16 at 0.4 m, with unknown 255 excluded. Temporal history follows each
native variant, documented in [NEW_MODELS.md](NEW_MODELS.md).

This ran only on `.125` in the separate container
`occupancy-five-qualification-20261025`, with writable root
`/path/to/project/experiments/occupancy_five_qualification_20261025`.
The environment uses Torch 2.7.1 / HIP 6.3, HCU MMCV 1.7.2 and MMDetection
2.28.2, reusing dependency trees read-only with a private YAPF/cache overlay.
Original data and other experiments were not modified. Native BEVPool v1/v2
were rebuilt in isolated directories; source pins and adaptation manifests
are retained with each attempt. Failed attempts were preserved, and passed
models were not rerun when another model needed a fix.
After acceptance, only the dedicated qualification container was stopped;
its recorded exit 137 is the intentional container shutdown, not a training
failure or OOM. Recovery states and results remain on the server.

The variants are semantic occupancy, not PanoOcc panoptic detection, OPUS V2,
occupancy flow or a reproduction of official visibility-mask benchmarks.
OccFormer and COTR use real depth supervision during training only. Four-update
smoke IoUs, including OPUS's zero score under its random-initialized confidence
threshold, are not convergence evidence or comparable model accuracy. Full
validation, final Test, long-run stability and NVIDIA qualification remain
outside that qualification task. The five new names were disabled in formal
training at that time; current entrypoint eligibility is in [NEW_MODELS.md](NEW_MODELS.md).

**103 local tests passed**, including pinned-source transformations, temporal
camera geometry, label masking, native OPUS sampling values/gradients and
camera-only prediction boundaries; targeted Ruff checks passed.
See the local result bundle (local-only artifact, not distributed)
for accepted protocols, phase exits, source manifests, full-state digests and
per-rank evaluation coverage. Recovery weights remain on the server.

## 2026-10-21 Eight-HCU Qualification

**All six models passed eight-rank real-data training, independent-process
full-state restoration and the same 16-anchor GT evaluation. No formal training
was started.**

| Model | Synchronized updates | New-process full-state restore | Evaluation coverage | Final mean rank loss | Accepted attempt / code |
| --- | --- | --- | --- | ---: | --- |
| SurroundOcc | 4 on 8 HCU | step 2 -> 4, all 8 ranks exact | 16/16 | 29.5161 | `attempt2 / code_v2` |
| TPVFormer | 4 on 8 HCU | step 2 -> 4, all 8 ranks exact | 16/16 | 3.3457 | `attempt3 / code_v3` |
| STCOcc | 4 on 8 HCU | step 2 -> 4, all 8 ranks exact | 16/16 | 86.2860 | `attempt3 / code_v3` |
| FB-OCC | 4 on 8 HCU | step 2 -> 4, all 8 ranks exact | 16/16 | 40.8856 | `attempt3 / code_v3` |
| SparseOcc | 4 on 8 HCU | step 2 -> 4, all 8 ranks exact | 16/16 | 231.6918 | `attempt3 / code_v3` |
| GaussianFormer v1 | 4 on 8 HCU | step 2 -> 4, all 8 ranks exact | 16/16 | 26.8971 | `attempt3 / code_v3` |

Losses are the arithmetic mean across ranks at update 4, not comparable model
accuracy. The fixed qualification plan covers 16 GT and 16 Virtual training
anchors per model, with global batch 8, seed 0, random initialization, AdamW
lr=1e-5, weight_decay=0.01, clip=35 and a constant schedule. It does not prescribe
the sampling ratio for formal training. Input geometry and each model's history
policy are unchanged.

Both phase launches exited with returncode 0 for every accepted model. All
eight rank checkpoints were retained. Strict recursive digests verified model
parameters/buffers, optimizer, scheduler, Python/NumPy/Torch/local-device RNG,
step and sampler cursor after loading in new processes. Parameter hashes agreed
across ranks after updates 2 and 4. This proves exact restored state, not bitwise
equivalence to an uninterrupted trajectory.

The evaluation anchors are indices `40 + 81*i`, `i=0..15`, from the existing GT
validation index. Each rank evaluates two anchors without padding; all six
models covered exactly the same 16 frame IDs. Rank and collection receipts
confirm no missing or duplicate IDs/indices and contain the merged confusion
matrices. This is not the full 1,620-anchor validation set or a test-set result.

The writable root is
`/path/to/project/experiments/occupancy_qualification8_20261021`, in the
separate `.125` container `occupancy-qualification8-20261021`. It reused the
previously qualified dependency trees read-only; GaussianFormer retained its
separate MMLab 2/HIP environment and native operators. The container was stopped
after acceptance. Existing experiments, datasets, dependencies and old results
were not changed or restarted. Accepted full-state weights total about 46.04
GiB and remain remote; failed attempts are also preserved.

Two bounded integration issues were fixed: loopback static rendezvous avoids
unresolvable container hostnames, and evaluation buffer broadcasts use a
contiguous payload before copying back into TPVFormer's strided position buffers.
Native source preparation/builds are coordinated through rank zero. SurroundOcc
passed before the strided-buffer fix; the other five use the later frozen
revision, recorded above. No accepted attempt was overwritten.

Local summary and receipts (local-only artifact, not distributed)
include resolved models, protocols, source manifests, phase exits, restore
digests, per-rank samples and evaluation coverage. **44 focused CPU tests**,
Ruff and shell syntax checks passed. The reproducible bounded launcher is
documented in [README.md](README.md#eight-device-save-exit-restore-and-evaluation).

## 2026-10-21 Single-HCU Check

**All six models passed bounded, real-data single-HCU training and evaluation.
No formal training was started.**

| Model | Real GT/Virtual updates | Full-state reload | GT evaluation | Last native loss | Tested revision / attempt |
| --- | --- | --- | --- | ---: | --- |
| SurroundOcc | 4, finite gradients | step 2 | 4/4 anchors | 27.9683 | `code_v6 / surroundocc_attempt4` |
| TPVFormer | 4, finite gradients | step 2 | 4/4 anchors | 3.3614 | `code_v6 / tpvformer_attempt3` |
| STCOcc | 4, finite gradients | step 2 | 4/4 anchors | 85.0870 | `code_v11 / stcocc_attempt5` |
| FB-OCC | 4, finite gradients | step 2 | 4/4 anchors | 39.9082 | `code_v9 / fbocc_attempt4` |
| SparseOcc | 4, finite gradients | step 2 | 4/4 anchors | 218.3580 | `code_v5 / sparseocc_attempt1` |
| GaussianFormer v1 | 4, finite gradients | step 2 | 4/4 anchors | 27.1386 | `code_v26 / gaussianformer_attempt4` |

The losses use different upstream objectives and are **not comparable across
models**. All runs use seed 0, random initialization, AdamW lr=1e-5,
weight_decay=0.01, gradient clipping at 35 and a constant four-update schedule.
The saved optimizer/model/scheduler/RNG state was loaded back in the same
process. No claim is made about eight-rank recovery or uninterrupted numerical
equivalence. These are adapted upstream architectures, not reduced toy networks.

The validation subset consists of indices 40, 121, 202 and 283 from the same GT
validation index. Each metric receipt records the actual frame IDs and confusion
matrix. Tiny untrained-model mIoU values are kept in the raw receipts, not used
to rank candidate models or estimate Virtual's benefit.

## Environment

Actual accelerator environment for the first five models, not a generic CUDA
installation recipe. GaussianFormer uses the independent environment below:

| Component | Observed value |
| --- | --- |
| Python | 3.10 |
| Torch | 2.7.1, HIP 6.3.25405, CUDA build field `null` |
| Accelerator | HCU, device name `BW`; each qualification process uses one device |
| MMCV | 1.7.2 with HCU-built operators |
| MMDetection | 2.28.2 |
| MMDetection3D base | 1.0.0rc6; STCOcc/FB-OCC use their isolated upstream forks |
| MMSegmentation | 0.30.0 |
| MMEngine / spconv | Absent in the legacy environment |

The isolated container is `occupancy-qualification-20261021` on `.125`, using
image `sha256:a951dccd09a262ff7ef7c7104c272cba1bc7d88023fd3711b7c0337b4934b97f`.
Existing dependency trees and datasets are mounted read-only. Writable source
copies, compiled operators, outputs and caches are confined to:

```text
/path/to/project/experiments/occupancy_qualification_20261021
```

Small local receipts, resolved configs, source manifests and metrics are under
`outputs/occupancy_prediction/qualification-20261021/`. Full-state weights and
all failed attempts remain in the remote qualification root. Nothing was
written to historical experiment roots, and no existing job was stopped.

## GaussianFormer: HCU Qualification

`gaussian_env` is an independent venv inheriting only the image's base packages,
including vendor Torch 2.7.1 / HIP 6.3.25405. Actual import-path checks confirm
MMCV 2.0.1, MMEngine 0.10.7, MMDetection 3.0.0, MMSegmentation 1.0.0,
MMDetection3D 1.1.1 and `spconv-rocm` 2.3.8+rocm1 load from this venv.
No existing model environment was upgraded. See the
[HCU build and runtime guide](gaussianformer/HCU.md) and pinned
[dependency sources](gaussianformer/hcu-sources.json).

MMCV, Hygon spconv, Gaussian aggregation and deformable aggregation were built
from native source for `gfx936`. Independent real-HCU numerical checks passed
for outputs and gradients, including sparse-convolution duplicate-anchor
coalescing and mapping back to the original Gaussian order. Maximum observed
absolute errors were 3.58e-7 for outputs and 4.30e-6 for gradients. Dense/sampling
references exist only in the numerical tests, not as production substitutes.

The final model attempt retained R101/DCNv2, 144,000 Gaussian anchors, four
decoder layers and the native kernel-5 sparse convolution. Its losses were
29.6782, 28.6388, 27.8944 and 27.1386, with finite, nonzero gradients. The full
step-2 checkpoint is 755,167,197 bytes and includes optimizer/scheduler/RNG
state. Four held-out GT predictions completed the shared evaluator.
Random-initialization semantic mIoU was 0.0002262863 and occupied IoU was
0.0788166142 (fractions); these are plumbing-check values, not accuracy results.

The HCU adapter explicitly retains upstream RGB normalization and the Lovasz
free-class exclusion after class remapping, includes the upper sparse Z cell,
and restores features after native duplicate-voxel coalescing. Its sum-and-gather
rule is documented, not asserted equivalent to NVIDIA spconv's duplicate-index
behavior. Optional upstream `farthest_point_sampling import error` text concerns
an unused path; the selected architecture's required operators all ran.

Evidence is in local `gaussianformer/hcu/` under the qualification results and
remote `results/gaussianformer_attempt4/`. Earlier failed model/build/probe
attempts remain intact. The old top-level GaussianFormer `receipt.json` is a
historical failure, not the current accepted result. Local focused regression
checks passed **39 tests**, and Ruff and shell syntax checks passed.

## Data and Metric Boundaries

All models use the same existing five-phase split manifest:
`a9c1a10bfaac9374189950a1afcccb7ab8d63e9ef05b9134d88571ff2c15f553`.
The source index has 10,368 GT train anchors, 43,011 Virtual train anchors and
1,620 GT validation anchors. Only the explicitly listed qualification subset
was evaluated; the test split was not used.

Read [README.md](README.md) for native 0.1 m to common 0.4 m aggregation, unknown
labels, coordinate frames and camera geometry. Because official sensor
visibility masks are absent, these are label-valid voxel metrics, not official
Occ3D/RayIoU results. Formal experiments still require separate authorization,
full split evaluation, long-duration stability checks and a frozen sampling,
initialization, temporal-history and training-budget protocol.

The retained initial `data_probe.json` predates the vertical-range correction
and used lower Z=-1 m. It is useful for environment evidence only. All six
successful **model receipts** explicitly record the corrected lower Z=-4 m;
do not use the initial probe as the accepted target-grid definition.
