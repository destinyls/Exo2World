# Additional Four-Camera Detectors

PolarFormer, SparseBEV, StreamPETR, BEVDet4D and BEVFormer v2 share the
[five-phase temporal infos](README.md), paired sampler, full-state checkpointing
and detection evaluation. Each model uses its actual upstream implementation,
not the BEVFormer model under a different name. Source revisions and local changes
are recorded in each module's `SOURCE_MANIFEST.json`.

## Scope

These are **custom four-camera ImageNet-R50 recipes**, not official nuScenes
six-camera reproductions. All five passed bounded real-model HCU qualification
on 2026-10-18, including eight-rank full-state resume and detection evaluation.
See [qualification results](#hcu-qualification-result) for the exact limits;
NVIDIA CUDA and long-run accuracy are not established by these checks.
No new training campaign is launched by adding or importing these modules.
Existing BEVDepth/BEVFormer entrypoints, remote jobs, original data and accepted
results are not migrated. Continue existing runs with their frozen code snapshot;
do not copy this updated common runner over an active experiment.

| CLI model | Directory | Sensor history relative to current | Main adaptation |
| --- | --- | --- | --- |
| `polarformer` | [PolarFormer](../polarformer/README.md) | current only | Real calibrated camera visibility, R50 instead of upstream R101/DCN |
| `sparsebev` | [SparseBEV](../sparsebev/README.md) | 8 frames, -3.5 s to 0 at 0.5 s | Dynamic four-view sampling, independent offline windows |
| `streampetr` | [StreamPETR](../streampetr/README.md) | -0.5 s, -0.1 s, 0 | Historical memory without historical labels; reset every anchor |
| `bevdet4d` | [BEVDet4D](../bevdet4d/README.md) | -0.5 s, 0 | Native BEVDet4D view transform and temporal feature fusion |
| `bevformer_v2` | [BEVFormer v2](../bevformer_v2/README.md) | -0.5 s, 0 | GroupDETR and DD3D perspective auxiliary head retained |

All consume FRONT/RIGHT/LEFT/BACK images. Stored RGB and calibration remain
1280x704; model inputs use uniform 0.625 resize to 800x440, then bottom padding
to 800x448. Intrinsics and projection matrices receive the same image transform.
Images use RGB ImageNet normalization before zero padding. Geometric augmentation
is fixed; native GridMask remains where enabled. No CBGS, EMA, LiDAR depth loss
or automatic pretrained detector download is introduced by these five recipes.
BEVDepth's existing depth-supervised recipe is unchanged.

The input frame is canonical model-LiDAR (right +X, forward +Y, up +Z), with
geometric-centre `l,w,h,yaw` boxes. StreamPETR receives each frame's own reference
and ego pose; other projection-based models receive historical cameras expressed
in the current reference. BEVDet4D explicitly supplies camera-to-model and
model-to-global matrices to its native temporal transform.

Each 10 Hz frame is supervised once across five interleaved 2 Hz anchor phases.
Only current-anchor annotations are read. History comes from the original 10 Hz
sensor index; missing history at the scene start repeats the first observation,
with validity flags. No future frame, cross-scene or cross-domain history is used.
StreamPETR is a bounded-window variant, **not** its official persistent sequential
sampler. SparseBEV always uses offline windows, even for single-rank evaluation.

StreamPETR's 2D auxiliary boxes/centres/depth and v2's DD3D targets are projected
from current 3D cuboids. They are geometric amodal targets, not newly annotated
visible boxes. Near-plane clipping and empty views are handled. DD3D class priors
are reordered to the shared ten-class order; unavailable attributes are masked,
not fabricated. Missing velocity follows the shared explicit zero policy.

## Inspect and Prepare

From the repository root, without importing native ML dependencies:

```bash
python -m tasks.detection_3d.common.models
python -m tasks.detection_3d.common.models --model sparsebev --config
python -m tasks.detection_3d.common.models --model sparsebev --verify-source
```

Use an **independent Linux environment per model**. The candidate dependency
baseline is Python 3.10, Torch 2.0.1 / torchvision 0.15.2, CUDA 11.8,
MMCV-full 1.6.0, MMDetection 2.28.2 and MMSegmentation 0.30.0. Install Torch for
the actual hardware first. Build MMCV with native operators against that exact
Torch/CUDA ABI when no matching wheel exists. HCU needs its vendor toolchain;
CPU tests do not certify those native operators or predict throughput.

```bash
python -m venv /path/to/new/model-env
source /path/to/new/model-env/bin/activate
python -m pip install 'setuptools<70' wheel ninja
python -m pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r tasks/detection_3d/sparsebev/requirements-reproduce.txt
MMCV_WITH_OPS=1 python -m pip install --no-build-isolation --no-binary mmcv-full mmcv-full==1.6.0
python -m pip install --no-build-isolation --no-deps -e tasks/detection_3d/bevformer/mmdetection3d
python -m tasks.detection_3d.common.models --model sparsebev --check-environment
```

Replace `sparsebev` in the requirements and check commands with the selected model.
PolarFormer/SparseBEV/StreamPETR/v2 use the bundled MMDetection3D 1.0.0rc6. This is
an explicit port of PolarFormer's older 0.17.x recommendation to the shared box
convention. **BEVDet4D instead installs**
`-e tasks/detection_3d/bevdet4d/upstream`, its pinned 1.0.0rc4 fork with BEVPoolv2.
Do not install both forks in one environment. Native package registries are
process-global; use one detector family per process.

BEVFormer v2's requirements additionally pin Detectron2 v0.6 and DD3D dependencies;
Torch must be installed before building Detectron2. StreamPETR uses ordinary
FP32 PETR attention here and does not require FlashAttention. SparseBEV can use
its upstream PyTorch sparse-sampling fallback; its optional compiled kernel must
be qualified separately. `--check-environment` only checks device availability
and plugin imports, not a successful training step.

Use an explicit local ImageNet ResNet50 state file (torchvision V1
`resnet50-0676ba61.pth`, available from
[PyTorch](https://download.pytorch.org/models/resnet50-0676ba61.pth)). Loading checks
every backbone key; only the unused `fc.*` keys may be extra. Model/source/config,
infos and initialization hashes are frozen in each run. Official nuImages or
FCOS3D model weights are not interchangeable with this initialization.

## Qualify Before Formal Training

Use an existing, complete five-phase infos directory and new output directories.
The commands below execute a bounded mixed-domain smoke, save after step 2,
resume full state to step 4, and run sensor-only validation plus a history-response
check. PolarFormer's history check is explicitly not applicable, not a fabricated
temporal pass. Replace variables with absolute paths outside the source tree.

```bash
MODEL=sparsebev
INFOS=/path/to/complete/five-phase-infos
PRETRAINED=/path/to/resnet50-0676ba61.pth
SMOKE=/path/to/new/sparsebev-8rank-smoke
torchrun --standalone --nproc_per_node=8 -m tasks.detection_3d.common.benchmark \
  --model "$MODEL" --arm gt_virtual --infos "$INFOS" --pretrained "$PRETRAINED" \
  --output "$SMOKE" --smoke --smoke-steps 4 --stop-after 2
torchrun --standalone --nproc_per_node=8 -m tasks.detection_3d.common.benchmark \
  --model "$MODEL" --arm gt_virtual --infos "$INFOS" --pretrained "$PRETRAINED" \
  --output "$SMOKE" --smoke --smoke-steps 4 --resume "$SMOKE/checkpoint_000002"
```

A single-rank smoke is allowed for debugging but cannot authorize formal training.
Formal GT-only and GT+Virtual use the same model-specific qualification, seed,
infos, recipe and initialization, separate outputs, eight ranks, batch 8,
FP32 and the predeclared 200k cosine budget. Mixed uses four GT and four Virtual
anchors per update. Pass `--qualification "$SMOKE"` and omit `--smoke` only after
the matched resumed eight-rank check passes and a campaign is authorized.

Selection remains 12k..200k every 2k updates, all training anchors consumed before
eligibility, highest validation mAP with earlier-step tie break, then one GT test
evaluation. Rank merging checks identities, omissions and duplicates. Missing
attributes still prevent official NDS/mAAE claims. Changing a model, history,
image recipe, code or source invalidates its qualification; do not reuse an older
BEVFormer qualification for any new model. Equal updates do not imply equal
compute across these architectures, and loss values are not cross-model metrics.

The authorized five-batch paired 200k campaign uses the standalone
[`campaign.py`](../campaign.py) controller. Its node assignments, storage policy
and evaluation gates are documented in the
[campaign plan](../../../docs/detection-five-model-200k-campaign.md).

## Local Checks and Packaging

```bash
python -m pytest tasks/detection_3d/common/tests -q
```

The additional tests cover actual image preprocessing, calibrated projection,
current-only labels, temporal ordering, native BEVDet image/calibration layout,
and four-/six-view SparseBEV CPU sampling forward/backward. The local tests alone
do not execute complete detector graphs or multi-rank training; the separate HCU
runs below provide that bounded runtime evidence.

## HCU Qualification Result

On 2026-10-18, each model ran sequentially in its own isolated environment on an
otherwise idle eight-HCU node. Original datasets, initialization weights and old
experiment dependencies were read-only. No formal campaign was started.

| Model | Single-device forward/backward | Eight-rank resume 2 to 4 | Detection evaluation | History response |
| --- | --- | --- | --- | --- |
| PolarFormer | Pass | Pass | 16 samples, pass | N/A: single-frame model |
| SparseBEV | Pass | Pass | 16 samples, pass | Pass |
| StreamPETR | Pass | Pass | 16 samples, pass | Pass |
| BEVDet4D | Pass | Pass | 16 samples, pass | Pass |
| BEVFormer v2 | Pass | Pass | 16 samples, pass | Pass |

The resumed runs verify strict model loading, optimizer update state and per-rank
Python/NumPy/Torch/device RNG restoration. The frozen protocol reconstructs the
same LR schedule and sampler position. Updates 3 and 4 have finite loss and
gradients. Evaluation checks all eight ranks, unique sample identities and no
missing or duplicate predictions. Temporal checks change history while keeping
the current image fixed; PolarFormer is explicitly exempt.

Each output directory retains `qualification.json`, `restore_rank_*.json`,
`checkpoint_000004/`, `history_response_rank*.json` and `val_smoke/` receipts.
Source manifests intentionally do not grant a portable `runtime_qualified=true`:
the formal runner requires a matching run-specific qualification instead.

Only two initial updates and two resumed updates were run, with 16 validation
samples per smoke. No trained-detector accuracy, long-run stability, bitwise
equivalence to an uninterrupted four-step run, or steady-state throughput claim
follows. PolarFormer initially segfaulted during CPU grid construction; the
feature-device geometry fix passed a fresh eight-rank start/resume, with failed
attempt logs preserved. No stress campaign was added.

## HCU Environment and Compatibility

The isolated Lingchu checks use Python 3.10.12, vendor Torch
`2.7.1+das.opt1.dtk25042`, torchvision `0.22.0+das.opt1.dtk25042`, HIP
`6.3.25405`, NumPy 1.23.5, MMCV-full 1.7.2, MMDetection 2.28.2,
MMSegmentation 0.30.0 and nuScenes-devkit 1.1.10. These are separate from the
candidate NVIDIA environment above. Use the vendor-supported Torch/MMCV binaries
and toolchain on HCU; do not replace them with CUDA wheels. Existing shared
dependencies are mounted read-only, with model-specific additions and native
build caches in independent writable directories.

Compatibility changes are intentionally limited:

- PolarFormer registers its native `PseudoSampler3D`, removes an unused GUI
  import and interactive breakpoint, and preserves the final LayerNorm when the
  transformer encoder has zero layers on newer Torch versions. Polar geometry is
  constructed on the feature device, avoiding the expanded CPU trigonometric
  operations where the vendor Torch eight-rank run segfaulted. Coordinate formulas
  and camera projection are preserved and regression-tested.
- SparseBEV, StreamPETR and BEVDet4D disable legacy backbone activation
  checkpointing to avoid reentrant-autograd/DDP double-ready errors. This changes
  memory/recomputation, not model layers or supervised frames.
- BEVDet4D accepts the tested MMCV 1.7.2 boundary, makes the LiDAR-only DAL import
  conditional on `spconv`, and receives its required homogeneous 4x4 BDA matrix.
  Its [build helper](../bevdet4d/README.md#native-operator) builds native BEVPoolv2
  against the active Torch/HIP ABI. Native output and depth/feature gradient tests
  pass; no Python substitute is used for BEV pooling.
- BEVFormer v2 retains DD3D and builds pinned Detectron2 v0.6 with native HIP
  operators. DD3D dependencies, including `tabulate` and `yacs`, are explicit.
  SparseBEV uses its upstream PyTorch sparse-sampling fallback; StreamPETR uses
  ordinary FP32 attention, not FlashAttention.

These checks do not establish NVIDIA CUDA compatibility, long-run convergence,
production throughput or official nuScenes accuracy. Native extensions must be
rebuilt after changing Torch or the CUDA/HIP ABI.

`scripts/export_vendor_sources.py` includes all four newly vendored repositories;
v2 shares `bevformer/upstream` instead of duplicating it. The source-release
exporter includes the shared adapters and all detection modules. Local patches
are included with hashes and original licenses; nested Git metadata, checkpoints,
logs and compiled binaries are excluded. No commit or push is performed here.
