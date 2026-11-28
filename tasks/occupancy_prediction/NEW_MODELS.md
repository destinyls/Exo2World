# Additional Occupancy Adapters

These four families reuse the common GT/Virtual splits, four cameras, native
1280 x 704 RGB, canonical ego-frame 0.4 m target and confusion-matrix evaluator.
Original datasets and existing experiment snapshots remain unchanged. Source
commits and official configuration paths are pinned in `sources.json`.

## Variants and Supervision

| Key | Native architecture | Input history | Label convention / supervision |
| --- | --- | --- | --- |
| `occformer` | R50, dual-path 3D encoder + Mask2Former | Current RGB | Canonical free-first; native mask/class losses and real LiDAR depth during training |
| `panoocc` | PanoOcc-small R101, voxel queries and temporal fusion | 1.5, 1.0, 0.5 seconds history + current | Semantic branch only; optional box-detection branch disabled; free-last CE and Lovasz |
| `cotr` | R50 BEVStereo, compact occupancy and grouped masks | 1.0, 0.5 seconds history + current | Free-last, group definitions remapped; real LiDAR depth during training |
| `opus` | OPUS V1 tiny R50, progressive sparse point refinement | 3.5 to 0 seconds at 0.5-second intervals | 16 occupied outputs, free by absence; no future images or LiDAR fusion |

All predict methods consume sensor data only. Depth targets and occupancy are
training supervision, never inference inputs. `mask_camera` / `mask_lidar`
arguments carry **label validity**, not unprovided official visibility masks.
No official Occ3D leaderboard equivalence is claimed.

## Adaptation Boundaries

- OccFormer's nuScenes head samples labeled LiDAR points upstream. This dataset
  instead supplies valid dense occupancy voxel centers to that sampling path.
  Matching and uncertainty candidates are restricted to valid labeled centers;
  unknown voxels are not negative mask supervision. This is a documented dense
  supervision adaptation, not an exact reproduction of sparse nuScenes labels.
  Native BEVPool v1 is rebuilt for Torch/HIP. Legacy mask assigner, sampler,
  costs and Dice loss have private registry names to avoid overriding MMDetection
  components. Camera-only evaluation retains the native voxel prediction and
  skips the auxiliary LiDAR segmentation output when no points are supplied.
- PanoOcc uses native semantic-only mode. Each anchor reconstructs its causal
  history; historical projection uses the historical ego frame, followed by
  native pose-based BEV warping. No persistent cross-anchor state is assumed.
- COTR retains group-wise matching and mask losses, translates class groups,
  excludes unknown labels from semantic mask classes, and passes valid labels
  through the native masked loss interface. Both the transformer camera embedding
  and attention configuration use four cameras. Its native `occ` result is
  translated into the shared canonical prediction grid.
- OPUS keeps native PyTorch multi-view sampling when the optional CUDA-only
  extension is absent. The inherited BGT/BTG scale-weight mismatch is corrected;
  the upstream function has an output and gradient regression test. OPUS V2,
  future-frame variants and camera/LiDAR fusion are outside this integration.

## Environment and Qualification

Use an independent legacy MMLab environment described in [VALIDATION.md](VALIDATION.md):
Torch 2.7.1 / HIP 6.3, HCU-built MMCV 1.7.2, MMDetection 2.28.2 and compatible
MMSegmentation/MMDetection3D. These versions describe the existing Lingchu
qualification runtime, not a new portable environment verified on NVIDIA GPUs.
Each family uses a fresh process and private source copy; never import all
upstream registries together or install into a running experiment's environment.
Upstream model-specific imports/operators require actual HCU qualification;
accepted attempts and their limits are recorded in [VALIDATION.md](VALIDATION.md).

Fetch only the requested upstream repositories:

```bash
python -m tasks.occupancy_prediction.tools.fetch_sources \
  --output /path/to/upstream --models occformer panoocc cotr opus

python -m tasks.occupancy_prediction.tools.package \
  --upstream /path/to/upstream --models occformer panoocc cotr opus \
  --output /path/to/new-source-package.tar.gz
```

In an isolated idle eight-device allocation, set `OCC_CODE_ROOT`,
`OCC_QUALIFICATION_ROOT` and `OCC_BASE_RUNTIME` as described in the main README:

```bash
python -m tasks.occupancy_prediction.tools.prepare_legacy_env \
  --root "$OCC_QUALIFICATION_ROOT" --base-runtime "$OCC_BASE_RUNTIME"

python -m tasks.occupancy_prediction.tools.qualify_suite \
  --root /path/to/new-attempt --upstream /path/to/upstream \
  --infos /path/to/frozen-five-phase-infos \
  --models occformer panoocc cotr opus
```

The preparation step copies only YAPF into a private dependency overlay and
warms its grammar cache serially. It never repairs or deletes caches inside a
shared experiment environment. Use the same Python interpreter as `runtime.sh`.

The bounded protocol is unchanged: 8 ranks, 4 GT + 4 Virtual per step, random
initialization, two updates, independent process restart with exact full-state
restoration, two more updates, then 16 unique held-out GT anchors. It is not a
formal run, full validation split, convergence test or Virtual-benefit result.
A failed model stops the suite. Keep that attempt and retry only the failing
family with a new source revision/output path; do not rerun accepted models.

The authorized paired 100K entry accepts OccFormer, PanoOcc, COTR and OPUS.
Each new pair must pass the formal initializer, independent eight-rank full-state
restore and 16-anchor evaluation gate before starting fresh at update 1.
This gate runs independently for each new model/arm configuration.

These paired formal runs use the existing frozen splits, seed0, FP32,
global batch8, 8GT or 4GT+4Virtual random cycling, 100K cosine and full Val every
2K. OccFormer starts from ImageNet R50; PanoOcc starts from the FCOS3D
R101-DCN image backbone. Necks and occupancy heads start from the same seed
within each pair, not from task-trained occupancy weights.
OccFormer uses peak LR1e-4, backbone multiplier1 and clip5;
PanoOcc uses LR2e-4, backbone multiplier0.1 and clip35. OccFormer retains its
native no-decay normalization/query/position groups. All use AdamW, weight
decay0.01, 500 warmup updates and minimum LR1e-6. These are adapted 100K
experiments, not a claim of the original papers' exact training recipes.
OPUS loads the nuImages cascade MaskRCNN R50 image backbone, with seed0 neck/head,
LR2e-4, backbone and sampling-offset multipliers0.1, and clip35. COTR loads the
verified BEVDet R50 image/neck/stereo tower, with changed depth-bin/context layers and
3-D BEV/OCC heads initialized by seed0, uniform LR2e-4 and clip5. Both retain
the same 100K scheduler, AdamW and paired sampling/evaluation policy above.
Only PanoOcc may explicitly enable the accepted prepared-input path in formal runs.
OccFormer, COTR and OPUS use their qualified native paths, without experimental deterministic
kernel replacements or a claim of bitwise independent-trajectory replay.

## Training Throughput

These adapters also expose an optional deterministic host-preparation path:
camera ordering/normalization, label conversion and depth targets can be built
by the bounded CPU loader, pinned, then transferred without a host wait for each
tensor. `--prepared-inputs` enables it in qualification; it is off by default.
The model, history, FP32, loss and batch/sampling protocol are unchanged.
See [PERFORMANCE.md](PERFORMANCE.md#prepared-native-inputs) for the reproducible
eight-device A/B, per-model recommendation criteria and memory constraints.
The same-state follow-up qualifies OPUS's optional prepared path for bounded
numerical and full-state recovery checks, not for independent long-trajectory
equivalence. OccFormer and COTR remain unaccepted for default optimization;
their limitations and isolated backend controls are recorded in that document.
The earlier ordered-operator diagnostic made OPUS's independent 24-step replay
exact, at a substantial throughput cost. The fused follow-up locates COTR's
first real backward discrepancy in native deformable-attention value-gradient
accumulation and provides an isolated replacement. COTR and OPUS now pass three
independent eight-rank, 24-update trajectories, including final gradient,
parameter, buffer, optimizer and RNG hashes. OccFormer still fails continuous
replay despite a passing same-state check and lower operator cost. See the latest per-model results
and timing in [PERFORMANCE.md](PERFORMANCE.md#ordered-operator-diagnosis).
These experimental implementations remain opt-in: beating the slow ordered
reference is insufficient when net throughput remains below the native path.
No formal defaults or existing experiments are changed, and bounded replay
does not establish unchanged full-training accuracy.

## Licenses

Keep each pinned upstream license. In particular, PanoOcc is GPL-3.0; do not
describe a combined distribution as entirely MIT/Apache. This module fetches
third-party sources separately and does not grant dataset or pretrained-weight
redistribution rights. See [third-party notices](../../THIRD_PARTY_NOTICES.md).
