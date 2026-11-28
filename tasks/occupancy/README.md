# Occupancy

Four-camera **RGB -> semantic occupancy** adapters for the existing GT and
Virtual datasets. This task is separate from `video_generation/occ_render`,
which consumes occupancy conditions to generate RGB.

The canonical directory and Python namespace are `tasks/occupancy` and
`tasks.occupancy`. The former `tasks/occupancy_prediction` path remains a
relative compatibility symlink in the repository and source exports. New
commands use the canonical name. This directory contains downstream prediction
models; dataset construction belongs to [data_tools/occupancy](../../data_tools/occupancy/README.md).

## Models and Scope

| Key | Pinned upstream | Adapted path |
| --- | --- | --- |
| `surroundocc` | [SurroundOcc](https://github.com/weiyithu/SurroundOcc) | Dense semantic occupancy, native multi-scale loss |
| `tpvformer` | [TPVFormer](https://github.com/wzzheng/TPVFormer) | Occupancy configuration, not LiDAR segmentation |
| `stcocc` | [STCOcc](https://github.com/lzzzzzm/STCOcc) | Occ3D branch, stereo history; no flow supervision |
| `fbocc` | [FB-BEV / FB-OCC](https://github.com/NVlabs/FB-BEV) | Native depth and semantic occupancy losses |
| `gaussianformer` | [GaussianFormer](https://github.com/huang-yh/GaussianFormer) | V1 Gaussian representation, not GaussianFormer-2 |
| `sparseocc` | [SparseOcc](https://github.com/MCG-NJU/SparseOcc) | MCG-NJU ECCV2024 semantic occupancy |
| `occformer` | [OccFormer](https://github.com/zhangyp15/OccFormer) | R50 dual-path transformer, dense-label adaptation; eight-HCU qualification passed |
| `panoocc` | [PanoOcc](https://github.com/Robertwyq/PanoOcc) | Small semantic occupancy branch, four causal frames; eight-HCU qualification passed |
| `cotr` | [COTR](https://github.com/NotACracker/COTR) | R50 stereo, grouped semantic decoder; eight-HCU qualification passed |
| `opus` | [OPUS](https://github.com/jbwang1997/OPUS) | V1 camera-only, eight causal frames; eight-HCU qualification passed |

Exact commits and configuration paths are in [sources.json](sources.json).
Source downloads live outside the released task directory. Each family runs in
its **own process**: the upstream `mmdet3d`, `model`, and registry namespaces
cannot safely coexist in a single interpreter.

This integration provides bounded **single-device and eight-device qualification
entrypoints**. All ten listed models also have explicit
[paired 100K training entrypoints](TRAINING.md), gated by the new run's paired
initialization and full-state qualification. Single-device qualification uses random initialization,
four optimizer updates (two GT and two Virtual), a full-state save/reload after
update 2, and four held-out GT anchors. This alternating sequence is a coverage
test, not a decision to use 1:1 sampling in future experiments. It does not
establish convergence, benchmark accuracy, DDP recovery, or temporal streaming
quality. [Validation status and environment](VALIDATION.md) records the accepted
qualifications and their environment/adaptation boundaries.

The four additional adapters are described in [NEW_MODELS.md](NEW_MODELS.md).
All four passed eight-HCU training, independent-process full-state restoration
and the shared 16-anchor evaluation on 2026-10-25. The gated formal entrypoints
include native OccFormer, PanoOcc, COTR and OPUS paths. Qualification
alone is not a full benchmark.

FlashOcc was removed from the maintained integration on 2026-10-26. Historical
results, source packages and remote experiment snapshots are retained, but
current fetch, package and training entrypoints no longer accept `flashocc`.

GaussianFormer has a separate [HCU environment and native-operator guide](gaussianformer/HCU.md).
Do not install its MMLab 2 dependencies into the legacy MMLab environments.

The shared [training efficiency guide](PERFORMANCE.md) covers exact target
aggregation, bounded prefetch, optional derived-target caching, reduced gradient
validation synchronization and eight-device A/B throughput measurement. It does
not enable formal experiments automatically.

## Shared Data Contract

- Reuse `tasks.detection_3d.common.temporal.TemporalIndex` and its frozen scene
  splits. The five interleaved 2 Hz phases retain every 10 Hz anchor. Historical
  images and poses are inputs; historical occupancy targets are not read.
- Cameras retain the order `CAM_FRONT,CAM_RIGHT,CAM_BACK,CAM_LEFT` and native
  **1280 x 704** images with matching intrinsics. No extra resize is introduced.
- Input occupancy is `gts/<scene_name>/<sample_token>/labels.npz`, key
  `semantics`, with `gts/occ_meta.json`. Its native XYZ grid is
  `1280 x 1280 x 128`, 0.1 m, origin `[-64,-64,-6]`.
- The common prediction target is `200 x 200 x 16`, **0.4 m**, bounds
  `[-40,-40,-4]` to `[40,40,2.4]`, in native ego coordinates: forward X, left Y,
  up Z. It is not the rotated detector LiDAR frame. The lower Z bound preserves
  the actual road surface near -3 m; blindly using Occ3D's default vertical
  range would discard this supervision.
- Native occupied classes 1..16 retain their meanings; native free 17 becomes
  canonical free 0; native unknown 0/255 becomes ignore 255. Upstream adapters
  explicitly translate free-first/free-last conventions.
- Each target voxel reduces an aligned 4x4x4 native block. Occupied majority
  wins over free; tied occupied classes use the lower ID. A voxel is free only
  if all 64 contributors are explicitly free. Unknown is never treated as free.
- Source datasets, RGB, native occupancy, and existing infos are read-only.
  Target conversion is on demand and does not rewrite them.

The existing datasets do **not** supply official camera/LiDAR visibility masks.
The evaluator therefore uses derived label validity, not a fabricated visibility
mask. Results must not be called official Occ3D leaderboard scores.

## Adapter and Evaluation Interface

`OccupancyDataset.sensors(index)` returns images, calibrated projections, poses
and causal history without reading target files. `target(index)` supplies the
common semantic grid separately. Each adapter exposes:

```python
adapter = build_adapter(model_name, upstream_root, device="cuda")
losses = adapter.loss(sensor, target)  # native differentiable loss dictionary
prediction = adapter.predict(sensor)  # integer XYZ labels, no target argument
```

STCOcc and FB-OCC additionally use real projected LiDAR depth **during training
only**. They are RGB-only at inference, but should be grouped as depth-supervised
models when interpreting results. SparseOcc consumes eight historical/current
frames. STCOcc consumes three stereo frames; persistent BEV state is reset for
independent qualification anchors. FB-OCC's qualified path uses one current
frame. A long sequential streaming run is not implied by these checks.

`common.metrics.OccupancyMetrics(expected_ids)` is shared across all models.
It rejects duplicate, unexpected, missing, malformed and unmapped predictions.
It reports semantic IoU per class, occupied-class mIoU, geometric occupied IoU,
the confusion matrix and exact covered frame IDs. Metric values are fractions.
Classes with zero union are reported as `null`, listed in `missing_classes`,
and excluded from the mean. Compare models on the **same complete split** and
check this class coverage; four-anchor smoke scores are not comparable accuracy
results. RayIoU, panoptic occupancy and occupancy flow are not implemented here.

## Run a Bounded Qualification

Use a separate environment described in [VALIDATION.md](VALIDATION.md), then
run from the repository root. Do not install into an active experiment's venv.
`requirements-common.txt` covers only the shared NumPy/OpenCV data layer;
it deliberately does not mix incompatible Torch/MMLab model environments.

```bash
python -m tasks.occupancy.tools.fetch_sources \
  --output temp/occupancy-upstream

python -m tasks.occupancy.tools.qualify \
  --model surroundocc \
  --upstream temp/occupancy-upstream \
  --infos /absolute/path/to/frozen-five-phase-infos \
  --output /absolute/path/to/new-qualification/surroundocc
```

The output directory must not exist. Artifacts include `resolved_model.json`,
`full_step_000002.pth`, `metrics.json`, `receipt.json`, and isolated native source
adaptations with before/after hashes. A successful receipt must read
`qualified_single_device`. Missing metrics or a failed receipt is not success.
The full-state checkpoint contains model, optimizer, scheduler and Python/NumPy/
Torch/device RNG state. This check reloads **in the same process**, not a new
distributed job.

### Eight-Device Save, Exit, Restore and Evaluation

`tools.qualify_suite` executes each requested family sequentially, using exactly
eight devices. Each model receives four synchronized optimizer updates with
global batch 8. The fixed qualification plan covers four GT and four Virtual
anchors per update; this is **not** the sampler for a future formal experiment.
AdamW, constant lr=1e-5, random initialization and seed 0 match the minimal
single-device checks. Images remain 1280 x 704.

After update 2, every rank saves its model (including buffers), optimizer,
scheduler, Python/NumPy/Torch/local-device RNG and sampler cursor. The first
`torchrun` must exit successfully before a new one starts. Restoration requires
an exact recursive state digest, the same frozen source/data contract and all
eight nonempty rank checkpoints. The second process runs updates 3 and 4;
parameter hashes must agree across all eight ranks at both phase boundaries.

Evaluation broadcasts rank-zero model buffers, partitions the same **16 held-out
GT anchors** across eight ranks without padding, and merges confusion matrices
only after checking complete, unique frame IDs and indices. The native models
still use their documented independent-anchor history behavior, not an implied
long-running streaming-state checkpoint contract. No bitwise uninterrupted-vs-
resumed trajectory equivalence or benchmark accuracy is claimed.

In a separately allocated idle eight-device container, set `OCC_CODE_ROOT` to
the immutable packaged source revision containing `source_manifest.json`,
`OCC_QUALIFICATION_ROOT` to the isolated writable cache/output root, and
`OCC_BASE_RUNTIME` to the read-only legacy dependency root. Set
`OCC_GAUSSIAN_ENV` to the independently built GaussianFormer venv; its default
is `$OCC_QUALIFICATION_ROOT/gaussian_env`. Then run:

```bash
python -m tasks.occupancy.tools.qualify_suite \
  --root /absolute/path/to/new-eight-device-attempt \
  --upstream /absolute/path/to/pinned-upstream \
  --infos /absolute/path/to/frozen-five-phase-infos
```

The new attempt's `results/` must not exist. Native source preparation and builds
are coordinated through rank zero; build errors propagate to every rank. The
launcher uses loopback-address static rendezvous and disables automatic worker
restarts. A failed model stops the suite; preserve its attempt and use a new
output root for a corrected retry. `--models` permits a bounded subset so already
accepted models need not be rerun after an unrelated adapter failure.

Acceptance requires both successful phase exits, eight complete rank receipts,
the step-2 full-state manifest, `resume/rank_audit/collection.json`, all eight
evaluation shards, `resume/metrics.json`, and `qualified_eight_device` in the
model receipt. A running job or a subset of these files is not acceptance.

`tools.package` creates a source-only bundle and SHA256 manifest;
`tools.deploy` is an explicit Lingchu/HCU deployment helper that refuses occupied
nodes and existing names. It mounts datasets and old dependency trees read-only,
with only the new qualification root writable. `tools/runtime.sh` uses the
existing compatible legacy dependency tree without installing into it. These
are operational helpers, not portable public cluster credentials or launchers.

## Explicit Upstream Adaptations

- Four-camera constructor defaults, grid extents, class mappings and image
  normalization are handled in each adapter, not patched globally at import.
- Compatibility changes are applied to a **new source copy**, match the pinned
  source exactly, and produce `compatibility.json`. Original source snapshots
  and historical experiments remain unchanged.
- SparseOcc uses its official PyTorch sampling fallback on HCU. The inherited
  BTG/BGT scale-weight layout mismatch is corrected and covered by actual
  upstream-function output/gradient tests.
- STCOcc's documented upstream X/Y image normalization swap is corrected for
  non-square images. A native-function test projects the image center to
  `(0.5,0.5)`. This corrected variant is not bit-identical to its paper config.
- STCOcc/FB-OCC build native BEVPoolv2 against the current Torch/HIP ABI. Unused
  optional TensorRT imports are lazy; TensorRT itself is not qualified.
- GaussianFormer requires real sparse convolution and Gaussian aggregation.
  Its compile-time 18-class Gaussian kernel must be built separately for our
  17 mapped classes. No dense/fake replacement is supplied.

## Local Regression

### Read-Only Curve Analysis

`tools/analyze_class_curves.py` derives diagnostic validation curves from saved
confusion matrices. The fixed mean includes occupied classes with positive GT
support in the reference validation set, and requires identical GT support and
frame membership across every checkpoint. Absent-GT trailer false predictions
are reported separately; their source-class false negatives still count.
The original dynamic-union mIoU and checkpoint selections are preserved.

The input snapshot contains `runs[model/arm].records`, each with the original
metric payload, source hash, class order, and verified coverage identity hashes;
see the analysis tests for a minimal schema. It must be collected read-only from
completed `metrics.json` and matching `rank_audit/collection.json` receipts.
No inference, checkpoint loading, or remote writes are performed by this tool.
Plotting additionally requires Matplotlib; this is not a training dependency.

```bash
python -m tasks.occupancy.tools.analyze_class_curves \
  --snapshot /path/to/read-only-snapshot.json \
  --output-dir /path/to/new-analysis-directory
```

Outputs contain all completed points, paired same-step comparisons, trailer
false-positive source classes, original selections, diagnostic best steps, and
PNG/SVG curves. Diagnostic best steps do not replace frozen selection or test
results. Aggregate matrices cannot identify affected frames or objects.

### Tests

```bash
python -m pytest tasks/occupancy/tests \
  tasks/detection_3d/common/tests/test_temporal.py -q
ruff check tasks/occupancy
```

Core CPU tests need NumPy, pytest and Torch for input/projection tests. Source
regressions use the fetched exact revisions via `OCC_UPSTREAM`; otherwise they
explicitly skip. CPU tests do not prove an accelerator operator works.

Upstream licenses remain in force, including FB-BEV's NVIDIA research terms
and GaussianFormer's Gaussian-splatting-derived non-commercial components.
See [third-party notices](../../THIRD_PARTY_NOTICES.md). No dataset, pretrained
weight, generated RGB or third-party source redistribution rights are implied.
