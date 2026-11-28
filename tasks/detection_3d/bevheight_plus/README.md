# BEVHeight++ (Vehicle Branch)

## Reproduce from a Fresh Checkout

Model key: `bevheight_plus`. Initializer catalog key: `resnet50_v1`.

1. Create the model's isolated [environment](../../../docs/reproduction/environments.md); install its native operators and retain the resolved package versions.
2. Acquire authorized [GT/RGB Virtual data and the initializer](../../../docs/reproduction/assets.md), then generate the shared [infos and frozen splits](../../../docs/reproduction/data.md).
3. Set the following model selection, then follow the complete [installation-to-evaluation workflow](../../../docs/reproduction/detection.md). Follow the common detector qualification and formal commands, then the height-specific workflow.
4. Keep outputs outside the checkout. Accept recovery/evaluation receipts before launching a formal run; select on Val and report Test separately.

```bash
export MODEL=bevheight_plus
python scripts/reproduction/assets.py list --model "$MODEL"
python scripts/reproduction/assets.py show --asset resnet50_v1
```

No trained checkpoint package is listed for distribution; train from the documented public initializer.

[Current verification scope](../../../docs/reproduction/validation.md) distinguishes CPU contracts, historical HCU evidence and new accelerator checks. The detailed sections below retain their original variant, schedule and resolution; do not mix historical recipes with the explicit native-image workflow above.


Four-camera adaptation of the official vehicle branch in
[BEVHeight_Plus](https://github.com/yanglei18/BEVHeight_Plus), pinned at
`32c67433f8facca6ea3976cfc03c14f9932ed9a2`.
The upstream directory is named `nuscense_bevheight_plus` (upstream spelling).
This is not BEVDet4D renamed, nor an official six-camera nuScenes result.

## Model and Data

- Native R50, depth/height view transformers, temporal BEV fusion and detection head.
- Native two-stage transfer: train the depth branch, then transfer/freeze image,
  neck and depth parameters; train new height, fusion and detection components.
- Current plus eight causal historical observations at 0.5-second spacing.
  Only the current observation supplies detection and point supervision.
- Shared five-phase 2 Hz anchor infos over unchanged 10 Hz source data; four
  cameras. Mixed sampling defaults to balanced GT:Virtual = 1:1.
- `--image-input original` retains 1280x704; `scaled` uses 800x440 plus bottom padding.
- LiDAR is training-only depth/height supervision. Inference receives camera
  images and calibration, with no LiDAR targets or box annotations.

`runtime.py`, `inputs.py`, `model.py` and `native.py` own these differences.
Common components supply the sampler, evaluation, checkpoint and temporal index;
they do not replace the native detector with a universal architecture.

## Height Geometry

The reference is **current model-LiDAR z=0**, not an estimated physical ground
plane. Camera offset is signed and may be negative. Projection intersects each
camera ray with candidate reference-height planes, excluding horizon and
behind-camera intersections. Historical cameras are transformed into the
current reference before lifting. Pitch/roll and translations remain in calibration.

Depth and height supervision select the same nearest visible current point per
pixel/feature cell. Height binning is uniform over [-4,2), 80 bins. An explicit
validity mask preserves genuine zero heights. This corrects the upstream
zero-as-missing and shifted-bin encoding for this adaptation; it is recorded as
a deliberate difference, not an unchanged official recipe. Points outside the
height range do not supervise height, but may still supervise depth.

## Environment and Entry Points

Use a separate Linux environment based on [requirements-reproduce.txt](requirements-reproduce.txt).
Torch, torchvision and MMCV native operators must match CUDA/HIP; do not install
a CUDA wheel over a working HCU Torch. The model loads its own pinned MMDetection3D
1.0.0rc4 fork. Never register it in the same interpreter as another detector fork.

```bash
python -m tasks.detection_3d.common.models --model bevheight_plus --verify-source
MAX_JOBS=2 python -m tasks.detection_3d.bevheight_plus.build_ops \
  --model bevheight_plus --build-dir /absolute/isolated-cache/bevheight-plus
python -m tasks.detection_3d.common.models --model bevheight_plus --check-environment
```

Acquire R50 ImageNet initialization and prepare common infos as described in
[the shared guide](../common/ADDITIONAL_MODELS.md). No private dataset or trained
detector weights are bundled. The [source manifest](SOURCE_MANIFEST.json)
records native sources; the run manifest fingerprints the integration too.

For a bounded eight-rank depth-stage run, use the following, replacing paths:

```bash
torchrun --master-addr=127.0.0.1 --master-port=29541 --nproc_per_node=8 \
  -m tasks.detection_3d.common.benchmark \
  --model bevheight_plus --height-stage depth --arm gt_virtual \
  --infos /absolute/infos --pretrained /absolute/resnet50-0676ba61.pth \
  --output /absolute/new-depth-run --image-input original --budget 50000 \
  --height-recipe mixed100k_v1 --sampling-policy balanced --seed 0 \
  --smoke --smoke-steps 4 --stop-after 2 --workers 1
```

Repeat with `--resume /absolute/new-depth-run/checkpoint_000002` instead of
`--stop-after 2`. Fusion uses a **different output directory**, `--height-stage fusion`
and `--height-parent /absolute/new-depth-run/checkpoint_000004/full_state.pth`.
Repeat the same stop/resume check for fusion, keeping the parent argument.
Choose an unused rendezvous port when running checks concurrently.
Full-state checkpoints include optimizer, schedule position, per-rank RNG and
sampling coverage. A parent must have a complete matching manifest.

## Optional Execution Optimization

`--height-efficiency` is opt-in and must be present in both qualification and
formal commands. Together with `--workers 4`, it enables pinned-memory prefetch
and grouped loss logging. Before the stage-local 10K boundary, only current RGB
is decoded and uploaded; full historical calibration is retained, and the
native inactive-history branch remains unchanged. At update 10K the loader
automatically supplies all nine observations again. Image resolution, anchor
order, losses, gradient clipping, LR, EMA and evaluation schedule are unchanged.
The compact host image tensor is `[1,1,4,3,704,1280]`; the native model's temporal
layout is reconstructed on the device only while historical features are disabled.

This does not guarantee bitwise reproducibility on HCU: gradient equivalence
must be checked against repeat-run floating-point variation on the same device.
An existing run requires `--resume` plus an explicit `--height-continuation`
receipt in the benchmark, or `--resume` and `--continuation` in the workflow.
It writes a separate run and preserves the original checkpoint and results;
qualification cannot be reused after source or execution settings change.

## Formal GT-only and Mixed Recipe

`mixed100k_v1` is an explicit project recipe: **50K depth + 50K fusion**,
eight ranks, global batch 8 (4 GT + 4 Virtual for Mixed, 8 GT for GT-only), seed 0, FP32 and original
1280x704 four-camera images. Both stages use AdamW, peak LR 5e-5, weight decay
0.01, 500-step linear warmup from 0.001 of peak, stage-local cosine decay to
0.001 of peak, and gradient clipping at 5. This LR scales the vehicle recipe's
batch-32 LR 2e-4 to batch 8; it is not the old bounded smoke schedule.

Each stage starts current-only for 10K updates, then activates eight historical
observations at 0.5-second spacing. EMA uses decay 0.9999 with a 2000-update
exponential ramp. EMA updates, shadow weights and rank-local EMA buffers are
included in full-state recovery. Periodic validation uses EMA without changing
the live model, optimizer, training buffers or RNG state.

Stage 1 starts from ImageNet R50. Stage 2 transfers only allowlisted image
backbone/neck/depth parameters from **this run's final 50K depth EMA** and freezes
them. Height, fusion and detection components are newly initialized, with a new
optimizer, 50K scheduler and EMA counter. It does not resume the depth optimizer
or use a short qualification checkpoint. Native task heads are explicitly
initialized where MMCV does not recurse through `torch.nn.ModuleList`.

First qualify both stages with the recipe above. Their output directories must
be named `depth` and `fusion` under one qualification root. The fresh workflow
validates the recipe/code/data identity before starting:

```bash
python -m tasks.detection_3d.bevheight_plus.workflow \
  --model bevheight_plus --root /absolute/new-formal-plus \
  --arm gt_virtual \
  --qualification /absolute/qualified-plus \
  --infos /absolute/infos --pretrained /absolute/resnet50-0676ba61.pth
```

Use `--arm gt_only` for the matched GT-only control and both of its qualification
stages. The `mixed100k_v1` recipe name is retained for checkpoint compatibility;
the explicit arm selects sampling. Each arm must use its own final Depth EMA as
the Fusion parent. A GT-only qualification does not qualify Mixed training.

Every 2K updates saves full state and runs eight-rank GT validation before
continuing. Stage 1 supplies its final EMA, with no test-based selection. Stage 2
selects maximum validation mAP among eligible checkpoints from 12K onward
(coverage required, earlier step breaks ties), then tests once. Original data,
five-phase infos and existing runs remain unchanged. The workflow refuses an
existing run rather than silently restarting or overwriting it.

## Validation Boundary

A four-update qualification proves engineering behavior, not mAP or convergence.
The vehicle adaptation, signed reference plane, four-camera data and Mixed
sampling differ from the official paper; report them explicitly.

See [integration validation](../../../docs/bevheight-integration.md) for measured
CPU/HCU results, campaign locations and limitations. Publishing is separate.

Upstream code retains its [MIT license](upstream/LICENSE); embedded OpenMMLab
components retain their own license and copyright notices.
