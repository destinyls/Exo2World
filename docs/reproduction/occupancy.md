# Occupancy: Installation to Evaluation

This covers ten adapted semantic Occupancy models. It does not turn the custom
four-camera dataset into official Occ3D, panoptic or scene-flow supervision.

To **build** the GT/Virtual labels from raw recordings, use the separate
[data_tools/occupancy workflow](../../data_tools/occupancy/README.md). This page
covers prediction-model installation and evaluation, not dataset construction.
Complete [data preparation](data.md), retain real native `gts` labels, and use
the selected [independent environment](environments.md). Define `MODEL`, `WORK`,
`REPO`, `TEMPORAL_INFOS` and `BACKBONE` as described there.

## Source and Installation

Upstream code is **not vendored** for these ten models. Download only the chosen
model, pinned to [sources.json](../../tasks/occupancy_prediction/sources.json),
and comply with that upstream's license and initializer terms:

```bash
python -m tasks.occupancy_prediction.tools.fetch_sources \
  --output "$WORK/occ-upstream" --models "$MODEL"
```

The individual model README links its exact revision, upstream installation
instructions and initializer family. For legacy models, install the legacy
environment and upstream-required operations; for GaussianFormer follow its
separate modern HCU recipe. Set `OCC_NATIVE_WORKDIR` to a new writable directory
for local operator builds. Adapters use isolated build copies, not edits to the
downloaded source. Source availability does not imply every CUDA ABI is tested.

## Initialization

| Model | Required initializer family | Scope |
| --- | --- | --- |
| SurroundOcc | FCOS3D R101-DCN | Image backbone only |
| TPVFormer | FCOS3D R101-DCN | Image backbone and compatible FPN |
| STCOcc | BEVDet R50 stereo | Compatible image/depth/forward tower |
| FB-OCC | Official FB-OCC R50 depth-pretrain | Image backbone, neck and depth net |
| GaussianFormer | FCOS3D R101-DCN | Image backbone; Gaussian head starts fresh |
| SparseOcc | nuImages R50 | Image backbone; decoder starts fresh |
| OccFormer | ImageNet R50 (`resnet50_v1`) | Image backbone, not EfficientNet |
| PanoOcc | FCOS3D R101-DCN | Image backbone |
| COTR | BEVDet R50 stereo | Compatible image/neck/stereo tower |
| OPUS V1 | nuImages R50 | Image backbone; point decoder starts fresh |

Use the pinned upstream README's model-zoo link for manual initializers listed
in [the catalog](assets.json). This release does not mirror those third-party
weights or claim a universal download URL. Verify the producer's digest where
available and freeze your local SHA256 in the formal configuration. The strict
loaders reject missing or incompatible required tensors. Changing the pretrained
family is a new experiment; do not bypass strict loading. No trained Occupancy
checkpoint is currently listed for redistribution.

## Bounded Model and Recovery Validation

Run a real single-device update/evaluation check on one reserved device:

```bash
export OCC_NATIVE_WORKDIR="$WORK/occ-native-$MODEL"
python -m tasks.occupancy_prediction.tools.qualify --model "$MODEL" \
  --upstream "$WORK/occ-upstream" --infos "$TEMPORAL_INFOS" \
  --output "$WORK/occ-single-$MODEL"
```

This is four updates with a small four-anchor evaluation, **not full benchmark
accuracy**. For eight reserved devices, independently start and restore:

```bash
python -m torch.distributed.run --standalone --nproc_per_node=8 \
  -m tasks.occupancy_prediction.tools.qualify_distributed --model "$MODEL" \
  --upstream "$WORK/occ-upstream" --infos "$TEMPORAL_INFOS" \
  --output "$WORK/occ-eight-$MODEL" --phase train
python -m torch.distributed.run --standalone --nproc_per_node=8 \
  -m tasks.occupancy_prediction.tools.qualify_distributed --model "$MODEL" \
  --upstream "$WORK/occ-upstream" --infos "$TEMPORAL_INFOS" \
  --output "$WORK/occ-eight-$MODEL" --phase resume
```

Inspect `train/receipt.json`, `resume/receipt.json`, `resume/metrics.json` and
rank coverage. Four updates plus 16 evaluation anchors demonstrate execution
and recovery only. No formal 100K job is launched by these commands.

## Formal Paired Configuration

The existing paired protocol is seed0, eight ranks, batch1/rank, 100K steps,
validation every 2K, and balanced 4GT+4Virtual for the Mixed arm. Preserve it;
the proportional E2E recipe is not implicitly transferred to Occupancy.

Package the pinned source and adapter, then extract **your locally created
archive** into a new code directory. Do not modify it once workers start:

```bash
python -m tasks.occupancy_prediction.tools.package --upstream "$WORK/occ-upstream" \
  --models "$MODEL" --output "$WORK/occ-$MODEL.tar.gz"
mkdir "$WORK/occ-code-$MODEL"
tar -xzf "$WORK/occ-$MODEL.tar.gz" -C "$WORK/occ-code-$MODEL"
export OCC_CODE_ROOT="$WORK/occ-code-$MODEL"
export CAMPAIGN="$WORK/occ-campaign-$MODEL"
```

The following explicit example is for **SurroundOcc**. It writes configuration
only and records the initializer hash. For another model, use its documented
optimization recipe, not this example under a renamed model key. All required
fields and constraints are checked by `common.formal.validate_config`.

```bash
python - "$CAMPAIGN" "$TEMPORAL_INFOS" "$OCC_CODE_ROOT" "$BACKBONE" <<'PY'
import json, sys
from pathlib import Path
from tasks.occupancy_prediction.common.formal import file_sha256, validate_config
root, infos, code, weights = map(Path, sys.argv[1:])
for arm in ('gt_only', 'gt_virtual'):
    output = root / arm
    output.mkdir(parents=True, exist_ok=False)
    config = dict(model='surroundocc', arm=arm, seed=0, world_size=8,
        batch_per_rank=1, total_steps=100000, val_interval=2000, sampling='balanced',
        pretrained=str(weights), pretrained_sha256=file_sha256(weights),
        infos=str(infos), upstream=str(code / 'upstream'), output=str(output),
        campaign_root=str(root), lr=2e-4, backbone_lr_mult=0.1, weight_decay=0.01,
        warmup_steps=500, warmup_lr=1e-5, min_lr=1e-6, clip_norm=35)
    with (output / 'config.json').open('x') as stream:
        json.dump(validate_config(config), stream, indent=2)
PY
```

After explicit authorization for a formal campaign, run one arm on each reserved
eight-device node, using the same shared package/configuration:

```bash
cd "$OCC_CODE_ROOT"
python -m tasks.occupancy_prediction.tools.train_campaign \
  --config "$CAMPAIGN/gt_only/config.json" \
  --runtime-python "$WORK/envs/$MODEL/bin/python"
# Other node: identical command with gt_virtual/config.json.
```

`--runtime-python` uses a prepared independent interpreter, without changing
model/configuration/paired acceptance rules. Omitting it preserves the legacy
HCU wrapper and its vendor environment requirements. Each worker performs its
own fresh/resumed bounded check and waits for its paired check before starting
formal training. It does not automatically retry a failed run. Never relaunch
an already claimed output or fabricate `qualified.json`.

## Results and Limits

Read the run's `status.json`, logs, checkpoint manifests, validation metrics,
validation-only selection and final Test. Full-state checkpoints are required
for recovery; a model-only file is insufficient. The paired coordinator handles
validation during training and the final Test using validation-best mIoU.
Repeated `qualify` runs are not substitutes for these full evaluations.

The common grid is 200 x 200 x 16 at 0.4 m, deterministically aggregated from
native 0.1 m labels. Keep native frame coordinates, camera order and the defined
validity mask. Report semantic per-class IoU, occupied IoU, mIoU and valid voxel
counts under the shared metric contract. Do not label the custom validity mask
as an official visibility mask, nor report panoptic, flow or official RayIoU
without their missing supervision. [Historical validation](../../tasks/occupancy_prediction/VALIDATION.md)
is distinct from [this release's new-environment checks](validation.md).
