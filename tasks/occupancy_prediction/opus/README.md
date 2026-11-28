# OPUS V1

OPUS V1 camera-only with eight causal frames. Neither future images nor LiDAR fusion are used; the nuImages R50 initializes the image backbone only.

## Source and Environment

Pinned source: [fdb17339f401](https://github.com/jbwang1997/OPUS/tree/fdb17339f40168ea0ceda9615863e3f5d0c3f5ce). The upstream config is `configs/opusv1_nusc-occ3d/opusv1-t_r50_704x256_8f_nusc-occ3d_100e.py`. Source must be acquired separately and its license remains in force.

Use the legacy Occupancy environment plus this pinned upstream's documented MMDetection3D fork and native operations. Common requirements alone are not a complete model installation.

```bash
export MODEL=opus
python -m tasks.occupancy_prediction.tools.fetch_sources \\
  --output "$WORK/occ-upstream" --models "$MODEL"
python scripts/reproduction/assets.py list --model "$MODEL"
python scripts/reproduction/assets.py show --asset nuimages_r50
```

Define `WORK` and install the isolated [environment](../../../docs/reproduction/environments.md) first. The initializer family is **`nuimages_r50`**; obtain it from the catalog's public or upstream-manual location. Do not substitute another backbone checkpoint. No trained OPUS V1 checkpoint is listed for redistribution.

## Data

Use the authorized GT/Virtual RGB datasets with real native `gts`, not the placeholder-camera Virtual source. Follow [asset acquisition](../../../docs/reproduction/assets.md) and [infos preparation](../../../docs/reproduction/data.md). Stored images and actual model input are 1280 x 704. Native 0.1 m labels are deterministically aggregated to the shared 0.4 m grid; no synthetic visibility mask is passed off as an official one.

## Train, Resume and Evaluate

Follow the complete [Occupancy workflow](../../../docs/reproduction/occupancy.md) with `MODEL=opus`:

1. Fetch the pinned source and build native operations in a new work directory.
2. Run the bounded single-device check; for distributed recovery, run the eight-rank `--phase train` and separate `--phase resume` commands. Check both receipts and the 16-anchor metric coverage.
3. For formal paired training, freeze initializer SHA256, model-specific optimization settings, source package and dataset manifest. Use [the training protocol](../TRAINING.md) and [additional model recipes](../NEW_MODELS.md). Launch each arm on its own reserved eight-device node with `train_campaign --runtime-python` pointing to its prepared environment. The common controller qualifies both arms before formal updates.
4. Validate every 2K; use validation-best mIoU for final Test. Keep complete optimizer/scheduler/RNG checkpoints for recovery, not only model tensors. Do not overwrite or silently restart an existing claimed run directory.

The formal contract is balanced GT/Virtual, seed0, 100K, eight ranks and batch1/rank. Model-specific initializer/optimizer rules still apply; do not rename the SurroundOcc example and assume it reproduces this model.

## Result Scope

Report the shared semantic per-class IoU, occupied IoU, mIoU and valid voxel counts with their evaluation mask and split. These are custom four-camera results, not official six-camera, panoptic, flow or RayIoU benchmark claims. Historical qualifications are in [VALIDATION.md](../VALIDATION.md); [new-environment verification](../../../docs/reproduction/validation.md) is a separate record. CPU CI alone is not accelerator or accuracy reproduction.
