# Occupancy Rasterizer

This directory supplies the Gaussian rendering backend used by Exo2World.
The extension, semantic palette, and Gaussian renderer are retained. Legacy
six-camera dataset drivers have been removed.

## Build

From the repository root, in the model's PyTorch environment:

```bash
python -m pip install --no-build-isolation ./occ_rasterizer/diff-gaussian-rasterization
```

For Hygon DTK/HIP, activate the matching PyTorch environment and source
`/opt/hyhal/env.sh` before building.

## Render Conditions

Use the maintained four-camera entrypoint from the repository root:

```bash
python occ_render/data_processing/prepare_condition_dataset.py \
  --dataset_path /path/to/Exo2World-Dataset \
  --occ_base_path /path/to/Exo2World-Dataset/gts \
  --camera_names CAM_FRONT,CAM_RIGHT,CAM_BACK,CAM_LEFT \
  --width 1920 --height 1080 --fps 10 \
  --semantic_render_backend gaussian \
  --rasterizer_path occ_rasterizer
```

Semantic OCC and Box conditions retain native camera calibration at 1920x1080.
Resizing to 1280x704 occurs in the model input loader, not in dataset preparation.
See the [data contract](../../../docs/data-contract.md) for voxel geometry and validation.
The separate [refine_occ005 package](../occ_render/data_processing/refine_occ005/README.md)
is preserved and must be invoked explicitly for its accumulation workflow.

## Acknowledgement

Many thanks to these excellent projects:

- [3DGS](https://github.com/graphdeco-inria/gaussian-splatting)
- [UniScene](https://github.com/Arlo0o/UniScene-Unified-Occupancy-centric-Driving-Scene-Generation)
- [SurroundOcc](https://github.com/weiyithu/SurroundOcc?tab=readme-ov-file)
