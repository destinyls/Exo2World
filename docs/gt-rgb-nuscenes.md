# Real GT RGB at 1280 x 704

`scripts/export_gt_rgb_dataset.py` creates an independent nuScenes-style GT dataset
with the same image geometry as the Virtual RGB export. RGB remains real camera
data, not diffusion output. The source dataset and published outputs are never
overwritten. Four physical cameras, keyframe-only 10 Hz, and 81-frame scenes are
the supported source contract, not the official six-camera nuScenes benchmark.

## Geometry and Data

- Decode native 1920 x 1080 RGB, resize to 1280 x 720 with OpenCV `INTER_AREA`,
  then center-crop rows `[8:712]` to 1280 x 704. JPEG quality defaults to 95.
- Reuse `exo2world_geometry.preprocess_frame` and `scale_intrinsic`; apply the
  intrinsic transform exactly once: `fx, fy, cx *= 2/3; cy = cy * 2/3 - 8`.
- Update camera `sample_data` paths/dimensions and `calibrated_sensor` intrinsics.
  Rebuild `camera_sensor` and `cams` in auxiliary JSON and all three infos PKLs
  from final API tables. Do not execute old Pickle indexes.
- Preserve sample IDs, timestamps, camera extrinsics, ego poses, 3D boxes and
  their point counts. Scene subsets rebuild instance chains within the subset.
- Independently copy referenced LiDAR and both `gts` (0.1 m) and `gts_0.2` OCC
  payloads, with checksum receipts. Source archive ZIPs and old model indexes
  are not copied. OCC voxel grids are not resized with the RGB.
- Rasterized OCC/Box Condition images are not part of this export. To recreate
  historical OCC2Video inputs, render directly at 1280 x 704 using the exported
  native intrinsics; do not apply the original-size transform a second time.
  The original 1920 x 1080 dataset remains the input to existing native renderers.
- Unknown cached pixel projection/2D annotation fields cause an explicit error,
  rather than publishing stale derived geometry.

## Pilot, Full Export and Recovery

Run on a CPU host/container with `numpy`, `opencv-python`, `Pillow`, and
`nuscenes-devkit`; no HCU, model weights or video generation is required.

```bash
python scripts/export_gt_rgb_dataset.py \
  --source-root /path/to/datasets/gt_vehicle_nuscenes_full \
  --output-root /path/to/experiments/gt_rgb_1280x704_pilot/dataset \
  --scene-name 2023-03-17-15-53-02_1_0_vehicle_1_seg000 --workers 8

python scripts/export_gt_rgb_dataset.py \
  --source-root /path/to/datasets/gt_vehicle_nuscenes_full \
  --output-root /path/to/datasets/gt_vehicle_nuscenes_1280x704 \
  --workers 8
```

The hidden sibling `.OUTPUT_NAME.staging` is published only after validation.
To recover an interrupted export, use identical arguments plus `--resume`.
Source JSON hashes, selected scenes, geometry and JPEG quality must match.
Previously completed scene images are checksum-verified before reuse; incomplete
scene output is regenerated. A published output always refuses overwriting.

```bash
python scripts/export_gt_rgb_dataset.py \
  --output-root /path/to/datasets/gt_vehicle_nuscenes_1280x704 \
  --validate-only
```

`validation_receipt.json` verifies complete RGB decoding, dimensions, checksums,
sample chains, timestamps, camera/infos mirrors, unchanged camera extrinsics,
OCC/LiDAR copies, nuScenes-devkit loading and bounded 3D box projection geometry.
`gt_images.jsonl` records both source and exported image hashes. Source table
hashes, transform, real-GT flags and code hash are in `dataset_manifest.json`.
`--skip-devkit-check` is for dependency-light tests, not final server acceptance.

## Downstream Training

Use this directory as the new `data_root`; use its native 1280 x 704 intrinsics.
Rebuild model-specific infos/projection matrices from the new JSON, not indexes
that reference the original dataset. Disable a repeated source cover/crop step;
intentional model training augmentation can still run if it updates its camera
projection consistently. Resolution compatibility alone is not an executed
DiffusionDrive forward/backward or official benchmark validation. No training
job or model configuration is automatically changed by this exporter.
