# Generated RGB nuScenes Export

This pipeline publishes four-camera Exo2World outputs as an additive nuScenes-style dataset. It never modifies the
source Virtual OCC dataset and refuses to overwrite an existing output directory.

## Contract

- Cameras: `CAM_FRONT`, `CAM_RIGHT`, `CAM_BACK`, `CAM_LEFT`.
- One manifest record represents one complete scene.
- Every camera video must decode to exactly 81 frames at 10 FPS.
- Every decoded frame must be `1280x704`; the exporter does not resize generated RGB.
- Frame `i` maps to sample `i` in the scene's `first_sample_token -> next` chain.
- Camera images are written as `samples/<CAMERA>/<sample_data_token>.jpg`.
- The exporter and production inference use the training cover-resize/center-crop calibration transform:
  native `1920x1080` -> `1280x720` -> crop 8 pixels from the top and bottom -> `1280x704`.
  Direct stretch-resize runs are incompatible with this calibration and must not be published through it.
- Original sample, pose, calibration, annotation, and chain tokens are retained. Instance annotation chains are
  rebuilt inside the exported subset.
- Publication is atomic. A failed run leaves a hidden staging directory with `FAILED.json`, but does not create the
  requested final output directory.

Generated RGB is conditioned on OCC and 3D boxes. It is appropriate for synthetic pretraining, domain adaptation,
and controlled ablations, but it is not an independent real-data evaluation set.

## Virtual OCC condition rendering

`prepare_condition_dataset.py` renders production semantic OCC conditions with the custom Gaussian extension. The
extension supports NVIDIA CUDA and the Lingchu Hygon DTK/HIP runtime; source `/opt/hyhal/env.sh` before building it on
HCU. Use the same production entrypoint for GT and Virtual inputs:

```bash
python occ_render/data_processing/prepare_condition_dataset.py \
  --mode single_frame \
  --dataset_path /path/to/virtual-nuscenes \
  --occ_base_path /path/to/virtual-nuscenes/gts \
  --final_output_name /path/to/conditions \
  --camera_names CAM_FRONT,CAM_RIGHT,CAM_BACK,CAM_LEFT \
  --width 1920 --height 1080 --fps 10 \
  --semantic_render_backend gaussian \
  --gaussian_scale 0.08 --gaussian_opacity 0.90 --alpha_threshold 0.15 \
  --max_points 0 --semantic_condition_color_order rgb
```

Camera intrinsics use each source `sample_data.width` and `sample_data.height`; missing or invalid dimensions
are rejected. The default `--condition_profile native` preserves 1920x1080 output. To match the historical
July 21 training preprocessing, use `--condition_profile training_1280 --width 1280 --height 704` instead.
This profile cover/crop-transforms the source intrinsics and rasterizes OCC and Box directly at 1280x704:
`fx, fy, cx *= 2/3`, `cy = cy * 2/3 - 8`. RGB alone is resized to 1280x720 and center-cropped. Conditions
are not first rendered at 1920x1080 and then resized. Metadata records `condition_profile=training_1280`
and `condition_rendering=target_intrinsics_direct`. This is an explicit production profile, not a diagnostic
override. Preserve source calibration and existing native results when comparing these paths.

Point-splat output is deterministic for fixed OCC input and
sampling parameters, but it is not training-compatible production input and is not a replacement for Gaussian OCC
rendering or Stage2 video diffusion.

Production entrypoints reject changes to the GT-regressed OCC filtering, voxel geometry, frame selection,
camera order, FPS, and Box Gaussian style. `--allow_approximate_semantic_render` explicitly opts out for diagnostics
only; it must not be used to label a Virtual condition as training-compatible. No static/dynamic fusion or
point thinning is applied. Virtual poses and annotations remain the source of geometry.

Identical configuration is not evidence of byte-identical historical MP4 pixels: lossy video encoding,
rasterizer/runtime differences, and render-then-resize versus target-resolution rasterization can differ.
Validate the same GT sample against existing training conditions before claiming equality. The saved
20260922 native-cover regression measured OCC class agreement 0.99417 and Box pooled foreground IoU 0.98279,
not exact equality. The preprocessing functions themselves are tested for pixel equality on identical input.

For a synchronized inspection of a training-profile Virtual scene:

```bash
python scripts/visualize_occ_box_conditions.py \
  --input-dir /path/to/conditions \
  --metadata /path/to/conditions/meta_single_frame_occ_box_prompt.json \
  --output /path/to/new-local-viewer
```

The viewer preserves frame order, checks all eight input videos, and places OCC, Box, and a translucent
Box/contour overlay side by side. The overlay is for visual verification only; it is not a merged model input
or a claim of exact semantic-mask agreement. Virtual placeholder RGB is not displayed as GT.

## Generation manifest

Use JSONL with an explicit scene identity and exactly four per-camera videos:

```json
{"scene_token":"...","scene_name":"scene-0001","videos":{"CAM_FRONT":"outputs/scene-0001/CAM_FRONT.mp4","CAM_RIGHT":"outputs/scene-0001/CAM_RIGHT.mp4","CAM_BACK":"outputs/scene-0001/CAM_BACK.mp4","CAM_LEFT":"outputs/scene-0001/CAM_LEFT.mp4"},"checkpoint":"checkpoint-12000","prompt":"A realistic driving scene.","seed":43,"num_inference_steps":50,"guidance_scale":6.0}
```

Relative video paths are resolved against the manifest directory. `scene_token` is preferred; when both token and
name are present, they must agree. Positional scene indices are intentionally unsupported because they can silently
publish generated frames against the wrong annotations.

## Pilot export

For the cleaned, unpacked 0.1 m source and native model JPGs, use the resumable
[Virtual RGB dataset builder](virtual-rgb-dataset-build.md). It retains both OCC
resolutions and rebuilds indexes. The legacy video/archive command below remains
available; its default output is RGB plus LiDAR, not a complete OCC/index copy.

For the compressed Virtual OCC delivery on Lingchu:

```bash
python occ_render/data_processing/export_generated_rgb_nuscenes.py \
  --source-root /path/to/datasets/virtual_vehicle_nuscenes_full \
  --metadata-archive /path/to/datasets/virtual_vehicle_nuscenes_full/v1.0-trainval.zip \
  --non-camera-archive /path/to/datasets/virtual_vehicle_nuscenes_full/samples/LIDAR_TOP.zip \
  --manifest /path/to/generated-scenes.jsonl \
  --output-root /path/to/datasets/virtual_vehicle_nuscenes_generated_rgb
```

The same command handles a subset or all scenes: the manifest controls the publication set. Start with 2-5 scenes,
run a downstream DataLoader smoke test, and only then use a full-scene manifest.

The output contains:

```text
<output-root>/
  v1.0-trainval/*.json
  samples/CAM_FRONT/*.jpg
  samples/CAM_RIGHT/*.jpg
  samples/CAM_BACK/*.jpg
  samples/CAM_LEFT/*.jpg
  samples/LIDAR_TOP/*
  generated_images.sha256
  generation_manifest.jsonl
  provenance.json
  validation_receipt.json
```

## Independent validation

```bash
python occ_render/data_processing/validate_generated_rgb_nuscenes.py \
  --dataset-root /path/to/exported-dataset \
  --receipt /path/to/exported-dataset/validation_receipt.recheck.json
```

Validation checks table token uniqueness, `prev/next` links, complete scene chains, four camera records per sample,
image decoding and dimensions, per-image SHA-256 readback, absence of `_virtual_blank`, referenced non-camera files,
split membership, and a nuScenes devkit load. Use `--allow-missing-non-camera-data` only for an explicitly RGB-only consumer, and use
`--skip-devkit-check` only in a minimal environment where `nuscenes-devkit` is unavailable.
