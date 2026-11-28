# Virtual OCC Condition Pipeline

## Scope

`scripts/prepare_virtual_conditions.py` is the persistent archive/selection/
validation wrapper around the existing production Gaussian renderers. It is
independent of remote hostnames, temporary experiment scripts and checkpoint
paths. Run from the repository root after installing `occ_render` dependencies
and the accelerator-compatible rasterizer. The source export is never modified;
there is no automatic pose stabilization, model training or model inference.

The current supported export is the four-camera, 81-frame, 10 Hz Virtual
ego-frame OCC dataset with origin `(-64,-64,-6)`, 0.1 m voxels, `xyz` array axes,
and the existing 20-class `semantics` mapping. Do not substitute the 0.2 m archive
or another class/coordinate convention. Camera records retain original
1920 x 1080 dimensions. Each camera must share the frame's LIDAR_TOP ego pose
and timestamp. Non-empty prompts are required.

## Source Layout

```text
virtual_vehicle_nuscenes_full/
  gts.zip                        # gts/<scene_name>/<sample_token>/labels.npz
  v1.0-trainval.zip               # v1.0-trainval/*.json; includes split.json
  samples/_virtual_blank/1920x1080.png
```

Unpacked `gts/` and `v1.0-trainval/` are also supported, including mixed
packed/unpacked inputs. The API tables, not `*_infos_*.pkl`, define scene order,
pose, calibration and annotations. The source `samples/` files must exist;
Virtual placeholder images provide API-compatible dimensions and are not GT.
Only chosen OCC files and referenced camera files are copied/extracted. Full
API tables are preserved to keep official scene indices and annotations intact.

## Prepare and Verify

```bash
python scripts/prepare_virtual_conditions.py \
  --dataset-path /path/to/virtual_vehicle_nuscenes_full \
  --output-dir /path/to/new-condition-run \
  --eval-mode train \
  --scene-names scene-name-a scene-name-b \
  --condition-profile training_1280 \
  --rasterizer-path /path/to/occ_rasterizer \
  --dry-run
```

Remove `--dry-run` to execute. This flag checks source existence, metadata,
split membership, 81-frame sample chains, exact 10 Hz timestamps, source camera
dimensions, synchronized poses and finite pose values; it writes nothing and
does not import the GPU renderer. It does not prove that the accelerator or
rasterizer is operational. A separately tested immutable `occ_render` tree can
be supplied with `--render-source /path/to/snapshot/occ_render`.

Use exact `--scene-names` or a sorted `--scene-start N --num-scenes M` range,
not both. With neither selector, one scene is chosen. `train`/`trainval` use the
same train-plus-val ordering as the production API index; `val` and `test`
select only their explicit split. Input name order is preserved in `scene000`,
`scene001`, etc.; each manifest records the original renderer index and source
split. Unsafe archive/file paths, missing data and inconsistent records fail
before rendering.

```bash
python scripts/prepare_virtual_conditions.py \
  --output-dir /path/to/new-condition-run --validate-only
```

This re-decodes every completed output and compares video and metadata SHA256
with saved receipts. It is read-only and does not rerender. Source/code hashes
are recorded for provenance; `--validate-only` validates the rendered artifacts,
not the continued availability of the original source export.

## Two Explicit Render Profiles

| Profile | OCC/Box generation | Model loader |
| --- | --- | --- |
| `training_1280` (Virtual wrapper default) | Transform original intrinsics by 2/3 scaling and 8-pixel vertical crop; direct Gaussian rasterization at 1280 x 704 | Already model-sized; explicit `--allow_non_native_condition_input`; identity preprocessing |
| `native` (generic renderer default) | Original intrinsics; render at 1920 x 1080 | Cover-resize to 1280 x 720, crop 8 pixels top/bottom to 1280 x 704 |

The historical Stage 2 checkpoint-12000 examples use `training_1280`. Native
Gaussian rendering followed by image resizing is not pixel-equivalent to
direct target rasterization, so use the profile matching the checkpoint's
training lineage. Both paths preserve original calibration and ego pose;
profile-specific intrinsic transforms are computed during rendering.

Frozen OCC settings: Gaussian scale 0.08, opacity 0.90, alpha threshold 0.15,
full points (`max_points=0`), RGB semantic palette, ignored labels 0/17/255,
single-frame rendering and no mask/static-only restriction. Box uses the
production analytic `semantic_frontness_strong_light` configuration. The wrapper
does not expose approximate rendering or geometric/style overrides.

## Outputs and Failure Behavior

Each run owns a new directory with `source_subset/`, `condition_manifest.json`
and `sceneNNN/conditions/`. Each scene directory also contains `render.log` and
`condition_receipt.json`. Model-facing metadata is named
`meta_single_frame_occ_box_prompt.json`; it uses the existing `file_path_*`,
`control_file_path_*`, and `box_control_file_path_*` schema. The four cameras
are always ordered `CAM_FRONT,CAM_RIGHT,CAM_BACK,CAM_LEFT`.

The manifest captures selected scene/sample/pose tokens, trajectory statistics,
source metadata/selected-file hashes, core renderer hashes, the exact command,
profile, OCC geometry, prompt, visible-device environment and completion status.
Pose statistics are descriptive only: source poses and timestamps are unchanged.
`gt_rgb_available=false` and `rgb_role=api_compatibility_not_gt` explicitly
distinguish the placeholder RGB from model inputs and ground truth.

Completion requires exact source scene/camera/frame-token agreement and full
decode of all 12 videos per scene: 81 frames, selected profile dimensions and
10 fps. Failed jobs retain a `failed` manifest and logs. Existing directories,
including incomplete runs, are never silently reused or overwritten; retry
with a new output path. Source-side failures before run creation write nothing.

## Stage 2 Inference

For batch builds against an unpacked source, `prepare_virtual_conditions.py
--source-access read-only` avoids source subset copies and verifies source hashes
after rendering. Archive/copy remains the default. The end-to-end, native-frame
[dataset builder](virtual-rgb-dataset-build.md) uses this read-only mode.

For one prepared `training_1280` scene, use the existing predictor from
`occ_render/`:

```bash
cd occ_render
python examples/wan2.2_fun/predict_occ_side_adapter.py \
  --transformer_path /path/to/stage2/checkpoint-12000 \
  --base_model_path /path/to/Wan2.2-Fun-5B-Control \
  --config_path config/wan2.2/wan_civitai_5b.yaml \
  --condition_dir /path/to/new-condition-run/scene000/conditions \
  --box_condition_dir /path/to/new-condition-run/scene000/conditions \
  --meta_path /path/to/new-condition-run/scene000/conditions/meta_single_frame_occ_box_prompt.json \
  --sample_idx 0 \
  --condition_prefix SEMANTIC \
  --box_condition_prefix BOX_GAUSSIAN_NUSC_FRONTNESS \
  --num_camera_views 4 \
  --camera_names CAM_FRONT,CAM_RIGHT,CAM_BACK,CAM_LEFT \
  --video_length 81 --width 1280 --height 704 --fps 10 \
  --num_inference_steps 50 --guidance_scale 5.0 --shift 5.0 --seed 43 \
  --dtype bf16 --gpu_memory_mode model_cpu_offload --lora_path auto \
  --require_non_empty_prompt --allow_non_native_condition_input --skip_gt_compare \
  --save_path /path/to/new-virtual-inference
```

Omit `--allow_non_native_condition_input` for a `native` preparation. The two
conditions remain separate inputs. Do not supply Virtual placeholder RGB as
`ref_image_dir`; there is no real RGB GT for quality metrics. These commands
perform inference without retraining or modifying checkpoint weights.

## Local OCC/Box Inspection

Copy a completed scene's `conditions/` directory to the local machine, retaining
its metadata. From the repository root:

```bash
python scripts/visualize_occ_box_conditions.py \
  --input-dir /path/to/local/scene000/conditions \
  --metadata /path/to/local/scene000/conditions/meta_single_frame_occ_box_prompt.json \
  --output /path/to/new-local-viewer
```

This viewer supports `training_1280`, keeps frame indices synchronized across
all cameras, and provides separate OCC, Box and blended/outlined overlays.
Open the generated `index.html` locally. Overlays and browser-compatible copies
are visualization artifacts, never model conditions. Passing shape/hash checks
is engineering evidence; manual overlay review is still required for alignment,
and model-generated RGB is qualitative evidence rather than GT-backed quality.

## Explicit Stationary-Scene A/B

For a manually confirmed, wholly stationary 81-frame scene, create a separate
pose-locked dataset before running the same production renderers:

```bash
python scripts/stabilize_virtual_stationary.py \
  --dataset-path /path/to/virtual_export \
  --output-dir /path/to/new_stationary_run \
  --stationary-scene EXACT_SCENE_NAME
```

This optional tool requires NumPy and SciPy. It preserves the source export,
world annotations, calibration, sample tokens and timestamps. It selects an
existing central reference pose, locks selected API poses and inverse-regrids
each `uint8` semantic grid with nearest-neighbor sampling. The destination voxel
center is transformed through target ego -> world -> original ego, including
the half-voxel offset. Out-of-grid locations are free label 17. Dynamic objects
are transformed independently for every frame, not frozen. The generated API
poses also drive the existing official-camera Box renderer.

The output includes `dataset/`, `original_ego_pose.json` and a complete
`stabilization_manifest.json` with source/output hashes and per-frame transforms.
Existing outputs are rejected. Default pose bounds are 0.25 m and 5 degrees
from the reference; these are safety bounds, not proof that a vehicle stopped.
They are not an acceptable jitter tolerance. For a confirmed stationary scene,
all frame translations and orientations must be identical after correction.
Any pose variation, however small, fails this zero-variation requirement.
Moving objects must retain their motion; constant ego poses alone do not prove
that voxel geometry, rendered static backgrounds or generated RGB are stable.
This tool does not detect mixed stop/move intervals or blend their boundaries.
It cannot undo prior voxel quantization and is not source-geometry regeneration.

For read-only screening of all train/val/test sequences:

```bash
python scripts/audit_virtual_stationary.py \
  --dataset-path /path/to/virtual_export \
  --output-dir /path/to/new_inventory
```

The candidate envelope only selects scenes for review. Inside it, any difference
in translation or normalized quaternion marks a correction candidate; quaternion
sign changes alone are not motion. The report distinguishes exact constant poses,
correction candidates, scenes outside the envelope and invalid records. Since
the export has no authoritative stationary labels, candidates must be confirmed
before freezing real motion. Reports are versioned; schema 2 replaces the old
1 cm / 0.1 degree correction threshold without altering earlier reports.

Use the generated `dataset/` with `prepare_virtual_conditions.py`. Keep the
baseline condition profile, renderer, prompt, model snapshot, checkpoint and
inference settings unchanged for a controlled comparison. After generation:

```bash
python scripts/compare_virtual_stabilization.py \
  --before /path/to/original/scene000 \
  --after /path/to/stabilized/scene000 \
  --output-dir /path/to/new_comparison_viewer
```

The comparison verifies full 81-frame media, receipts and matching A/B settings,
then creates synchronized OCC, Box, overlay and generated-RGB comparison videos.
For actual corrected-pose verification, place the selected 81 corrected records
in `corrected_ego_pose.json` beside `original_ego_pose.json`, in matching token and
timestamp order. Without that file, the chart's zero line is labeled an unverified
reference and the report does not claim zero corrected motion. Pose verification
and stable rendered-background acceptance are separate requirements.
Its static-background change metric is a palette-decoded condition diagnostic
with a common dynamic exclusion mask, not a GT-backed video-quality score.
