# Data Contract

## Dataset Root

The default preprocessing path expects a nuScenes-compatible dataset root:

```text
Exo2World-Dataset/
├── gts/                         # Per-sample occupancy volumes
├── samples/                     # Camera frames
├── v1.0-trainval/               # nuScenes-compatible tables
│   └── split.json               # Explicit train/val/test scene names
└── ...
```

Preprocessing uses official API records for calibration, ego pose, sample
ordering, and 3D boxes. A pre-generated `*_infos_*.pkl` is not required by the
production `single_frame` entrypoint.

## Camera Contract

The current Exo2World camera order is fixed:

```text
CAM_FRONT,CAM_RIGHT,CAM_BACK,CAM_LEFT
```

Every metadata row must declare that order through `camera_names`. The same
order is used for RGB, Semantic OCC, Box Gaussian, prompt expansion, batch
flattening, cross-view grouping, inference, and visualization.

## Image Geometry

The default `native` profile of the production `single_frame` renderer preserves
1920 x 1080 camera resolution for RGB, Semantic OCC, and Box Gaussian. Rendering at native size
uses the original camera intrinsics without scaling or cropping. Read source
dimensions from the camera records; do not assume the older nuScenes 1600 x 900
calibration size for these data.

The OCC2Video inference loader converts all condition streams only when
constructing model inputs. It uses one shared cover-resize and center-crop
transform: 1920 x 1080 becomes 1280 x 720, then 8 pixels are removed from both
the top and bottom to produce 1280 x 704. Semantic OCC, Box Gaussian, and RGB
comparison frames use the same transform. Normal inference rejects non-native
condition input; the explicit `--allow_non_native_condition_input` flag exists
for explicitly matched historical-training inputs and legacy diagnostics.

The explicit `training_1280` profile reproduces historical checkpoint inputs:
it transforms camera intrinsics by the same cover/crop operation, then renders
OCC/Box directly at 1280 x 704, while RGB uses cover-resize/crop. These prepared
conditions require `--allow_non_native_condition_input` and identity model
preprocessing. Gaussian rasterization and semantic argmax at target size are
not equivalent to resizing a native render; do not silently mix the profiles.
Any exported dataset camera intrinsics must reflect the same cover-resize and
center-crop transform.

The dataset and model-input geometry helpers live in:

```text
occ_render/data_processing/refine_occ005/exo2world_geometry.py
occ_render/videox_fun/utils/video_preprocess.py
```

## Occupancy Geometry

Defaults for the current 0.1 m dataset are:

```text
origin:     (-64.0, -64.0, -6.0)
resolution: (0.1, 0.1, 0.1)
frame:      ego
```

These values are part of the dataset version. Do not infer them from array
shape alone. Record `origin`, `resolution`, axis order, label mapping, and frame
in every preprocessing manifest.

## Output Layout

Each processed scene uses one scene index across all modalities:

```text
RGB_000000_CAM_FRONT.mp4
SEMANTIC_000000_CAM_FRONT.mp4
BOX_GAUSSIAN_NUSC_FRONTNESS_000000_CAM_FRONT.mp4
...
meta_single_frame_occ_box_prompt.json
```

Metadata rows use the following fields:

```json
{
  "type": "video",
  "text": "scene description",
  "scene_name": "scene-0001",
  "scene_token": "...",
  "split_mode": "train",
  "camera_names": ["CAM_FRONT", "CAM_RIGHT", "CAM_BACK", "CAM_LEFT"],
  "file_path_CAM_FRONT": "RGB_000000_CAM_FRONT.mp4",
  "control_file_path_CAM_FRONT": "SEMANTIC_000000_CAM_FRONT.mp4",
  "box_control_file_path_CAM_FRONT": "BOX_GAUSSIAN_NUSC_FRONTNESS_000000_CAM_FRONT.mp4"
}
```

Equivalent keys are required for every declared camera.

## Train, Validation, and Test

`split.json` is the source of truth. Training metadata may contain train and
validation scenes only. Test scenes are reserved for evaluation and must not be
merged into training metadata.

Store with each experiment:

- dataset root identifier or version;
- split file SHA-256;
- metadata SHA-256;
- number of scenes and samples;
- camera order;
- image and OCC geometry;
- condition-render parameters.

## Condition Modes

### `single_frame`

This is the production default. Each occupancy volume is rendered directly in
the synchronized camera frame. Box Gaussian is generated from official 3D box,
pose, and calibration records. RGB and both conditions follow the explicitly
declared `native` or `training_1280` profile. Other rendering/style deviations
require the `--allow_approximate_semantic_render` diagnostic flag.

### Virtual Exports

[`scripts/prepare_virtual_conditions.py`](../scripts/prepare_virtual_conditions.py)
selects scenes from packed or unpacked Virtual exports and reuses `single_frame`
with its frozen geometry/style settings. It preserves source poses, API tables,
calibration and ordered frame tokens, and verifies all 81 frames in each output.
Virtual placeholder RGB is tagged as not GT and must not be a reference input.
See [Virtual Conditions](virtual-conditions.md) for the persistent preparation,
read-only verification, inference and OCC/Box overlay workflow.

### `refine_occ005`

This is an experimental multi-frame OCC accumulation route inherited from the
earlier six-view nuScenes workflow. It maintains static and track-level dynamic
fusion caches before rendering conditions. The route is not part of lightweight
CI and must be validated on a small scene before a full run. Its generated
metadata must still satisfy the camera contract of the target experiment.

### Legacy Isolation

The `refine_occ005` package is deliberately retained, including its historical
settings. Invoke its own `launch_occ005_stage2_render.sh` explicitly when
reproducing that route; `prepare_condition_dataset.py` no longer exposes or
inherits those settings.

The original six-camera pickle processors, pre-resizing scripts, rasterizer
drivers, and Wan2.1 nuScenes driving examples have been removed from the active
tree. Current defaults use `CAM_FRONT,CAM_RIGHT,CAM_BACK,CAM_LEFT`. The production
index requires positive dimensions in every camera `sample_data` record; missing
dimensions are errors, not a guessed calibration. Existing videos with the wrong
resolution are rejected even with `skip_existing`.

The nuScenes-compatible tables, devkit API, generated-RGB exporter, and
`refine_occ005` are retained. Removing obsolete dataset assumptions does not
remove the current dataset schema, labels, or checkpoint compatibility. No
dataset, model weight, or previously generated result is deleted by this cleanup.

## Audit Requirements

Before training, `audit_condition_dataset.py` automatically confirms:

1. Every referenced file exists and is non-empty.
2. Videos decode and have at least the requested frame count.
3. All rows use one camera order.
4. RGB/OCC/Box resolutions and frame counts agree per view.
5. The split definitions are pairwise disjoint.
6. Every metadata `scene_name` belongs to an explicitly allowed split.

The audit also writes a first-frame RGB/OCC/Box grid. A human reviewer must
inspect that artifact to confirm geometric alignment; file and shape checks
cannot establish pixel-level alignment on their own. Record both the JSON audit
report and the reviewed grid with the experiment.
