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

Raw 1920 x 1080 RGB is transformed to 1280 x 704 using cover-resize followed by
center crop. Camera intrinsics are scaled and shifted with the same transform.
Independent image resizing without intrinsic adjustment is invalid.

The canonical geometry helper lives in:

```text
occ_render/data_processing/refine_occ005/exo2world_geometry.py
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
pose, and calibration records. RGB and both conditions are written at the model
resolution in one directory.

### `refine_occ005`

This is an experimental multi-frame OCC accumulation route inherited from the
earlier six-view nuScenes workflow. It maintains static and track-level dynamic
fusion caches before rendering conditions. The route is not part of lightweight
CI and must be validated on a small scene before a full run. Its generated
metadata must still satisfy the camera contract of the target experiment.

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
