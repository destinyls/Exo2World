# GT and Virtual OCC Dataset Construction

This module connects Exo2World to the **existing, authorized V2X-Real
`dataset_build/` recipes**. It does not reimplement track fusion, geometry,
pose stabilization, voxelization or nuScenes export. GT Vehicle and Virtual Ego
are independent branches after static-map preparation; Virtual does not require
a previously exported GT dataset.

## Source and Access Boundary

The adapted V2X-Real snapshot has a root Academic Software License restricting
redistribution. Its implementation is **external**, not bundled or downloaded
by this module. Obtain the adapted snapshot directly from its owner with the
necessary authorization, including `dataset_build/`, `tools/occ_nuscenes/`,
`tools/vehicle_occ_*.py`, `tools/virtual_data_pipeline/` and the original OpenCOOD
dependencies. A generic upstream V2X-Real checkout does not contain these custom
recipes. The root Exo2World MIT license grants no rights to that external code,
raw recordings, semantic maps, calibration files or generated datasets.

[source_manifest.json](source_manifest.json) identifies the supported recipe
and helper files by SHA256, without distributing their contents. A mismatch
stops execution; do not disable the check to silently use a different algorithm.
Update the integration in a reviewed change when intentionally adopting a new
source snapshot. The manifest is not a complete OpenCOOD environment lock.

## Inputs and Environment

Required raw layout:

```text
RAW_ROOT/
  train/<recording>/{-1,-2,1,2}/<frame>.yaml, <frame>.bin, camera images
  val/<recording>/...
  test/<recording>/...
```

YAML files supply platform poses, object boxes/TrackID and real vehicle camera
calibration. Vehicle `1` / `2` provide the four camera templates. Preserve the
original World frame. The static map is referenced to the original `-1` LiDAR
pose, not a newly defined World origin. Inputs must be trusted and authorized.

The adapter needs Python 3.10-3.12 and **GNU Make**, with no third-party Python
dependency. For CPU dataset construction with an existing semantic map, create
a separate environment outside this checkout:

```bash
python3.12 -m venv /path/to/envs/occ-build
/path/to/envs/occ-build/bin/python -m pip install -r data_tools/occupancy/requirements.txt
/path/to/envs/occ-build/bin/python -m pip check
```

[requirements.txt](requirements.txt) includes NumPy, SciPy, YAML, image handling,
plotting and nuScenes-devkit. It is separate from all training environments.
Raw static-map extraction additionally uses the external OpenCOOD environment:
Torch, Open3D, Mayavi/VTK, its dataset loader and native dependencies. Use the
authorized source's `environment.yml` and setup instructions in a separate
environment for that step; do not upgrade an active model environment. The
legacy environment file alone is not a verified modern installation lock.

## Configure One Independent Build

Run from the Exo2World repository root. All paths must be absolute. The native
recipe requires a build directory on a data disk **outside the home directory**,
separate from raw data and both source trees. Use a new directory per recording,
GT vehicle, calibration choice or configuration version. A one-scene view keeps
all frames and platforms in that recording, not just an 81-frame crop.

```bash
export V2X_REAL_SOURCE=/path/to/authorized/V2X-Real
export RAW_ROOT=/data/raw/V2X-PnP
export STATIC_MAP=/data/maps/semantic_static.npy
export BUILD_ROOT=/data/occ-builds/recording001-v1
export OCC_PYTHON=/path/to/envs/occ-build/bin/python
export SCENE=recording001  # replace with an existing raw recording name

python -m data_tools.occupancy targets
python -m data_tools.occupancy check-source --source-root "$V2X_REAL_SOURCE"

occ() {
  python -m data_tools.occupancy "$@" \
    --source-root "$V2X_REAL_SOURCE" --raw-root "$RAW_ROOT" \
    --static-map "$STATIC_MAP" --build-root "$BUILD_ROOT" \
    --scene "$SCENE" --split train --agent 1 --frame 000052 \
    --python "$OCC_PYTHON" --workers 1
}
occ plan gt-export                 # native make -n, no build/data writes
occ run sample-input --execute     # create a scene symlink, not a data copy
```

Use the same arguments for every step in that build. Optional `--rig1` / `--rig2`
select real four-camera YAML templates. `--calibration` may reference an existing
compatible calibration for reuse; new `virtual-calibrate` output must remain
inside the build directory. Calibration estimation always uses the raw **train**
split, not the chosen one-scene view or held-out Val/Test. `--map-sha256` can bind
an owner-provided semantic-map checksum. Paths containing shell/Make expansion
characters are rejected; spaces are supported.

Every execution writes an input/source binding, per-step log and exit receipt
under `BUILD_ROOT/.occupancy-build/`. Only one step can run in a build directory
at a time. Existing unowned directories, changed bindings and replay of an
already attempted step are refused. Failure output is retained; choose a fresh
build for a corrected run rather than deleting old results. A stale lock after
an interrupted process requires manual confirmation that the process has exited.
There is no implicit full run, cleanup, overwrite or training command.

## 1. Static Map

With an authorized, already labeled semantic map:

```bash
occ run map-check --execute
occ run map-align --execute
```

`map-check` verifies finite XYZ, integer semantic labels including road class 11
and the optional hash, then writes `static_map/map_receipt.json`. `map-align`
writes a selected-frame LiDAR/map alignment image and summary. A checksum alone
does not establish geometric alignment; inspect this overlay before exporting.
Cross-recording reuse requires compatible original reference poses/registration.

To reconstruct geometry from raw infrastructure LiDAR, first use the prepared
OpenCOOD interpreter for a **separate geometry build**:

```bash
occ plan map-extract
occ run map-extract --execute
occ run map-merge --execute
```

The native extraction uses platforms `-1/-2`, removes expanded object boxes and
accumulates five-frame windows in the last frame's `-1` LiDAR frame. Native
merging produces `static_map/merged_points.npy` using 0.1 m voxel merging.
This is **unlabeled geometry**, not a semantic OCC map.

**The source does not provide a complete pointwise semantic labeling pipeline
or provenance for the released semantic map.** Obtain an authorized labeled map,
or label the geometry separately and record classes, reference calibration and
coverage. Do not rename unlabeled merged points or a cleaned older map as the
released semantic map. Start the GT/Virtual build with the accepted semantic map
and chosen interpreter; do not change an existing build's frozen inputs.

## 2. GT Vehicle Branch

After `sample-input` and accepting map alignment:

```bash
occ run gt-select --execute
occ run gt-export --execute
occ run gt-check --execute
```

| Step | Existing implementation | Main output |
| --- | --- | --- |
| Selection | `vehicle_occ_stage1_filter_sequences.py` | `gt_work/stage1_sequences/sequence_filter.json` |
| GT construction/export | `vehicle_occ_run_pipeline.py` and native stage 2 / streaming stage 3-4 | `gt_nuscenes/` |
| Readback/preview | `validate_vehicle_occ_nuscenes_devkit.py` | `validation/gt-check/validation_report.json` and images |

Selection uses a 50 x 50 m coverage window and continuous 81-frame segments.
Native GT construction aligns same-TrackID object points using available
`-1/-2/1/2` sources, excludes the ego vehicle, applies the existing occlusion
filter and generates hull-based OCC. Support spans the selected frames for the
vehicle within the recording. The export retains real four-camera RGB,
current-frame real ego LiDAR, ground-aligned poses and calibration. Native
temporary stage-3 objects may be removed after consumption; original recordings,
old results and retained stage-2 objects are not cleanup targets.

## 3. Virtual Ego Branch

After `sample-input` and accepting map alignment, run these native steps in order:

```bash
occ run virtual-calibrate --execute   # skip when reusing --calibration
occ run virtual-tracks --execute
occ run virtual-anchors --execute
occ run virtual-consensus --execute
occ run virtual-grade --execute
occ run virtual-refine --execute
occ run virtual-audit --execute
occ run virtual-qc --execute
occ run virtual-export --execute
occ run virtual-check --execute
```

The preserved chain is track extraction -> car-ego anchors -> sticky-source
pose consensus -> Gold/Silver evidence grading -> **2.6-R kinematic refinement**
-> quality comparison -> hash-bound QC gate -> ground alignment/full SE3 locking
for stationary segments -> dynamic accumulation -> OCC -> sensors/tables/export.
Do not substitute the separate 2.6-B/Select research routes into this recipe.

Anchor selection keeps 81-frame segments, excludes actual platform egos, requires
95% proximity within 20 m of a real vehicle or 30 m of infrastructure, checks map
coverage, and balances compatible template vehicles. Parent trajectory contexts
are retained in `virtual_pose/stage2_anchors/trajectory_contexts.jsonl`.
`virtual-export` consumes these contexts **and** the same run's
`stage2_6_pose_qc_gate/anchors.jsonl`. Dynamic object points are accumulated over
the parent trajectory before occlusion filtering, not limited to the short clip.

Outputs are `virtual_nuscenes/`, `virtual_logs/`, a batch summary and pose
validation evidence. Native export can remove its own successful `virtual_tmp`
intermediates after verification; failed intermediates are retained. A raw
recording can yield multiple accepted clips, or none. Do not infer a fixed
dataset count or successful completion merely from a zero process exit.

**Virtual cameras are placeholders at this stage.** Virtual LiDAR is transformed
multi-platform fusion, not a measured physical virtual sensor. These fields are
not real RGB or measured depth supervision. The generated-RGB workflow below is
required before using this branch as a camera-based downstream training dataset.

## Export Contract and Handoff

```text
gt_nuscenes/ or virtual_nuscenes/
  v1.0-trainval/             # nuScenes-style tables and split metadata
  samples/                  # real GT sensors OR explicitly virtual sensors
  gts/<scene>/<sample>/labels.npz
  gts/occ_meta.json
  gts_0.2/<scene>/<sample>/labels.npz
  gts_0.2/occ_meta.json
```

- Four cameras, 81 frames per accepted clip, 10 Hz / 100,000 us spacing. The
  Virtual export uses clip-local synthesized timestamps, not measured UTC times.
  Match recordings/frames through provenance, not timestamp equality alone.
- Preserve original image/template dimensions and corresponding intrinsics.
  The dataset builder does not resize RGB, rasterize image conditions or train
  a video model. The later image path renders 1920x1080 conditions, then applies
  the established 1280x704 resize/crop and intrinsic update at the proper stage.
- Native OCC is **0.1 m**, with 0.2 m emitted separately. Range is
  `[-64,-64,-6.0,64,64,6.8]`, XYZ shapes `1280x1280x128` / `640x640x64`.
  Read class mapping, free label, axes and range from each `occ_meta.json`; do not
  substitute a model adapter's 0.4 m targets or the 0.2 m directory for 0.1 m.
- Sparse observations and a default free label are not official measured
  visibility/free-space masks. No official nuScenes sensor package, vector-map
  labels, attributes or evaluation eligibility is implied by devkit readback.

For each new data build, check scene/sample counts, continuous frame links,
four-camera calibration, timestamps, both OCC resolutions and pose evidence.
`gt-check` / `virtual-check` use the existing devkit validator and render **sample
zero**, not every frame or both voxel resolutions. Inspect OCC/box projections
and stationary segments; the single sample preview is not full-dataset visual
acceptance. Preserve the native export summaries and data provenance alongside
the adapter's execution receipts.

The remaining stages already exist in Exo2World:

1. [Virtual OCC/Box conditions and generated RGB](../../docs/virtual-rgb-dataset-build.md).
2. [GT image conversion and matching intrinsics](../../README.md#prepare-the-data).
3. [Shared downstream splits/infos](../../docs/reproduction/data.md) for E2E,
   3D Detection and Occupancy. The 10 Hz raw records remain unchanged; five
   interleaved 2 Hz training streams are derived in infos, not by deleting frames.

This interface is for the existing **GT Vehicle / Virtual Ego** products. It
does not implement the separate proposed multi-observer cooperative-OCC product.

## Focused Tests and Evidence Scope

```bash
python -m pytest tests/test_occupancy_data_tools.py -q -p no:cacheprovider
OCC_SOURCE_ROOT="$V2X_REAL_SOURCE" \
  python -m pytest tests/test_occupancy_data_tools.py -q -p no:cacheprovider
```

Public CI checks the adapter with synthetic fixtures: read-only planning, source
identity, safe path/argument handling, isolated output, frozen settings, failure
receipts and no accidental replay. The opt-in external-source test previews all
native targets and checks GT/Virtual voxel/QC/trajectory handoffs without reading
or generating a real dataset. The external `tests/test_dataset_build_recipe.py`
also provides five existing CPU recipe regressions, including synthetic GT
selection and semantic-map validation; run it in the independent build environment.

These tests do not establish a fresh full-dataset build, visual quality or GPU
reproduction. Previously recorded static-pose/81-frame export evidence remains
historical; it is not relabeled as a new execution of this interface. Anonymous
end-to-end reproduction still requires authorized adapted source, raw inputs
and a valid labeled static map.
