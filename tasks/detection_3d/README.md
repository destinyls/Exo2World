# 3D Object Detection

This task predicts 3D bounding boxes and object classes from calibrated camera
sequences. [BEVFormer](bevformer/README.md) uses a four-camera temporal adapter;
[BEVDepth](bevdepth/README.md) uses explicit current-frame LiDAR depth supervision,
with a legacy single-frame path and a new temporal adapter. They have separate
model code and run directories.

## Detector Integrations

The same infos interface also supports [PolarFormer](polarformer/README.md),
[SparseBEV](sparsebev/README.md), [StreamPETR](streampetr/README.md),
[BEVDet4D](bevdet4d/README.md) and [BEVFormer v2](bevformer_v2/README.md).
Their native source, model-specific inputs and dependencies are separate siblings.
See the [additional-model guide](common/ADDITIONAL_MODELS.md) for temporal windows,
four-camera geometry, source verification, isolated environments and bounded
qualification commands. This source release includes CPU regression coverage;
historical accelerator results do not qualify a new environment automatically.
Run the documented bounded checks before a new formal campaign. No training job
is automatically started by installation or source export.

```bash
python -m tasks.detection_3d.common.models --model sparsebev --config
```

## Existing Models and Protocol

[BEVHeight++](bevheight_plus/README.md) and [BEVHeight](bevheight/README.md) are
separate new height-family integrations. They reuse common sampling/evaluation
but own their geometry, supervision, native runtime and stage transfer. Their
formal entrypoints require the qualified `mixed100k_v1` recipe (50K+50K for ++,
100K for Height), retaining their different optimizers, EMA and temporal paths; see the
[integration record](../../docs/bevheight-integration.md).

New Mixed experiments default to **GT:Virtual = 1:1** supervised anchor sampling
for registered detectors (`sampling_policy: balanced`). Dataset size does not change
this ratio. Dataset-proportional sampling remains an explicit experiment option;
existing runs retain their frozen policy. Model architectures, losses and temporal
recipes remain model-specific. See [sampling details](common/README.md#training-sampling).

`bevformer/upstream/` contains the model; `bevformer/mmdetection3d/` contains its
versioned dependency. Model-specific adapters and legacy experiment entrypoints
remain under their model directories. New shared-runner experiments use
`common/sampling.py` and `common/evaluation.py`; the former model-local import
paths only forward to those implementations.

The [GT/Virtual detection protocol](../../docs/bevformer-gt-virtual-benchmark.md)
defines recording-aware splits, temporal queues and validation selection by mAP.
Evaluate the selected models on common GT test with the documented nuScenes-devkit
adaptations. Missing attributes prevent mAAE/NDS reporting; these results are not
the official nuScenes leaderboard protocol. Detection and planning have different
sample eligibility and metrics, so their losses are not directly comparable.

Add future detection models as siblings of `bevformer/`. Keep the plugin namespace
isolated from DiffusionDrive, and keep data, weights and outputs outside source.
Existing experiment paths are not moved. See the [task index](../README.md).

## Code Boundaries

Share data and experiment utilities, not detector architectures or training rules.
There is intentionally no universal detector base class or mandatory identical
history window, loss, optimizer, precision or memory policy.

| Location | Responsibility |
| --- | --- |
| `common/schema.py`, `temporal.py`, `image_geometry.py` | Sensor/target contracts, causal lookup and image geometry |
| `common/sampling.py` | Reproducible domain sampling; default Mixed GT:Virtual = 1:1 |
| `common/evaluation.py`, `experiment.py` | Canonical-box metrics, prediction coverage and shared experiment rules |
| `common/benchmark.py`, `periodic_validation.py` | Current step-budget runner and validation-state protection |
| Model directories and `upstream/` | Native implementations, model-specific adapters and compatibility fixes |
| `common/model_runtime.py`, `upstream_runtime.py` | Explicit adapters/configuration for the five additional native detectors |
| `migrations/` | Opt-in, versioned historical checkpoint transitions with their original acceptance gates |
| `campaign.py`, `campaign_config.py` | Experiment launch configuration, separate from model computation |

Model-specific runtime branches remain deliberate: BEVDepth depth supervision,
BEVFormer history BEV, StreamPETR memory and SparseBEV sampling are not interchangeable.
Add a new model's adaptations locally and reuse shared utilities where their
contracts fit; extend a shared contract only for an actual reusable requirement.
Do not copy the sampler or evaluator into each new model directory.

Old `bevdepth.sampling` and `bevformer.evaluation` imports work within a complete
source checkout. Older flattened deployment bundles must continue using their
frozen source; do not upload individual compatibility wrappers into those bundles.
Historical repair imports remain aliases, not additional implementations.
Ordinary resume still requires matching source/protocol identity. This source
reorganization is not authorization to overwrite running snapshots or reuse their
qualification receipts; newly deployed source needs its own runtime qualification.

## Shared Temporal Infos

[`common/`](common/README.md) provides a model-independent, opt-in five-phase
2 Hz anchor index over the unchanged 10 Hz sensor data. Historical observations
and current-frame detection targets are stored/read separately. The BEVDepth and
BEVFormer `temporal_adapter.py` modules consume this interface, with their own
tensor geometry and model paths. The separate `common.benchmark` runner connects
cycle sampling, full-state resume, fixed-window evaluation and the 12k selection
gate. Legacy experiment loaders remain unchanged; the new runner requires a
matching resumed eight-rank qualification before formal training. See the common
README for preparation, API use and bounded qualification commands.

All seven models in the shared runner validate during training after every 2K
checkpoint. Completed validation is reused at final selection; test is reserved
for the final selected model. Already running frozen experiments instead use the
[independent live validator](../../docs/detection-independent-validation.md)
without replacing their source or restarting training.

### Original-Resolution 100K Runs

All seven detectors accept the opt-in flags
`--budget 100000 --image-input original` in the common runner. They keep the
stored 1280x704 pixels without resizing or cropping. Camera matrices, native
view-transformer geometry and auxiliary 2D targets use the same dimensions.
Use both flags for qualification, resume and formal training; the qualification
must match the full image recipe and budget. Existing runs retain their frozen
source and scaled input defaults. The paired experiment settings and paths are
documented in the [100K campaign plan](../../docs/detection-original-100k-campaign.md).
The independent SparseBEV, StreamPETR, PolarFormer and BEVDepth paired runs are
specified in the [four-model plan](../../docs/detection-original-four-100k-campaign.md).
Code support does not replace the matching eight-rank runtime qualification.

The [BEVDepth comparison](../../docs/bevdepth-gt-virtual-benchmark.md) reuses the
frozen source split and common GT evaluation, with independent operator and
throughput qualification. It is a custom four-camera recipe, not an assertion of
official six-camera reproduction or completed mAP results.
