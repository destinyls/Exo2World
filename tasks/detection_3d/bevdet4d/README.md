# BEVDet4D

Native two-frame BEVDet4D at [-0.5, 0] seconds, aligned before view transformation. Camera-major images and time-major calibration match its loader. Requires its own MMDetection3D fork and BEVPoolv2. No CBGS, EMA or BEVDepth4D substitution.

## Entry Points

- Native code: [model source](upstream/mmdet3d).
- Integration: `adapter(training=True/False)` and `model_config()` in [__init__.py](__init__.py).
- Source identity: [SOURCE_MANIFEST.json](SOURCE_MANIFEST.json), including local modifications.
- Dependencies: [requirements-reproduce.txt](requirements-reproduce.txt), in a new isolated environment.
- Data, training, resume and evaluation: [integration guide](../common/ADDITIONAL_MODELS.md).

```bash
python -m tasks.detection_3d.common.models --model bevdet4d --config
python -m tasks.detection_3d.common.models --model bevdet4d --verify-source
python -m tasks.detection_3d.common.models --model bevdet4d --check-environment
```

Use `--model bevdet4d` with `tasks.detection_3d.common.benchmark`. Formal runs
require a matching resumed eight-rank mixed-domain qualification. The guide
provides bounded smoke commands and data/initialization requirements.
Importing this module or inspecting a config does not start a job.

## Native Operator

Build BEVPoolv2 against the active Torch CUDA/HIP installation, in this model's
isolated environment. Keep the build directory outside the source tree:

```bash
MAX_JOBS=2 python -m tasks.detection_3d.bevdet4d.build_ops \
  --build-dir /path/to/isolated-cache/bev_pool_v2
```

The helper copies the compiled extension into the native package and records
Torch/HIP/CUDA versions and source/binary hashes in `build_receipt.json`.
HIP-generated sources stay in the build directory. The camera-only recipe does
not import the optional LiDAR DAL model when `spconv` is absent. Its BDA transform
is homogeneous 4x4, as required by the pinned native view transformer.

## Validation Boundary

This custom four-camera R50 integration passed isolated Lingchu HCU qualification
on 2026-10-18: real-model single-device forward/backward, eight-rank full-state
resume from update 2 to 4, and 16-sample sensor-only detection evaluation with
complete prediction merging. See the [tested environment and limits](../common/ADDITIONAL_MODELS.md#hcu-qualification-result).

This is a bounded functional smoke, not a convergence result, official nuScenes
reproduction or detector-accuracy benchmark. NVIDIA CUDA has not been tested in
this qualification. Formal training still requires matching run-specific
evidence and separate authorization. Existing experiments and original datasets
remain unchanged; keep model environments and plugin registries isolated.

