# StreamPETR

Temporal object memory over [-0.5, -0.1, 0] seconds. History receives no labels or gradients. The current frame receives 3D and projected 2D supervision. Memory resets before and after every anchor, including errors. Uses FP32 PETR attention without FlashAttention.

## Entry Points

- Native code: [model source](upstream/projects/mmdet3d_plugin).
- Integration: `adapter(training=True/False)` and `model_config()` in [__init__.py](__init__.py).
- Source identity: [SOURCE_MANIFEST.json](SOURCE_MANIFEST.json), including local modifications.
- Dependencies: [requirements-reproduce.txt](requirements-reproduce.txt), in a new isolated environment.
- Data, training, resume and evaluation: [integration guide](../common/ADDITIONAL_MODELS.md).

```bash
python -m tasks.detection_3d.common.models --model streampetr --config
python -m tasks.detection_3d.common.models --model streampetr --verify-source
python -m tasks.detection_3d.common.models --model streampetr --check-environment
```

Use `--model streampetr` with `tasks.detection_3d.common.benchmark`. Formal runs
require a matching resumed eight-rank mixed-domain qualification. The guide
provides bounded smoke commands and data/initialization requirements.
Importing this module or inspecting a config does not start a job.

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

