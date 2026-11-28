# BEVFormer v2

Two-frame BEVFormerV2 with GroupDETR and the DD3D perspective auxiliary head. Current cuboids provide projected targets, missing attributes are masked, and class-size priors follow the common class order. Shares existing BEVFormer source without duplication.

## Entry Points

- Native code: [model source](../bevformer/upstream/projects/mmdet3d_plugin).
- Integration: `adapter(training=True/False)` and `model_config()` in [__init__.py](__init__.py).
- Source identity: [SOURCE_MANIFEST.json](SOURCE_MANIFEST.json), including local modifications.
- Dependencies: [requirements-reproduce.txt](requirements-reproduce.txt), in a new isolated environment.
- Data, training, resume and evaluation: [integration guide](../common/ADDITIONAL_MODELS.md).

```bash
python -m tasks.detection_3d.common.models --model bevformer_v2 --config
python -m tasks.detection_3d.common.models --model bevformer_v2 --verify-source
python -m tasks.detection_3d.common.models --model bevformer_v2 --check-environment
```

Use `--model bevformer_v2` with `tasks.detection_3d.common.benchmark`. Formal runs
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

