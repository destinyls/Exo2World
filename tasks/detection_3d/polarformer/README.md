# PolarFormer

## Reproduce from a Fresh Checkout

Model key: `polarformer`. Initializer catalog key: `resnet50_v1`.

1. Create the model's isolated [environment](../../../docs/reproduction/environments.md); install its native operators and retain the resolved package versions.
2. Acquire authorized [GT/RGB Virtual data and the initializer](../../../docs/reproduction/assets.md), then generate the shared [infos and frozen splits](../../../docs/reproduction/data.md).
3. Set the following model selection, then follow the complete [installation-to-evaluation workflow](../../../docs/reproduction/detection.md). Follow the common detector qualification and formal commands.
4. Keep outputs outside the checkout. Accept recovery/evaluation receipts before launching a formal run; select on Val and report Test separately.

```bash
export MODEL=polarformer
python scripts/reproduction/assets.py list --model "$MODEL"
python scripts/reproduction/assets.py show --asset resnet50_v1
```

No trained checkpoint package is listed for distribution; train from the documented public initializer.

[Current verification scope](../../../docs/reproduction/validation.md) distinguishes CPU contracts, historical HCU evidence and new accelerator checks. The detailed sections below retain their original variant, schedule and resolution; do not mix historical recipes with the explicit native-image workflow above.


Single-frame polar BEV detector. Visibility uses calibrated camera depth rather than six fixed nuScenes camera names. The upstream R101/DCN recipe is explicitly adapted to R50.

## Entry Points

- Native code: [model source](upstream/projects/mmdet3d_plugin).
- Integration: `adapter(training=True/False)` and `model_config()` in [__init__.py](__init__.py).
- Source identity: [SOURCE_MANIFEST.json](SOURCE_MANIFEST.json), including local modifications.
- Dependencies: [requirements-reproduce.txt](requirements-reproduce.txt), in a new isolated environment.
- Data, training, resume and evaluation: [integration guide](../common/ADDITIONAL_MODELS.md).

```bash
python -m tasks.detection_3d.common.models --model polarformer --config
python -m tasks.detection_3d.common.models --model polarformer --verify-source
python -m tasks.detection_3d.common.models --model polarformer --check-environment
```

Use `--model polarformer` with `tasks.detection_3d.common.benchmark`. Formal runs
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

