# Compatibility Entrypoints and Independent Reproductions

| Module | Model source | Adaptation | Guide |
| --- | --- | --- | --- |
| DiffusionDrive | `../tasks/e2e/diffusiondrive/upstream/` | Shared `../scripts/*diffusiondrive*` utilities | [README](../tasks/e2e/diffusiondrive/README.md) |
| BEVFormer | `../tasks/detection_3d/bevformer/upstream/`, `../tasks/detection_3d/bevformer/mmdetection3d/` | `../tasks/detection_3d/bevformer/*.py` | [README](../tasks/detection_3d/bevformer/README.md) |

`diffusiondrive/` and `bevformer/` are relative symlinks to the canonical modules,
not extra copies. VideoGeneration is under [tasks/video_generation](../tasks/video_generation/README.md).
Existing command and experiment paths remain supported. MomAD sources now live
under `tasks/e2e/momad/`; its old source subdirectories are local aliases.
Historical deployment scripts, configs and reports stay here, outside release
scope. See the [E2E guide](../tasks/e2e/README.md) for all three planners.

Use separate environments and processes: both downstream models register a
`projects.mmdet3d_plugin` namespace, but the implementations are different.
Do not combine their `PYTHONPATH` entries in one process.

The downstream comparison uses common, recording-aware GT validation/test splits.
Generated RGB is training data, not evaluation ground truth. Planning and
detection use different eligible-sample rules, metrics and global batch sizes;
their losses and training steps are not directly interchangeable.

See [module and release guide](../docs/model-modules.md) before packaging code.
