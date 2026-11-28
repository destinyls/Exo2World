# Autonomous Driving Tasks

Source is organized by **task, then implementation**. Each implementation keeps
its own environment and entrypoints; this directory is not a shared Python package.

| Task | Implementation | Input and output | Guide |
| --- | --- | --- | --- |
| Video generation | `video_generation/occ_render/` | Semantic OCC, Box conditions and prompt to multi-view RGB | [Video generation](video_generation/README.md) |
| E2E driving | `e2e/diffusiondrive/` | Calibrated observations and ego context to future trajectories | [DiffusionDrive](e2e/diffusiondrive/README.md) |
| E2E driving | `e2e/sparsedrive/` | Map-free detection/tracking, then joint motion and ego planning | [SparseDrive](e2e/sparsedrive/README.md) |
| E2E driving | `e2e/momad/` | Four-camera map-free MomAD plus legacy nuScenes entrypoints | [MomAD](e2e/momad/README.md) |
| E2E driving | SSR, LAW, BEV-Planner, GenAD map-free, GaussianAD map-free | Model-specific native graphs with shared split/evaluation contracts | [E2E models](e2e/README.md) |
| 3D object detection | `detection_3d/` (nine model modules) | Calibrated camera sequences to 3D boxes and classes | [3D detection](detection_3d/README.md) |
| Occupancy prediction | `occupancy_prediction/` (ten model adapters) | Calibrated GT/Virtual RGB to semantic voxels | [Occupancy prediction](occupancy_prediction/README.md) |

The video task also owns `video_generation/occ_rasterizer/`, the Gaussian
condition renderer. `occ_render` is a physical source directory, not a missing
external repository. Add future implementations under their corresponding task;
do not create empty task directories before an implementation exists.

Cross-task dataset conversion, benchmark orchestration and repository tooling
remain in the root `scripts/`. Generated RGB datasets can supply planning and
detection training, but their evaluation protocols and metrics remain separate.
Do not combine the downstream `projects.mmdet3d_plugin` namespaces in one process.

Use the [E2E batch interface](e2e/README.md) for model discovery and explicit
per-environment job lists. `planning/` is now a compatibility link to `e2e/`.

New local results should use `outputs/<task>/<experiment>/`; private run configs
belong in `temp/` or an explicitly configured external directory. Existing result
paths and frozen experiments are unchanged. Datasets, weights and runtime caches
are not part of the source release.

Old root, `models/` and `reproductions/` entrypoints are compatibility links to
these same files. See [workspace layout](../docs/workspace-layout.md) for the
mapping and [release preparation](../docs/model-modules.md) for reproducibility
requirements and licensing boundaries.
