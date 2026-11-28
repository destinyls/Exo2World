# Compatibility Model Entrypoints

The maintained source is organized by autonomous-driving task under
[tasks/](../tasks/README.md), not by model names at this level.

| Legacy directory | Canonical task-owned implementation |
| --- | --- |
| `VideoGeneration/` | [tasks/video_generation/occ_render](../tasks/video_generation/occ_render/README.md) |
| `DiffusionDrive/` | [tasks/e2e/diffusiondrive](../tasks/e2e/diffusiondrive/README.md) |
| `BEVFormer/` | [tasks/detection_3d/bevformer](../tasks/detection_3d/bevformer/README.md) |

These three directories are relative symlinks, not additional source copies.
Old commands continue to resolve the same files. Use `tasks/<task>/<model>/` for
new development; keep separate model environments and keep experiment outputs
outside source. Copy the whole source export with symlinks preserved, not an
alias alone. See [workspace layout](../docs/workspace-layout.md) and
[release preparation](../docs/model-modules.md).
