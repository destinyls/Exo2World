# Workspace Layout

## Source Ownership

Source is grouped by task, then implementation. The physical model roots are
`tasks/video_generation/occ_render/`, `tasks/e2e/diffusiondrive/` and
`tasks/detection_3d/bevformer/`. Each task and implementation has its own README.
The video task also owns the sibling `tasks/video_generation/occ_rasterizer/`;
it is not a fourth learned model. Start with the [task index](../tasks/README.md).

Shared dataset export, evaluation and coordination code remains in `scripts/`.
Repository tests live in `tests/`, model-side tests in
`tasks/video_generation/occ_render/tests/`, and public documentation in `docs/`.
Eight E2E integrations live under `tasks/e2e/`; nine detection integrations under
`tasks/detection_3d/`; ten occupancy adapters under `tasks/occupancy/`.
MomAD's adapted open-loop source is included, but historical reports, private
deployment snapshots and local aliases are not. The [release guide](multitask-release.md)
lists independently acquired upstream sources and environment boundaries.

## Compatibility

| Existing path | Single physical source |
| --- | --- |
| `occ_render/`, `models/VideoGeneration/` | `tasks/video_generation/occ_render/` |
| `occ_rasterizer/`, `tasks/video_generation/occ_render/occ_rasterizer/` | `tasks/video_generation/occ_rasterizer/` |
| `reproductions/diffusiondrive/`, `models/DiffusionDrive/` | `tasks/e2e/diffusiondrive/` |
| `reproductions/bevformer/`, `models/BEVFormer/` | `tasks/detection_3d/bevformer/` |
| `tasks/planning/` | `tasks/e2e/` |
| `tasks/occupancy_prediction/` | `tasks/occupancy/` |
| `reproductions/momad/{upstream,adapted,patches}/` (local only) | `tasks/e2e/momad/{upstream,adapted,patches}/` |

These are relative filesystem symlinks, not duplicated source trees. Existing
commands and imports continue to use the same files. Browse/edit through
`tasks/` for new development. Put a new model under its corresponding task; retain the
original paths and frozen source copies of existing deployed experiments.

This layout requires symlink support (native on Linux/macOS; configure Git and
developer permissions accordingly on Windows). Copy/export the repository root,
not an alias directory alone: a normal symlink-preserving copy of `occ_render/`
without its `tasks/` target is incomplete. For deployment use the checked source
export, preserving its relative symlinks. Do not resynchronize a reordered local
tree over a live experiment's frozen code.

## Local Artifacts

| Location | Contents | Public source export |
| --- | --- | --- |
| `outputs/` | Results, previews, dashboards, release candidates | Excluded |
| `output/` | Older local outputs | Excluded; paths retained |
| `temp/` | Private configs, transfer staging, backups, check logs | Excluded |
| `local/VideoGeneration/` | Historical launchers, audit script and source snapshots | Excluded |
| `.venv-release*/` | Local CPU check environments | Excluded |
| `plan/`, `.codex/`, `.agents/` | Local research/agent state | Excluded |

Existing `outputs/`, `output/`, `temp/` and environment directories are not
relocated: browser URLs, monitoring processes and previous experiment receipts
retain their paths. No datasets, checkpoints or accepted results are removed.
The historical `job_scripts`, `wan2.2_fun`, `temp_wan22_sync_files` and
`stage1_audit_videos.py` under VideoGeneration point into `local/VideoGeneration/`
for local compatibility only; those aliases and their targets are not published.

For new work, pass explicit dataset/weight/output paths. Do not write experiment
results into `tasks/` or commit runtime configuration. Use
`outputs/<task>/<experiment>/` for new local results, or an explicit external run
directory. Existing training/output defaults are not silently changed by this
reorganization; existing output directories are not moved to this new convention.

## Release Boundary

Use [the release exporter](model-modules.md#build-a-source-release). It includes
each canonical source once, flattens nested vendor Git checkouts, and recreates
only public aliases in `scripts/source_layout.py`. Their exact relative targets
are recorded and verified in `SOURCE_RELEASE_MANIFEST.json`. Arbitrary, broken
or external symlinks are not allowed. Component licenses are unchanged.
`make check` disables bytecode and lint caches so checking an exported tree does
not add generated files to the source manifest. For direct Python checks in a
candidate, set `PYTHONDONTWRITEBYTECODE=1` as well.

Previously exported candidates remain immutable snapshots of their older
layout; build to a **new** output directory after source changes. Neither
reorganization nor export authorizes commit, push, remote synchronization,
training restart or new evaluation.
