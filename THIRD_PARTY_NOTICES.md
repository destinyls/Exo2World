# Third-Party Notices

Exo2World combines original research code with code derived from upstream open
source projects. Component licenses remain in force.

## E2E Publication Additions

SparseDrive-S, SSR, LAW and GenAD retain their bundled `upstream/LICENSE` files.
MomAD's adapted open-loop tree retains the upstream MIT notice at
`tasks/e2e/momad/adapted/LICENSE` (base revision
`7d2247605364e1aba8d7ba4e99f57d01fc452f8c`). These are locally adapted snapshots;
source manifests distinguish base revisions from exported file contents.

BEV-Planner and GaussianAD upstream trees are not redistributed. The pinned
checkouts lack a clear root redistribution license and include separately
restricted code. Their local integration layers and exact acquisition revisions
are supplied; users must review upstream terms before downloading them. This
does not grant rights to their code, datasets, pretrained weights or operators.

## Source Components

| Component | Location | License file | Notes |
| --- | --- | --- | --- |
| GenieDrive-derived repository code | repository root | `LICENSE` | MIT |
| VideoX-Fun / Wan Fun-derived video stack | `occ_render/` | `occ_render/LICENSE` | Apache-2.0 |
| Differential Gaussian rasterization | `occ_rasterizer/diff-gaussian-rasterization/` | `occ_rasterizer/diff-gaussian-rasterization/LICENSE.md` | Separate upstream license |
| GLM headers | `occ_rasterizer/diff-gaussian-rasterization/third_party/glm/` | upstream files in that directory | Preserve bundled notices |
| DiffusionDrive / SparseDrive-derived planning stack | `reproductions/diffusiondrive/upstream/` | `reproductions/diffusiondrive/upstream/LICENSE` | MIT; adapted nuScenes snapshot, see `SOURCE_MANIFEST.json` and module README |
| BEVFormer | `reproductions/bevformer/upstream/` | `reproductions/bevformer/upstream/LICENSE` | Apache-2.0; local modifications documented in module README |
| MMDetection3D | `reproductions/bevformer/mmdetection3d/` | `reproductions/bevformer/mmdetection3d/LICENSE` | Apache-2.0; bundled third-party notices also apply |
| PolarFormer | `tasks/detection_3d/polarformer/upstream/` | `tasks/detection_3d/polarformer/upstream/LICENSE` | MIT; calibrated four-camera visibility patch included |
| BEVDepth | `tasks/detection_3d/bevdepth/upstream/` | `tasks/detection_3d/bevdepth/upstream/LICENSE.md` | MIT; existing depth-supervised baseline retained |
| SparseBEV | `tasks/detection_3d/sparsebev/upstream/` | `tasks/detection_3d/sparsebev/upstream/LICENSE` | MIT; dynamic camera-count patches included |
| StreamPETR | `tasks/detection_3d/streampetr/upstream/` | `tasks/detection_3d/streampetr/upstream/LICENSE` | Apache-2.0; optional FlashAttention import patch included |
| BEVDet4D / BEVDet MMDetection3D fork | `tasks/detection_3d/bevdet4d/upstream/` | `tasks/detection_3d/bevdet4d/upstream/LICENSE` | Apache-2.0; retain bundled operator notices |
| BEVFormer v2 / DD3D | shared `tasks/detection_3d/bevformer/upstream/` | `tasks/detection_3d/bevformer/upstream/LICENSE` | Shared upstream source; Detectron2 is installed separately under its own license |
| BEVHeight++ | `tasks/detection_3d/bevheight_plus/upstream/` | `tasks/detection_3d/bevheight_plus/upstream/LICENSE` | MIT; vehicle fork retains OpenMMLab component notices; local geometry/target adaptations documented |
| BEVHeight | `tasks/detection_3d/bevheight/upstream/` | `tasks/detection_3d/bevheight/upstream/LICENSE` | MIT; native pooling binding updated for modern Torch, mathematical kernel retained |

Do not remove upstream copyright, attribution, or license files when
redistributing a subset of this repository.

The Gaussian-Splatting-derived rasterizer license specifically limits use to
non-commercial research/evaluation. The root MIT license does not remove this
restriction. Do not describe the entire combined distribution as MIT-licensed
or commercially unrestricted. Review the actual component terms before release.

Source revisions, adaptation boundaries, and safe vendoring instructions are in
[the module release guide](docs/model-modules.md). No dataset, pretrained model,
or generated RGB redistribution rights are implied by these source notices.

## Models and Datasets

`data_tools/occupancy/` is a first-party interface to an **external** adapted
V2X-Real `dataset_build/` snapshot. That snapshot's root Academic Software
License restricts redistribution. No V2X-Real implementation, raw data, semantic
map or calibration is bundled or automatically acquired here. The source
manifest contains only relative filenames and hashes. Users must obtain the
adapted source and assets directly from their owner with appropriate
authorization; the Exo2World MIT license does not relicense them. See the
[OCC data construction guide](data_tools/occupancy/README.md).

The occupancy-prediction adapters fetch exact upstream revisions separately;
they do not relicense or vendor those repositories into the public task module.
See `tasks/occupancy_prediction/sources.json`. Preserve their license files when
packaging a private qualification. In particular, FB-BEV has NVIDIA research
license terms, and GaussianFormer's Gaussian aggregation includes separate
GRAPHDECO non-commercial research/evaluation terms. A working adapter does not
imply permission to redistribute its full dependency stack commercially.

The additional OccFormer, COTR and OPUS sources retain their upstream
license files. PanoOcc is GPL-3.0; its separate download/integration must not be
represented as covered only by this repository's MIT license. The four additional
adapters' scope and qualification boundaries are documented in
`tasks/occupancy_prediction/NEW_MODELS.md`.

Archived FlashOcc artifacts retain their upstream license files. FlashOcc is no
longer a maintained adapter; its removal does not change historical license terms.

GaussianFormer's optional HCU environment builds MMCV and
[HYGON-AI/spconv-das](https://github.com/HYGON-AI/spconv-das) from the commits in
`tasks/occupancy_prediction/gaussianformer/hcu-sources.json`. Both dependency
repositories carry Apache-2.0 licenses; retain their notices separately from
GaussianFormer's aggregation license. HCU support does not remove the latter's
non-commercial restrictions.

The following are external dependencies and are not covered by the repository
MIT license:

- Wan2.2-Fun-5B-Control model files;
- nuScenes and any Exo2World dataset release;
- Occ3D or other occupancy annotations;
- downloaded checkpoints and generated derivative assets.

Users are responsible for obtaining these assets and complying with their
licenses, terms of use, and redistribution restrictions.
