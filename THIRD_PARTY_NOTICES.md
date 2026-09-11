# Third-Party Notices

Exo2World combines original research code with code derived from upstream open
source projects. Component licenses remain in force.

## Source Components

| Component | Location | License file | Notes |
| --- | --- | --- | --- |
| GenieDrive-derived repository code | repository root | `LICENSE` | MIT |
| VideoX-Fun / Wan Fun-derived video stack | `occ_render/` | `occ_render/LICENSE` | Apache-2.0 |
| Differential Gaussian rasterization | `occ_rasterizer/diff-gaussian-rasterization/` | `occ_rasterizer/diff-gaussian-rasterization/LICENSE.md` | Separate upstream license |
| GLM headers | `occ_rasterizer/diff-gaussian-rasterization/third_party/glm/` | upstream files in that directory | Preserve bundled notices |

Do not remove upstream copyright, attribution, or license files when
redistributing a subset of this repository.

## Models and Datasets

The following are external dependencies and are not covered by the repository
MIT license:

- Wan2.2-Fun-5B-Control model files;
- nuScenes and any Exo2World dataset release;
- Occ3D or other occupancy annotations;
- downloaded checkpoints and generated derivative assets.

Users are responsible for obtaining these assets and complying with their
licenses, terms of use, and redistribution restrictions.
