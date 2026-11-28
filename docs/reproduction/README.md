# Reproduction Index

Start here for all **8 E2E, 9 3D Detection and 10 Occupancy** integrations. This
is a source-and-workflow release, not anonymous access to the custom datasets
or a claim that every accelerator environment has been reproduced independently.

1. [Acquire and verify assets](assets.md): public initializers, authorized datasets and 22 model-only E2E packages.
2. [Prepare canonical infos](data.md): shared splits, five 2 Hz phases and true 10 Hz history; source datasets are unchanged.
3. [Create isolated environments](environments.md): legacy versus modern stacks, native operations and vendor limits.
4. Choose a model below and follow its task's full installation-to-evaluation workflow.
5. Read [validation scope and remaining gaps](validation.md) before interpreting historical results as fresh verification.

No command below is executed by opening the README. Model training is opt-in;
CPU CI and the asset CLI never allocate remote devices or launch experiments.
Private datasets, weights, credentials, run logs and per-host configurations
are excluded from this source release. Exact reproducibility requires the
frozen protocol, source/asset revisions, random state and compatible hardware.

For raw recordings, [GT/Virtual OCC dataset construction](../../data_tools/occupancy/README.md)
provides a separate entrypoint before conditions/RGB and model infos. It calls
the authorized external V2X-Real recipes; restricted source and semantic-map
labeling are not supplied by this repository.

## E2E Planning

[Full workflow](e2e.md)

| Model | Source acquisition | Initializer key | Trained package access |
| --- | --- | --- | --- |
| [DiffusionDrive map-free](../../tasks/e2e/diffusiondrive/README.md) | Bundled adaptation | `resnet50_legacy` | Authorized only; model-only |
| [SparseDrive-S](../../tasks/e2e/sparsedrive/README.md) | Bundled adaptation | `resnet50_legacy` | Authorized only; model-only |
| [MomAD](../../tasks/e2e/momad/README.md) | Bundled adaptation | `resnet50_legacy` | Authorized only; model-only |
| [SSR](../../tasks/e2e/ssr/README.md) | Bundled adaptation | `resnet50_legacy` | Authorized only; model-only |
| [LAW](../../tasks/e2e/law/README.md) | Bundled adaptation | `swin_tiny_imagenet` | Authorized only; model-only |
| [BEV-Planner](../../tasks/e2e/bev_planner/README.md) | Separate pinned upstream | `resnet50_legacy` | Authorized only; model-only |
| [GenAD map-free](../../tasks/e2e/genad/README.md) | Bundled adaptation | `resnet50_legacy` | Authorized only; model-only |
| [GaussianAD map-free](../../tasks/e2e/gaussianad/README.md) | Separate pinned upstream | `resnet101_imagenet` | Authorized only; model-only |

## 3D Detection

[Full workflow](detection.md)

| Model | Source acquisition | Initializer key | Trained package access |
| --- | --- | --- | --- |
| [BEVFormer](../../tasks/detection_3d/bevformer/README.md) | Bundled adaptation | `resnet50_v1` | Not listed |
| [BEVDepth](../../tasks/detection_3d/bevdepth/README.md) | Bundled adaptation | `resnet50_v1` | Not listed |
| [BEVFormer v2](../../tasks/detection_3d/bevformer_v2/README.md) | Bundled adaptation | `resnet50_v1` | Not listed |
| [PolarFormer](../../tasks/detection_3d/polarformer/README.md) | Bundled adaptation | `resnet50_v1` | Not listed |
| [SparseBEV](../../tasks/detection_3d/sparsebev/README.md) | Bundled adaptation | `resnet50_v1` | Not listed |
| [StreamPETR](../../tasks/detection_3d/streampetr/README.md) | Bundled adaptation | `resnet50_v1` | Not listed |
| [BEVDet4D](../../tasks/detection_3d/bevdet4d/README.md) | Bundled adaptation | `resnet50_v1` | Not listed |
| [BEVHeight](../../tasks/detection_3d/bevheight/README.md) | Bundled adaptation | `resnet50_v1` | Not listed |
| [BEVHeight++](../../tasks/detection_3d/bevheight_plus/README.md) | Bundled adaptation | `resnet50_v1` | Not listed |

## Semantic Occupancy

[Full workflow](occupancy.md)

| Model | Source acquisition | Initializer key | Trained package access |
| --- | --- | --- | --- |
| [SurroundOcc](../../tasks/occupancy_prediction/surroundocc/README.md) | Separate pinned upstream | `fcos3d_r101` | Not listed |
| [TPVFormer](../../tasks/occupancy_prediction/tpvformer/README.md) | Separate pinned upstream | `fcos3d_r101` | Not listed |
| [STCOcc](../../tasks/occupancy_prediction/stcocc/README.md) | Separate pinned upstream | `bevdet_stereo_initializer` | Not listed |
| [FB-OCC](../../tasks/occupancy_prediction/fbocc/README.md) | Separate pinned upstream | `fbocc_depth_initializer` | Not listed |
| [GaussianFormer v1](../../tasks/occupancy_prediction/gaussianformer/README.md) | Separate pinned upstream | `fcos3d_r101` | Not listed |
| [SparseOcc](../../tasks/occupancy_prediction/sparseocc/README.md) | Separate pinned upstream | `nuimages_r50` | Not listed |
| [OccFormer](../../tasks/occupancy_prediction/occformer/README.md) | Separate pinned upstream | `resnet50_v1` | Not listed |
| [PanoOcc](../../tasks/occupancy_prediction/panoocc/README.md) | Separate pinned upstream | `fcos3d_r101` | Not listed |
| [COTR](../../tasks/occupancy_prediction/cotr/README.md) | Separate pinned upstream | `bevdet_stereo_initializer` | Not listed |
| [OPUS V1](../../tasks/occupancy_prediction/opus/README.md) | Separate pinned upstream | `nuimages_r50` | Not listed |

## VideoGeneration and Protocol Boundaries

VideoGeneration remains under [occ_render](../../tasks/video_generation/occ_render/README.md)
with its [existing reproduction quickstart](../reproduction-quickstart.md).
RGB generation from OCC is distinct from RGB-to-Occupancy prediction.
The original three-task smoke recipes remain useful but do not cover all 27
new integrations or prove their native-resolution formal accuracy.

Root MIT licensing does not replace [third-party terms](../../THIRD_PARTY_NOTICES.md).
BEV-Planner/GaussianAD source and Occupancy upstreams are separately acquired.
GenAD/GaussianAD map-free and DiffusionDrive map-free adaptations must be named
explicitly; their results are not the original map-supervised model's official scores.
