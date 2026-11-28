# Multi-Task Source Release

The multi-task source release is included in `main`. It packages VideoGeneration,
E2E driving, 3D detection and Occupancy integrations, separately from deployed
runtimes and private experiment artifacts. Start with the
[per-model reproduction index](reproduction/README.md) and [asset catalog](reproduction/assets.md).

```bash
git clone https://github.com/destinyls/Exo2World.git
cd Exo2World
```

## Source Coverage

| Task | Included integrations | Guide |
| --- | --- | --- |
| E2E | DiffusionDrive, SparseDrive-S, MomAD, SSR, LAW, BEV-Planner, GenAD map-free, GaussianAD map-free | [E2E](../tasks/e2e/README.md) |
| 3D Detection | BEVDepth, BEVFormer, BEVFormer v2, PolarFormer, SparseBEV, StreamPETR, BEVDet4D, BEVHeight, BEVHeight++ | [Detection](../tasks/detection_3d/README.md) |
| Occupancy | SurroundOcc, TPVFormer, STCOcc, FB-OCC, GaussianFormer, SparseOcc, OccFormer, PanoOcc, COTR, OPUS | [Occupancy](../tasks/occupancy_prediction/README.md) |

Shared preparation, temporal indexing, camera geometry, evaluation, full-state
recovery, dependencies and tests are included. `occ_render` and `occ_rasterizer`
remain relative links to the VideoGeneration source. Data, weights, logs, private
configs, caches and experiment outputs are excluded, including upstream demo data.

BEV-Planner/GaussianAD upstream snapshots are **not bundled** because their pinned
checkouts lack a clear root redistribution license. Their local adapters are
included. After reviewing upstream terms, acquire their exact revisions with:

```bash
python tasks/e2e/common/fetch_sources.py --model bev_planner --accept-upstream-terms
python tasks/e2e/common/fetch_sources.py --model gaussianad --accept-upstream-terms
```

See [E2E revisions](../tasks/e2e/sources.json). All ten Occupancy upstreams are
also acquired separately using [the fetcher](../tasks/occupancy_prediction/tools/fetch_sources.py)
and [pinned manifest](../tasks/occupancy_prediction/sources.json). Fetch only needed
models. [Component licenses](../THIRD_PARTY_NOTICES.md) retain their restrictions;
the root MIT license does not override non-commercial or GPL terms.

## Independent Environments

Create one environment per compatible model family. Do not mix plugin namespaces
or install a modern MMCV stack into an existing legacy environment.

| Family | Dependencies and instructions |
| --- | --- |
| VideoGeneration | [Pinned setup and assets](reproduction-quickstart.md) |
| DiffusionDrive / SparseDrive / MomAD | [DiffusionDrive requirements](../tasks/e2e/diffusiondrive/requirements-reproduce.txt), [MomAD extras](../tasks/e2e/momad/requirements-fourcam.txt), per-model runtime builders |
| SSR / LAW / BEV-Planner / GenAD | [Legacy extras](../tasks/e2e/common/requirements-legacy-extra.txt), per-model README and native operators |
| GaussianAD | [Modern extras](../tasks/e2e/gaussianad/requirements-modern-extra.txt), [operator/environment guide](../tasks/e2e/gaussianad/README.md) |
| Detection | Per-model `requirements-reproduce.txt`, [additional models](../tasks/detection_3d/common/ADDITIONAL_MODELS.md), [BEVDepth](../tasks/detection_3d/bevdepth/README.md) |
| Occupancy | [Common requirements](../tasks/occupancy_prediction/requirements-common.txt), [environment matrix](../tasks/occupancy_prediction/VALIDATION.md), [GaussianFormer HCU guide](../tasks/occupancy_prediction/gaussianformer/HCU.md) |

Extras files are not complete accelerator lockfiles. CUDA and HCU/DTK operators
must match Torch and the compiler. Historical qualification does not certify a
different hardware/software combination or a newly edited runtime.

## Data and Protocols

The [dataset guide](modelscope-datasets.md) describes acquisition. Private
ModelScope assets require separately granted access; no credentials or automatic
private downloads are included. Use model READMEs and the [asset guide](reproduction-quickstart.md)
for public pretrained initialization. Trained research weights and full optimizer/
scheduler/RNG recovery states are separate assets, not part of this branch.

- Preserve recording-aware train/validation/test splits and select only on validation.
- Detection/Occupancy use five interleaved 2 Hz phases over 10 Hz observations.
  Historical images are causal inputs; their labels are not input features.
- E2E has distinct infos, trajectory eligibility and metrics. Do not substitute
  detection infos or mix incompatible evaluation protocols.
- For E2E native images, explicitly choose `gt_virtual_fourcam_native_v2` when
  building a runtime. The historical default remains unchanged. Stored 1280 x 704
  RGB and camera intrinsics must match the selected protocol.
- Balanced and dataset-proportional Mixed sampling are separate explicit settings.
  This release does not change a sampler default, LR curve or training budget.
- GenAD/GaussianAD map-free variants are not unchanged original paper models.

## CPU Checks

In an independent Python 3.10-3.12 test environment:

```bash
python -m pip install -r requirements-test-model.txt
python scripts/check_open_source_readiness.py
make test PYTHON=python
make test-e2e PYTHON=python
make test-detection PYTHON=python
make test-occupancy PYTHON=python
make lint PYTHON=python
```

Missing native frameworks/accelerators can cause explicitly skipped tests; skips
are not reproduction success. Before formal training, run the model's bounded
native training, independent-process recovery and held-out evaluation in the new
environment. Source publication itself does not run these accelerator checks.

`VENDOR_SOURCE_MANIFEST.json` records base commits and included source hashes.
Snapshots include local adaptations and portable-path normalization, not pristine
upstream clones. The exporter builds a new directory without changing its source.
Historical report references marked local-only have no public artifact attached.
