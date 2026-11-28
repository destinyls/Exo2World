# Data and Weight Acquisition

[assets.json](assets.json) is the machine-readable index for all 27 downstream
integrations. It links model READMEs, initialization assets, datasets, and 22
existing E2E model-only packages. It contains **metadata, not private payloads or
credentials**. A listed private location does not grant access or certify that
the remote repository is currently available.

## Choose Assets Before Installing a Model

Run from a source checkout; these commands use only the Python standard library
and do not contact a server:

```bash
python scripts/reproduction/assets.py list --model diffusiondrive
python scripts/reproduction/assets.py show --asset resnet50_legacy
python scripts/reproduction/assets.py show --asset diffusiondrive-map-free_gt_virtual_best
```

| Access class | Meaning | Action |
| --- | --- | --- |
| `public` | Public initialization file, not a final experiment result | Explicit `fetch` below; retain receipt and upstream terms |
| `upstream_manual` | Architecture-specific initializer linked by the pinned upstream | Follow that model's initializer guide; no guessed or interchangeable fallback |
| `authorization_required` | Private dataset or experiment checkpoint | Obtain owner permission, authenticate locally, explicitly opt in |
| Model has no checkpoint entries | No trained checkpoint is listed for distribution | Train the documented recipe or ask its owner; do not invent a URL |

Public initializers include ImageNet R50/R101, LAW's Swin-Tiny, and upstream
SparseDrive Stage1. Some have no independently pinned full SHA256 in this index;
their receipt records the downloaded digest, **not publisher authenticity**.
Model-specific OCC initializers include FCOS3D, BEVDet stereo, FB-OCC depth and
nuImages R50. Read [Occupancy initialization](occupancy.md#initialization).
Do not substitute a task-trained detector for an ImageNet-only control.

```bash
python scripts/reproduction/assets.py fetch --asset resnet50_v1 \
  --output "$HOME/exo-assets/resnet50-v1"
python scripts/reproduction/assets.py verify --asset resnet50_v1 \
  --directory "$HOME/exo-assets/resnet50-v1"
```

Every fetch requires a **new absolute directory outside the source checkout**.
Failures retain partial files and a receipt; use a new directory for a retry.
The tool never deserializes a checkpoint, launches training, uploads anything,
changes repository visibility, or overwrites an existing output.

## Authorized Dataset Download and Restore

The source repository does not grant dataset redistribution rights. Request
access to the existing `xiaoyan/Exo2World` **dataset** repository from its owner.
Keep the repository private. Never put a Token in a script, command argument,
README, issue, or PR. The SDK's interactive login uses local credential storage.

Create a separate downloader environment, not a training environment:

```bash
python3.10 -m venv "$HOME/venvs/exo-assets"
"$HOME/venvs/exo-assets/bin/python" -m pip install -r requirements-dataset-release.txt
"$HOME/venvs/exo-assets/bin/modelscope-hub" login
```

| Dataset ID | Intended use | Important distinction |
| --- | --- | --- |
| `gt_vehicle_nuscenes_full_20260718` | Source GT and native conditions | 1920x1080 real RGB |
| `gt_vehicle_nuscenes_1280x704` | GT training and held-out evaluation | Transformed RGB and matching calibration |
| `virtual_vehicle_nuscenes_full_20260718` | Original source geometry | Placeholder RGB, not model training images |
| `virtual_vehicle_nuscenes_clean_no_pose_jitter_20261005` | Clean source geometry | Still placeholder RGB |
| `virtual_vehicle_nuscenes_rgb` | Mixed-domain downstream training | Generated 1280x704 RGB |

Download only the needed versions. Packages are large; retain space for both
archives and extracted files. Fetch verifies the presence of a complete marker;
**restore** checks each archive's size/SHA256 before extracting it, and refuses
unsafe paths and duplicate members. A downloaded package alone is not accepted
data. The complete two-dataset example is:

```bash
export ASSET_PY="$HOME/venvs/exo-assets/bin/python"
export DOWNLOADS="$HOME/exo-downloads"
export DATASETS="$HOME/exo-datasets"
for DATASET in gt_vehicle_nuscenes_1280x704 virtual_vehicle_nuscenes_rgb; do
  "$ASSET_PY" scripts/reproduction/assets.py fetch --asset "$DATASET" \
    --allow-private --output "$DOWNLOADS/$DATASET"
  "$ASSET_PY" scripts/modelscope_dataset_release.py restore \
    --package "$DOWNLOADS/$DATASET/snapshot/Dataset/$DATASET" \
    --output "$DATASETS/$DATASET"
done
```

Use `--revision OWNER_PROVIDED_COMMIT` for an immutable SDK revision when the
owner supplies one. `master` is only a mutable locator, not a frozen data version.
Keep completion/release manifests and restore receipts with the experiment.
If access is denied or a completion marker is absent, stop; no mirror or public
permission change is implied. Do not download all private repository contents.

Rebuild infos after moving datasets. Do not reuse another machine's absolute
paths. [Data preparation](data.md) distinguishes planning and detection/OCC
indices, split counts, camera order and label access.

## Trained Weights

The catalog reuses the existing 2026-11-17 package receipts: 16 validation-best
models across eight E2E families and six Stage1 parents for DiffusionDrive,
SparseDrive-S and MomAD. `ego` means GT-only; `mixed_proportional` means the
recorded dataset-proportional Mixed experiment, not a 1:1 checkpoint.

```bash
"$ASSET_PY" scripts/reproduction/assets.py fetch \
  --asset diffusiondrive-map-free_gt_virtual_best --allow-private \
  --output "$HOME/exo-weights/diffusiondrive-mixed-best"
"$ASSET_PY" scripts/reproduction/assets.py verify \
  --asset diffusiondrive-map-free_gt_virtual_best \
  --directory "$HOME/exo-weights/diffusiondrive-mixed-best"
```

Each package contains `model.pth`, `config.json`, `metrics.json`, `release.json`,
`README.md` and `SHA256SUMS`. The catalog validates the recorded hashes and sizes
of **every indexed file**, including any model-specific config files, without
reading tensors. Match the package's model variant,
image protocol, initialization, stage, sampler and split before evaluating.
Only load trusted pickle-based weights. Do not silently map a historical package
onto a changed runtime or use another model's checkpoint because shapes overlap.

These packages deliberately omit optimizer, scheduler, RNG and sampler state.
They support model evaluation or documented Stage1 transfer, **not full-state
resume**. Exact interrupted-training continuation requires an owner-provided
matching full-state bundle, which is not uploaded or fetched by this catalog.

No final Detection or Occupancy weights are listed in this publication. Their
entries say `not_listed_for_distribution`; model source support is not a claim
that a trained result is publicly downloadable. No private repository contents
were re-audited to expand this index. Component/data/weight licenses remain
separate; see [third-party notices](../../THIRD_PARTY_NOTICES.md).
