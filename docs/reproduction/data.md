# Prepare Shared Data Once

To construct GT/Virtual OCC from raw V2X recordings rather than use an exported
dataset, start with [OCC dataset construction](../../data_tools/occupancy/README.md).
It reuses an authorized external V2X-Real snapshot and requires a labeled static
map; raw Virtual exports contain placeholder cameras, not generated RGB. Finish
the linked RGB workflow before preparing the camera-based training indexes below.

First obtain and restore the authorized versions in [the asset guide](assets.md).
All commands run from the source root. Dataset directories remain read-only;
every generated infos directory must be new. Only trust owner-provided data and
pickle files. These are custom four-camera datasets, not official nuScenes.

```bash
export REPO="$PWD"
export DATASETS="$HOME/exo-datasets"
export WORK="$HOME/exo-reproduction"
export GT="$DATASETS/gt_vehicle_nuscenes_1280x704"
export VIRTUAL="$DATASETS/virtual_vehicle_nuscenes_rgb"
export E2E_INFOS="$WORK/infos/e2e"
export TEMPORAL_INFOS="$WORK/infos/temporal"
```

## Planning Infos and Frozen Recording Split

In an installed legacy model environment from [environments.md](environments.md):

```bash
python scripts/diffusiondrive_benchmark_data.py \
  --gt "$GT" --virtual "$VIRTUAL" --output "$E2E_INFOS"
PYTHONPATH=tasks/e2e python -m common.check --infos "$E2E_INFOS"
```

The converter creates `gt_train.pkl`, `virtual_train.pkl`, `mixed_train.pkl`,
`gt_val.pkl`, `gt_test.pkl`, `split_contract.json`, preparation and native
conversion receipts. It excludes held-out recording relatives, not merely
different scene IDs. Fit anchors only from the corresponding arm's training
index. Never fit them on Val/Test or re-split separately per model.

The frozen planning index has 10,368 GT / 43,011 Virtual training anchors,
340 GT Val and 578 GT Test predictions; planning metrics use only complete
futures (220/374 respectively). Training retains all five interleaved 2 Hz
phases from 10 Hz recordings; Val/Test use phase zero. A model may exclude
additional training anchors for its own valid future targets; record that count.

## Detection and Occupancy Infos

Use the **same accepted recording split**, but generate the separate all-phase
sensor/anchor/target interface. Do not feed planning pickle files to this reader:

```bash
python -m tasks.detection_3d.common.prepare \
  --gt "$GT" --virtual "$VIRTUAL" --frozen-infos "$E2E_INFOS" \
  --output "$TEMPORAL_INFOS"
```

This creates JSONL sensor observations, phase anchors, separate current-frame
targets, offsets and `manifest.json`. Expected counts: GT train 10,368, Virtual
train 43,011, GT Val 1,620, GT Test 2,754. Every 10 Hz frame is an anchor once
across five 2 Hz streams; intervening observations can supply causal history,
not historical annotation features. Source `is_key_frame` and original tables
are unchanged. Incomplete output without a completion manifest must not be used.

## Geometry and Required Modalities

- Stored RGB is 1280x704 with matching transformed intrinsics. Select the native
  image protocol explicitly; historical default model sizes remain unchanged.
- Planning/detection model-LiDAR is right +X, forward +Y. The converter applies
  `model_x=-native_y, model_y=native_x` once. Never rotate converted infos again.
- Planning/detection camera order is FRONT, RIGHT, LEFT, BACK. Occupancy adapters
  explicitly use FRONT, RIGHT, BACK, LEFT; do not reorder arrays by assumption.
- Occupancy requires `gts/<scene>/<sample>/labels.npz` and `gts/occ_meta.json`:
  native 0.1 m XYZ semantics, including free/unknown classes. RGB-only assets
  cannot replace these labels. Adapters convert to the documented 0.4 m target.
- BEVDepth and selected OCC families require real current-frame LiDAR for
  training-only depth supervision. GaussianAD also requires real same-phase
  future occupancy for Flow targets. Do not synthesize missing targets as zero.
- No vector maps, measured CAN, official visibility masks or attributes are
  invented. Map-free E2E, derived-validity OCC and custom detection metrics must
  retain their documented interpretation and missing-field limitations.

Keep preparation receipts, source/split hashes, asset receipts and the resolved
model config with each new experiment. Reuse the prepared indexes while their
source paths/content remain unchanged; no repeated full-image audit is required.
