# Common Four-Camera Planning Protocol

`gt_virtual_fourcam_v1` names the existing GT Vehicle / Virtual offline planning
split and metrics. It does not turn these models into official nuScenes or
closed-loop benchmarks. Historical experiments and their schedules stay frozen.

New runs may opt into `gt_virtual_fourcam_native_v2` for **1280 x 704 backbone
input**. See [image protocols](IMAGE_PROTOCOL.md) for all eight runtime builders,
identity geometry and separate recovery/qualification requirements.

## Data

| Index | Anchors | Role |
| --- | ---: | --- |
| `gt_train.pkl` | 10,368 | 128 GT training scenes |
| `virtual_train.pkl` | 43,011 | 531 source-matched Virtual training scenes |
| `mixed_train.pkl` | 53,379 | Exact union, no new split |
| `gt_val.pkl` | 340 | 20 held-out GT scenes; 220 complete-future anchors |
| `gt_test.pkl` | 578 | 34 held-out GT scenes; 374 complete-future anchors |

Prepare indexes using the existing `scripts/diffusiondrive_benchmark_data.py`,
or reuse its immutable output and `preparation_receipt.json`. Do not independently
resplit for each model. Raw datasets are unchanged. Recording-level exclusion
prevents different vehicles and Virtual variants of a held-out recording from
entering training. Unknown source lineage fails closed.

All five interleaved 2 Hz phases of the 10 Hz training recordings are retained;
each phase is a separate chronological stream. Validation/test use phase zero.
The common planning horizon is six 0.5-second displacements. Incomplete futures
are masked and excluded from planning metrics, not treated as stationary GT.

Camera order is `CAM_FRONT, CAM_RIGHT, CAM_LEFT, CAM_BACK`. Stored images are
1280 x 704. The historical v1 recipe produces four 3 x 256 x 704 tensors with
matching projection transforms; opt-in native v2 preserves four 3 x 704 x 1280
tensors without resize/crop. Native LiDAR +X forward becomes model +Y forward exactly once:
`model_x=-native_y; model_y=native_x`. Disk LiDAR points need the corresponding
pipeline rotation before depth supervision; already converted infos do not.

Run the same read-only check for any integrated model, in its environment:

```bash
PYTHONPATH=tasks/e2e python -m common.check --infos /absolute/frozen-infos \
  --config /absolute/new-model-config.py
```

Only load trusted prepared pickle files. This check validates receipt hashes,
camera order, temporal cadence, split membership, coordinate metadata and future
eligibility; it does not re-render images or certify their visual quality.

## Evaluation

All models use the pinned
`diffusiondrive/upstream/projects/mmdet3d_plugin/datasets/evaluation/planning/`
implementation, also copied into the independent SparseDrive and MomAD runtimes.
No model-specific metric formula is introduced here.

- Eight ranks, batch one, workers zero, scene-atomic chronological partitions.
- Complete per-rank index/token coverage, no duplication and ordered collection.
- Primary: L2 prefix means through 1/2/3 seconds, then their mean, in metres.
- Also report pointwise L2 and the pinned collision fields. The legacy
  `obj_col` field counts GT footprint collisions, not predicted center-point
  collisions; `obj_box_col` counts predicted footprint collisions excluding
  colliding GT trajectories. Preserve raw fields and label them accurately.
- Collision values are fractions; multiply by 100 for percentages. Differences
  between percentages are percentage points, not relative percentages.
- Select the lowest validation mean prefix-L2, breaking ties by earlier step.
  Test is run once after selection and never used for tuning.

`common/evaluate.py` is an opt-in entry for new runtimes. Native SparseDrive and
MomAD keep native inference randomness; DiffusionDrive uses its existing serial
noise-stream compatibility adapter. Do not inject diffusion noise into the other
planners. Use `E2E_MODEL`, `E2E_EVAL_AUDIT_DIR` and
`DD_PLANNING_METRICS_FILE` explicitly. Existing evaluation entrypoints remain
unchanged; old single-rank results must not be mixed with eight-rank results.

## What Is Not Equalized

The frozen split and evaluator are shared, not the model architecture. MomAD and
SparseDrive omit map supervision because vector maps are unavailable; historical
DiffusionDrive has its documented frozen map branch. Ego status is a zero
fallback, not measured CAN. Record these differences in a comparison.

Initialization, per-arm Stage1, budgets, candidate steps, seeds, optimizer,
sampling policy and operators must be declared separately. The present MomAD
qualification inherits exact GT:Virtual=1:1 chronological slots from the existing
E2E recipe; pooled counts do not imply proportional sampling. A future
proportional-mixture study requires an explicit paired experiment definition.
GPU qualification and a finite loss do not establish useful planning quality.
