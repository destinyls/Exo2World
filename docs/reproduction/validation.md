# Release Reproduction Status

This page distinguishes newly executed checks from historical experiment
evidence. It is not a claim that a clean clone reproduces every published score.

## Representative Models

| Task | Representative | New isolated CPU validation | New accelerator validation |
| --- | --- | --- | --- |
| E2E | DiffusionDrive map-free | Image/protocol/recovery contracts | Blocked by remote access; not executed |
| Detection | BEVFormer | Campaign/data/evaluation contracts | Blocked by remote access; not executed |
| Occupancy | SurroundOcc | Formal/distributed-recovery contracts | Blocked by remote access; not executed |

On 2026-11-28 a new Python3.12 environment was created outside the checkout and
installed from `requirements-test-model.txt` (Torch2.4.1, NumPy1.26.4).
`pip check` passed; 110 targeted CPU checks passed (25 new tests plus 85 existing
contracts), and maintained-entrypoint lint and repository readiness passed.
The targeted checks cover the new asset CLI, receipt-to-summary
conversion, independent-interpreter selection and existing representative task
contracts. Synthetic test receipts are test fixtures, not real accelerator
receipts. See the PR's CI for the exact tested commit and final test counts.

Remote accelerator access could not be established: one entry reset connections
and the alternative gateway could not authenticate to the compute node. Only
bounded read-only connection attempts were made. No running jobs, environments,
weights or datasets were changed. A usable reserved-device entry is required
to complete the new native forward/backward, independent recovery and evaluation
checks. CPU success is **not** a substitute. The PR remains draft while this
requested accelerator validation is outstanding.

## Checks to Resume When Access Is Available

Use the [isolated environment](environments.md) and the existing authorized data
without modifying them. Run only the three selected models:

1. DiffusionDrive: materialize the native two-stage runtime and run its bounded
   `qualify` path for both arms, as documented in [E2E](e2e.md). Do not run the
   formal `run` action. Preserve source/data identity, phase exits, full-state
   recovery and validation receipts.
2. BEVFormer: execute the original-resolution two-update smoke and independent
   resume-to-four pair in [Detection](detection.md); preserve its qualification
   and metric coverage. Do not remove `--smoke`.
3. SurroundOcc: execute the single-device check and separate eight-rank train
   and resume phases in [Occupancy](occupancy.md). Check native losses, gradients,
   nonempty checkpoints and all 16 evaluation anchors. Do not launch a campaign.

Record Python/framework/toolkit versions, model/data/checkpoint hashes, actual
input dimensions, update counts, loss/gradient finiteness, new-process restoration,
prediction counts and successful exits. Repeat only a failed or changed stage,
not unrelated historical qualifications. No full benchmark training is required
for this bounded reproduction exercise.

## OCC Dataset Tool Integration

The 2026-11-28 `data_tools/occupancy` addition was checked in a separate
Python3.12 CPU environment installed from its own `requirements.txt`.
`pip check` passed. Focused results: 26 adapter checks (including read-only
previews of all 18 authorized native targets), the five existing external
`dataset_build` recipe regressions, and 13 source-release boundary checks passed.
The recipe regressions include synthetic map validation and 81-frame GT
selection; they do not construct a new real GT/Virtual dataset. CI uses synthetic
adapter fixtures and skips the one opt-in external-source test when that
restricted source is absent.

The source is reused externally at the fingerprints in
[the source manifest](../../data_tools/occupancy/source_manifest.json).
No native algorithm was copied or changed, and no raw recordings, real output
datasets, model environments or remote jobs were modified. Raw static-map
geometry extraction in the legacy OpenCOOD environment was not rerun. Semantic
map labeling remains an external prerequisite, and Virtual camera placeholders
require the separate RGB generation workflow before camera-based training.
See [the build guide](../../data_tools/occupancy/README.md) for these boundaries.

## Remaining Limitations

- Private ModelScope datasets and 22 checkpoint packages require owner-granted
  access. This catalog does not grant it. Package hashes come from the retained
  2026-11-17 publication inventory; this update did not redownload private assets.
- Model-only E2E packages cannot resume optimizer/scheduler/RNG, and not all
  historical package formats have a standalone evaluator independent of their
  original run context. See [evaluation limits](e2e.md#4-evaluation-recovery-and-released-weights).
- Detection and Occupancy trained checkpoints are not indexed for distribution.
  Some third-party initializers are manual, upstream-license-controlled downloads.
- BEV-Planner/GaussianAD and all ten Occupancy upstream sources are separately
  fetched at pinned revisions. Upstream licenses continue to apply.
- Historical HCU success does not certify a new NVIDIA environment. Modern
  Gaussian operations need matching vendor/toolkit/spconv ABIs; no universal
  verified CUDA lockfile is claimed.
- The custom four-camera data, map-free variants, open-loop metrics and modified
  masks do not reproduce official six-camera, map-supervised, NDS, closed-loop,
  panoptic, flow or RayIoU results.

Historical records remain in [general reproducibility](../reproducibility.md),
[E2E qualification](../../tasks/e2e/common/FIVE_MODEL_STATUS.md) and
[Occupancy validation](../../tasks/occupancy_prediction/VALIDATION.md).
