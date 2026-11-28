# SparseBEV Degradation Diagnosis

This is an isolated diagnostic branch of the original-resolution 100K campaign,
not a replacement result or a new formal benchmark.

## Observed Problem

Both arms lost validation mAP between 2K and 4K while training loss increased.
At 2K, GT-only / GT+Virtual mAP was approximately 2.98% / 4.38%;
at 4K it was 0.12% / 0.42%. A finite training loss is not an acceptance criterion.

The user authorized pausing only SparseBEV after the next complete checkpoint
to reuse its two eight-HCU nodes. Checkpoint 18K, all earlier checkpoints,
optimizer state, per-rank RNG/coverage, logs and metrics are preserved.
Other model processes and frozen source snapshots must remain unchanged.

## Confirmed Implementation Defect

`sampling_4d` flattens features and locations in `(batch, time, group)` order,
but previously flattened pyramid scale weights in `(batch, group, time)` order.
For multiple frames and groups, the weights therefore multiply the wrong
feature group. The corrected permutation is `(0, 3, 2, 1, 4, 5)`.

The regression test uses distinguishable frame/group/level values and checks
both the sampled outputs and gradients. The old code fails the two multi-frame
cases and passes the one-frame control; the fix passes all three.
This establishes an operator defect, **not yet its contribution to validation
mAP degradation**.

An opt-in `checkpoint_frame_features` path enables gradients through all eight
frames with non-reentrant, per-frame activation recomputation. Its default is
off. A separate regression verifies output/gradient parity with direct
full-history computation and nonzero gradients for every frame, including
the actual NumPy-random GridMask augmentation. The mask is applied once before
per-frame recomputation, never resampled during backward.

The first real eight-rank probe passed for current-frame-only gradients in
both arms. Full-history recomputation initially failed because PyTorch's RNG
preservation does not restore NumPy RNG: replaying GridMask changed the saved
tensor structure. This is a failure of the newly introduced diagnostic path,
not the cause of the earlier formal-run degradation. Its logs and failed
attempt remain intact; the corrected attempt runs in `retry2/`.
In `retry2`, both arms passed the real eight-rank current-only and all-history
probes with exit code zero. Each rank confirmed exactly one nonzero frame
gradient in baseline and eight in history. The 400-update screens have started;
validation improvement has not yet been established.

## Controlled Experiments

Each arm forks its own complete checkpoint 2K, retaining optimizer moments,
RNG and sampling position. It does not fork the already degraded 18K checkpoint.

| Variant | Scale-weight layout | Image-feature gradients | LR multiplier |
| --- | --- | --- | --- |
| baseline | original | current frame | 1 |
| sampling | corrected | current frame | 1 |
| history | original | all 8 frames, recomputed | 1 |
| lr | original | current frame | 0.25 |

The history variant uses the native all-frame training path, including its
GridMask policy. The old current-only path puts historical feature extraction
in eval mode. Its effect therefore must not be attributed solely to gradients
without a further augmentation-controlled comparison.

The base LR is 2e-4 with the original parameter-group multipliers. The lowered-LR
arm uses 5e-5 with those same relative multipliers. All variants retain the
original 100K scheduler position; they do not restart cosine decay or warmup.

Fixed settings: seed 0, FP32, 8 ranks, global batch 8, original 1280x704 RGB,
five-phase 2Hz infos, same source split and sample order, and full 1,620-anchor
GT validation. Mixed remains 4 GT + 4 Virtual per update. No test-set selection.

1. Run one-update eight-rank gradient probes for current-only and full-history
   paths. Save all eight frame-gradient receipts.
2. Train each variant 400 updates, from step 2000 to 2400, then validate.
3. A candidate must improve both arms by at least 0.25 mAP percentage points
   over their respective short-run baselines. Choose the largest worst-arm gain.
4. Resume the candidate and baseline from their own full-state step 2400 to
   step 4000, covering the original degradation interval.
5. Require both arms to improve by at least 0.5 points and 25% relative to the
   replicated baseline, and to retain at least their own original 2K mAP.

These are predeclared engineering gates, not statistical significance tests.
Failure or an inconclusive result leaves the formal runs paused for analysis.
The suite does not activate a formal continuation itself. After acceptance,
the chosen configuration still requires a documented paired continuation and
eight-rank restore check before updating the active formal-run mapping.

## Screening Results: 2026-10-20

All entries below use step 2400 after 400 updates from the corresponding 2K
parent, the complete 1,620-anchor validation set and eight ranks. Completed
entries have successful exit receipts and collection receipts with no missing
or duplicate samples. Values are mAP percentages, not final test results.

| Variant | GT-only mAP | GT+Virtual mAP | Change vs baseline (percentage points) |
| --- | ---: | ---: | --- |
| baseline | 0.9494 | 4.2129 | reference |
| sampling | 0.9174 | 0.8886 | -0.0320 / -3.3244 |
| history | 4.9794 | 4.7674 | +4.0299 / +0.5545 |
| lr | 6.2931 | 5.2758 | +5.3437 / +1.0629 |

History passes the paired screening threshold. LR has the largest worst-arm
gain and was selected for step-4000 confirmation.
Sampling alignment is a confirmed implementation fix, but
switching the existing 2K weights to that layout did not improve short-run mAP.
The history result includes the training-mode/augmentation difference described
above; it does not isolate gradients alone.

## Step-4000 Confirmation

| Variant | GT-only mAP (%) | GT+Virtual mAP (%) |
| --- | ---: | ---: |
| baseline | 0.5186 | 0.2800 |
| lr x0.25 | 8.1134 | 6.6347 |
| Absolute gain (percentage points) | +7.5948 | +6.3546 |
| Original step-2000 reference | 2.9801 | 4.3799 |

Both arms pass all predeclared gates. Each 2400/4000 validation has 1620
samples, eight-rank complete coverage and successful command exit receipts.
The candidate retains the legacy sampling layout and current-only gradients.
This supports the low-LR intervention over the tested interval, not a claim
that every implementation issue or long-term degradation is resolved.

The new isolated formal revision is
`revisions/sparsebev_lr_v1/`. Its `acceptance.json` records the paired checks;
`common/sparsebev_repair.py` rejects changes to the parent checkpoint,
data/sampling protocol, scheduler, history policy or unrecorded model code.
The effective base LR is 5e-5; original parameter-group ratios and 100K cosine
position remain intact. Qualification uses a new eight-rank save-at-2/resume-to-4
run, not the accepted weights. Formal continuation will restore the accepted
4K model, optimizer, rank RNG and coverage into separate output directories.
It is a diagnostic-informed continuation, not a fresh unchanged experiment.

At the restoration preflight, node `.126` was occupied by an unrelated
eight-device encoding job. It was not interrupted. Qualification is assigned
to the available `.125`; paired formal launch must wait for both nodes to be
available. Old 18K runs and the other models remain unchanged.

## Execution and Evidence

Remote root:
`$EXPERIMENTS_ROOT/detection_original_four_100k_20261020/diagnosis_sparsebev_20261020`

- Nodes: `.125` GT-only and `.126` GT+Virtual.
- `code_legacy/` and `code_aligned/`: isolated source snapshots.
- `pause_<arm>.json`: authorized 18K checkpoint pause and preserved file sizes.
- `plan.json`, `worker_<arm>.json`, `status.json`: bounded suite state.
- `runs/<arm>/<variant>/`: manifests, full checkpoints, loss components and
  complete validation predictions/metrics.
- `runs/<arm>/probe_*/gradient_probe_rank_*.json`: actual eight-rank gradient checks.
- `logs/*.exit.json`: command exit results, separate from metric acceptance.
- `decision.json`: paired screening comparison.

The original root retains the pause receipts and first failed diagnostic.
Current suite state, source snapshots, runs and logs are under
`diagnosis_sparsebev_20261020/retry2/`. Do not resume the original failed manager.
The source/output of an existing attempt is never overwritten by a retry.

Source entry: `tasks/detection_3d/sparsebev/diagnose.py`.
Deployment scripts: `temp/sparsebev-diagnosis-20261020/`.
Local tests: `tests/test_sparsebev_sampling_alignment.py` and
`tests/test_sparsebev_empty_targets.py`.
