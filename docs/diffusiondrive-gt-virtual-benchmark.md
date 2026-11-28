# DiffusionDrive GT / Virtual Benchmark

This is a four-camera **GT Vehicle offline planning** benchmark, not the official
nuScenes six-camera or closed-loop driving benchmark. The treatment is adding
label-conditioned Virtual RGB; higher performance is a hypothesis, not an outcome.

The user approved new formal budgets on 2026-10-11: GT-only 10,000,
GT+Virtual 40,000, and GT-only 40,000 optimizer steps. With subsequent explicit
authorization, the old jobs were stopped with all artifacts retained. The new
isolated experiment passed startup checks at 12:00 UTC+8; see "Approved formal
budgets" below. The original 6,000-step protocol and results remain historical.

## Frozen protocol

| Item | Both arms |
| --- | --- |
| Source RGB | 1280 x 704, FRONT / RIGHT / LEFT / BACK |
| Model image tensor | 4 x 3 x 256 x 704, identical image augmentation |
| Initialization | Same existing `sparsedrive_stage1.pth`, never prior GT-trained Stage-2 |
| Seeds | 0, 1, 2; paired across arms |
| Compute | 6000 optimizer iterations, 8 HCU, batch 6 per device (global 48) |
| Optimization | AdamW 3e-4, weight decay 0.001, backbone LR multiplier 0.1 |
| Schedule | 500-step linear warmup, cosine; identical FP16 and gradient clipping |
| Temporal data | All five interleaved 2 Hz training phases; no cross-scene futures |
| Validation / test | Identical GT phase-0 anchors, with incomplete futures masked |
| Checkpoints | Full model / optimizer / scheduler / RNG / sampler every 500 steps |
| Selection | Lowest common GT validation mean prefix-L2, ties choose earlier step |
| Test | Selected checkpoint only, once per arm / seed; never select on test |

Arm A samples only GT train. Arm B uses exactly 24 GT + 24 Virtual anchors per
global batch, preserving time order in each temporal slot. This is an equal-compute
comparison, not equal GT exposure: B sees half as many GT anchors. It tests the
practical value of replacing half the training draws with additional synthetic
data. It does not by itself identify a pure data-volume effect. No unofficial
historical score is substituted for the new GT baseline.

The parallel-execution protocol assigns A to `DD_NODE_GT` and B
to `DD_NODE_MIXED`, with 8 HCU per arm and seeds 0, 1, 2 in order within each arm.
Both use the exact same container image, shared source and frozen configs. The
supervisor stops on a real failure; it does not silently repeat failed runs.

## Data and coordinate gates

- Real GT uses `gt_vehicle_nuscenes_1280x704`.
- Synthetic RGB uses `virtual_vehicle_nuscenes_rgb`.
- Split by original recording timestamp (`YYYY-MM-DD-HH-MM-SS`), not just full
  subclip names, across both GT vehicles and all virtual variants. The original
  GT train split shares five recording timestamps with validation/test; purge
  those GT train clips and their Virtual counterparts from both training arms.
  Only Virtual train variants whose original recording belongs to GT train enter B.
  Unknown lineage fails closed. GT validation/test recordings remain unchanged.
- Native LiDAR forward +X is mapped to model forward +Y:
  `model_x = -native_y; model_y = native_x`. Apply this to points (before depth
  supervision), boxes/yaws, velocities, future trajectories and camera extrinsics.
  Update model-LiDAR-to-ego rotation consistently; intrinsics are not scaled twice.
- Compute right/left/straight commands only after the basis change. Preserve
  future masks; projected camera geometry and global pose must be invariant.
- Original datasets and old experiment code remain read-only. Write derivative
  model infos and new run artifacts to an isolated benchmark directory.
- No HD vector map or measured CAN bus is present. Keep the existing frozen map
  branch and zero ego-status fallback identical in both arms and disclose this.
- Generator training-data provenance remains a separate limitation: input split
  exclusion does not independently establish that Exo2World never saw held-out
  recordings. Do not call this a fully external generalization benchmark without
  that provenance evidence.

## Metrics and interpretation

Primary: L2 in metres, prefix means through 1/2/3 seconds and their mean, matching
the installed evaluator. Also retain pointwise L2 at 1/2/3 seconds, point collision
and footprint collision fractions (percent only in presentation), prediction and
eligible-sample counts. Compare each paired seed, absolute change, relative change,
and mean +/- sample standard deviation across seeds. If only one seed has finished,
label its result preliminary. Lower is better; do not assume synthetic data helps.

Do not combine different coordinate adapters, initialization weights, test subsets,
missing-future rules or checkpoint-selection policies in a comparison. A finite
startup loss is an execution check, not a benchmark result. Offline collision and
trajectory error do not establish closed-loop safety or real driving quality.

## Execution and evidence

The 2026-10-11 reference run used the GT role's node and an isolated container.
Its experiment directory is represented here by:

```text
$DD_REFERENCE
```

The safe derivative indices contain 128 GT training scenes (10,368 anchors) and
531 Virtual training scenes (43,011 anchors). Common GT validation/test contain
20/34 scenes, 340/578 phase-0 anchors, and 220/374 complete 3-second futures.
The earlier v1 preparation was stopped before training when recording-level
overlap was found. Source datasets were not modified.

The old initialization asset directory was empty. Identical public Stage-1 and
ResNet weights were restored under this run's `assets/`, verified against both
historical SHA256 values, without modifying the prior experiment. The failed
configuration attempt is retained in `attempts/configure_missing_initializers/`.

`scripts/run_diffusiondrive_benchmark.py` coordinates preparation, runtime
preflight, paired training, validation-only checkpoint selection and held-out
test evaluation. It holds an exclusive lock and stops on failure rather than
silently retrying. Do not launch another coordinator for the same directory.

- `protocol.json`: frozen configuration, code hashes, seeds and comparison rules.
- `infos/split_contract.json`: source lineage and purged recording groups.
- `infos/preparation_receipt.json`: counts and coordinate invariance checks.
- `assets/restoration_receipt.json`: initialization identity evidence.
- `preflight.json`: GT/Virtual finite forward/backward and sampler checks.
- `status.json` and `logs/`: current stage and per-command exit receipts.
- `runs/<arm>_seed<n>/full_iter_*/`: full-state training checkpoints.
- `evaluation/<arm>_seed<n>/selection.json`: validation-only model selection.
- `comparison.json` and `COMPARISON.md`: final paired results, written only after
  all six selected checkpoints have passed the common test-set checks.

Local evidence snapshots are under `outputs/diffusiondrive-benchmark/20261011/`;
they are not live progress indicators. An initial successful backward pass or
training iteration does not establish a completed benchmark or Virtual benefit.

### Parallel scheduling amendment

`parallel_assignment.json` binds the unchanged protocol/config hashes to the
two-node schedule and the new arm coordinator hash. Per-arm status lives in
`parallel/status_gt_only.json` and `parallel/status_gt_virtual.json`; combined
status is `parallel_status.json`. Arm command logs are prefixed `parallel_`.

The original coordinator retains ownership of GT-only seed 0 through training,
validation selection and test. A delegation guard reserves its next mixed-arm
phase, so its existing fail-closed log check prevents duplicate mixed training.
At that boundary the GT-only arm coordinator requires the exact expected guard
stop, successful train/test exit receipts and valid held-out metrics before
adopting seed 0 and starting seeds 1 and 2. It records the legacy status in
`parallel/legacy_handoff.json`. An unrelated legacy failure blocks this handoff.
The guard remains as evidence that the old serial coordinator is retired.

GT+Virtual starts immediately on the second node and owns all three mixed seeds.
Both arm coordinators use separate locks and output phases; final comparison
requires valid common-test metrics from all six runs. No active GT training is
killed or resumed for this scheduling change. Node assignment affects wall time,
not the specified model, batch, optimizer iteration or checkpoint-selection rules.

### Read-only evaluation directory repair

Both launchers mount a dedicated writable
`runtime/<container-name>/dist_test/` at `/workspace/code/.dist_test`. The
distributed result collector creates and removes temporary subdirectories there;
the rest of `/workspace` stays read-only. This mount applies to every validation
checkpoint and the final test, including subsequent seeds.

After the seed-0 training runs completed, their first validation attempt failed
while collecting predictions because this directory was read-only. Recovery
archives only those diagnosed failed phase logs/receipts and exited containers,
retains successful training receipts, and recreates the coordinators with the
corrected mounts. Successful phases are skipped by the existing coordinator.
The runtime repair receipt records the launcher hashes and the original frozen
protocol and scheduling-assignment hashes; neither the training code nor the
selection protocol changes.

At 2026-10-11 09:19 UTC+8, both previously failing step-500 validation phases
exited successfully with 340 predictions, 220 eligible complete futures and
finite planning metrics. Both coordinators advanced to step-1000 validation.
Evidence is in `parallel/runtime_repair.json` and
`parallel/eval_repair_validation.json`, also copied into the local evidence
directory. These receipts validate the repair, not final checkpoint selection
or the three-seed comparison.

### Same-checkpoint eight-card evaluation

The optional `run_diffusiondrive_eval8_benchmark.py` entrypoint delegates training
to the unchanged, hash-verified arm runner, but launches each new validation/test
checkpoint with eight ranks. This is not eight independent checkpoint jobs.
Frozen model configs, weights, seeds, data, training budgets and selection rules
remain unchanged. On 2026-10-11 the user explicitly approved uniform eight-rank
evaluation and re-evaluation of both seed-0 checkpoint sweeps. Existing successful
training receipts are retained; seed 0 cannot be retrained by this entrypoint.
Historical single-rank evaluations stay under `evaluation/` and are not reused
for new selection or comparison. All amended results live under `eval8/evaluation/`.

`diffusiondrive_distributed_eval.py` wraps the installed evaluation entrypoint:

- Check the actual sampler shards cover all dataset indices exactly once and in
  order, never split a scene across ranks, and do not break a live temporal span.
- Keep batch size one, workers zero and the installed chronological sampler.
- Advance each rank's planning-noise stream past the samples before its shard.
  The audited model makes exactly one `(1,6,6,2)` noise draw per sample; changes to
  this contract stop evaluation. Simply repeating the same seed on eight ranks
  would not reproduce the original sample-to-noise assignment.
- Verify each shard's prediction count and the final ordered merge, retaining
  per-rank indices, scene/sample tokens, noise offsets and RNG-state digests in
  `rank_audit/`. The original CPU collector uses the writable `.dist_test` mount.

Before activation, `DD_EVAL8_QUALIFY=1 bash
scripts/launch_diffusiondrive_benchmark_arm.sh <arm>` evaluates the existing
seed-0 step-500 checkpoint on eight ranks into the isolated
`parallel/eval8_qualification/<arm>/` directory. The execution check requires
eight completed ranks, exact scene-atomic ordered coverage and identical
sample/eligible counts. A separate numerical parity check uses absolute tolerance
`1e-5`. The observed step-500 runs passed execution (340 predictions, 220 eligible)
but failed single/eight-rank parity: GT-only L2 was 1.36634462 versus 1.42332673 m;
mixed L2 was 1.74417237 versus 1.73235672 m. Preserving the noise assignment does
not guarantee identical numerical or temporal-cache behavior. No model cache
reset or weight change is introduced, and the failed parity is not relabeled as
success. Single-rank and eight-rank metrics must not be mixed.

After explicit user approval, run `scripts/activate_diffusiondrive_eval8.py
--root <host-run-root> --confirm-uniform-eight-rank` only at the planned stopped
boundary. It checks both successful executions, preserves the failed parity
reports and binds extra code, execution receipts, original protocol and assignment
hashes in `parallel/evaluation_execution.json`. Already completed eight-rank
step-500 results are copied with adoption receipts; historical single-rank results
are untouched. Both seed-0 sweeps are reselected using all 12 eight-rank validation
checkpoints, followed by the selected checkpoint's held-out test. Later seeds use
the same eight-rank protocol.

Next-training guards let previous coordinators stop naturally. Activation archives
these guards and boundary statuses; retain exited containers and full-state
checkpoints. The launcher selects the amended runner only with the supplementary
receipt, and the runner verifies it before execution. Original frozen Python
sources are not overwritten. `active_evaluation.json` identifies the new result
namespace; a final three-seed comparison records evaluation world size and the
amendment hash. Completion of one sweep is not a completed three-seed comparison.

At 2026-10-11 10:16 UTC+8, activation completed and both new arm coordinators
started on their assigned nodes, with old exited containers retained under the
`-single-eval-archived-20261011` suffix. The first newly executed phase is seed-0
step-1000 validation on eight ranks; seed-0 training is skipped and existing
eight-rank step-500 results have adoption receipts. `parallel/eval8_launch_*.json`
and `parallel/eval8_startup_validation.json` record deployment and live checks.
The focused local regression suite passes 21 tests, including refusal to retrain
seed 0 or activate with incomplete rank coverage.

## Approved formal budgets (2026-10-11; activated)

The user selected the following independent runs. An optimizer step is one
synchronized global-batch update across eight HCU, not one per-device batch.
Counts are from the existing frozen preparation receipt: 10,368 GT train anchors
and 43,011 Virtual train anchors, with one anchor containing all four cameras.

| Planned arm | Steps | GT / Virtual draws per step | Equivalent GT epochs | Equivalent Virtual epochs | Validation interval |
| --- | ---: | --- | ---: | ---: | ---: |
| `gt_only_10k` | 10000 | 48 / 0 | 46.30 | - | 500 |
| `gt_virtual_40k` | 40000 | 24 / 24 | 92.59 | 22.32 | 2000 |
| `gt_only_40k` | 40000 | 48 / 0 | 185.19 | - | 2000 |

Equivalent epochs mean cumulative domain draws divided by that domain's anchor
count; they are not a guarantee of identical visits to every individual anchor.
The chronological, domain-balanced sampler remains unchanged.

- Primary comparison: `gt_virtual_40k` versus `gt_only_40k`, at equal optimizer
  steps and global batch. This tests replacing half the GT draws with Virtual.
- Budget control: `gt_only_10k` versus `gt_only_40k`, to measure longer GT training.
- Augmentation plus budget: `gt_only_10k` versus `gt_virtual_40k`. The mixed arm
  uses four times the optimizer steps and twice the cumulative GT draws; this is
  neither an equal-compute nor an equal-GT-exposure comparison.
- Keep paired seeds 0/1/2, giving nine independent runs and 270,000 total planned
  optimizer steps. Initialize every run from the same Stage-1 asset and reset
  optimizer, scheduler, sampler and RNG according to its seed. Do not initialize
  from an old GT-trained Stage-2 model or extend the completed 6,000-step schedule.
- Use the same AdamW settings and 500-step linear warmup. Set cosine decay's
  horizon to each run's full budget from its first step. The 10,000-step checkpoint
  from a 40,000-step schedule is not the independently trained 10,000-step arm.
- Preserve full-state checkpoints every 500 steps. Select only from the 20
  predeclared validation candidates per run (500-step spacing for the short arm,
  2,000-step spacing for the long arms), including the final checkpoint. Verify
  storage capacity before launching: this policy produces 540 full-state
  checkpoints over nine runs before any separately authorized retention changes.
- Retain the common GT validation/test splits, validation prefix-L2 selection,
  earlier-step tie break, and the same eight-rank evaluation contract. Evaluate
  only the selected checkpoint on test; report all three seeds, mean and sample
  standard deviation, along with training budget. Test results already inspected
  during the earlier experiment are not a new blind test.
- Use a new isolated experiment root, unique arm/run IDs, manifests and resolved
  configs. Do not overwrite the existing `protocol.json`, results or running
  jobs. The existing 6,000-step coordinator is not used for the new runs.

The user subsequently authorized stopping both old jobs while retaining their
results and switching to the formal runs. Exact-container stop receipts are
written under the old root's `attempts/formal_budget_cutover_20261011/`. Exit 137
after the requested Docker stop timeout is a user-directed stop, not evidence of
an OOM when `OOMKilled=false`. Old run state files are historical after this stop.

The new isolated root is
`$DD_ROOT` (a new, isolated formal-experiment directory).
`configure_diffusiondrive_benchmark.py --profile formal_10k_40k` resolves all nine
configs. `check_diffusiondrive_formal.py` checks the changed schedules and reuses
the prior real forward/backward gates only after verifying unchanged data,
model, initialization, preprocessing, sampler and evaluation source.
`run_diffusiondrive_formal_benchmark.py` executes the three-arm protocol using
the existing eight-rank evaluator; it refuses changed manifests, duplicate
coordinators, missing rank receipts and unresolved failed attempts.

The initial `launch_diffusiondrive_formal.sh gt` assigns `.162` to GT-only 10k then GT-only
40k for each seed in sequence. The `mixed` role runs GT+Virtual 40k seeds 0/1/2
on `.136`. Each active run uses eight HCU; at most two runs use devices at once.
The launcher rejects occupied devices or existing same-name containers.
State is under `parallel/status_{gt,mixed}.json`; logs are `logs/<run>_train.log`;
new validation/test results are `evaluation/<run>/` and the final nine-run
comparison is `comparison.json`.

At 2026-10-11 12:00 UTC+8, both new seed-0 runs passed bounded startup checks:
GT-only reached 20/10,000 (loss 22.2478, gradient norm 14.6128), and GT+Virtual
reached 20/40,000 (loss 22.4944, gradient norm 12.8956). Each had eight training
workers, an explicit Stage-1 load log, the correct maximum, and a running
container with `OOMKilled=false`. GT-only 40k is queued, not simultaneously
running on a third node. This is startup evidence, not convergence or metrics.

Evidence: `input_copy_receipt.json`, `protocol.json`, `preflight.json`, and
`deployment/{launch_gt,launch_mixed,startup_validation}.json` under the new root.
The local evidence directory is `outputs/diffusiondrive-benchmark/formal_20261011/`.
The focused suite passes 29 tests. No old checkpoint or test metric is adopted
as a formal-run result; the prior execution gates are reused only for unchanged
model/data/geometry/evaluation code.

### Third-node execution amendment

The user subsequently requested starting the third arm immediately. At 16:30
UTC+8 on 2026-10-11, `gt_only_40k` was launched on the idle eight-HCU node
`DD_NODE_GT_LONG`, using the same Docker image and unchanged frozen training,
initialization, data, seeds, checkpoint and eight-rank evaluation contracts.
The original protocol, preflight and execution code are not edited. The additive
execution manifest is `parallel/three_node_assignment.json`, with code hashes
under `parallel/three_node_code/` and pre-amendment evidence in
`deployment/three_node_before/`.

| Arm | Node | Coordinator |
| --- | --- | --- |
| GT-only 10k | `DD_NODE_GT` | Original seed0 continues; `gt_short` waits to adopt it and execute seeds1/2 |
| GT+Virtual 40k | `DD_NODE_MIXED` | Original `mixed` coordinator is unchanged |
| GT-only 40k | `DD_NODE_GT_LONG` | New `gt_long` coordinator executes seeds0/1/2 |

The new container names are `diffusiondrive-formal-gt_long-20261011` and
`diffusiondrive-formal-gt_short-20261011`. The waiting short coordinator opens no
HCU context while original seed0 is training/evaluating. It requires successful
training, all 20 validation exits, test metrics/rank audit and the expected
delegation boundary before adopting seed0; it does not retrain it. Unexpected
original failures remain fail-closed, not automatically restarted.

The original scheduler does not hot-reload its run list. A persistent delegation
guard occupies `logs/gt_only_40k_seed0_train.log`, so it exits at that queue
boundary after finishing GT10k seed0 train/validation/test instead of launching a
duplicate GT40k job. This specific planned coordinator exit is not a training
failure. The replacement short coordinator also acquires the original `gt.lock`
before proceeding. Long-arm command logs/exit receipts use the separate
`logs/parallel_gt_only_40k_seedN_*` prefix, leaving the guard intact; checkpoint
and evaluation paths remain `runs/gt_only_40k_seedN/` and
`evaluation/gt_only_40k_seedN/` as frozen. Never delete the guard to retry a task.

Use `parallel/status_gt_long.json` and `parallel/status_gt_short.json` for the new
coordinators; while short is `waiting_original_gt_seed0`, use the original
`parallel/status_gt.json` and GT10k seed0 log for actual progress. Mixed status
remains `parallel/status_mixed.json`. Final comparison still requires all nine
successful test results; no queued or partially running arm counts as complete.
Launch receipts are `deployment/launch_{gt_long,gt_short}.json`; bounded actual
startup validation is recorded separately in `deployment/third_node_startup_validation.json`.
The updated targeted regression suite has 35 passing tests.

At 16:35 UTC+8 the third arm passed actual startup verification at 50/40,000,
loss 19.2954, gradient norm 15.1519, with eight training workers, an explicit
Stage-1 load, and `OOMKilled=false`. The two original runs continued to
GT10k 4,010 steps and mixed40k 4,190 steps without restarting. This establishes
three simultaneous seed0 runs, not completed training or evaluated performance.
