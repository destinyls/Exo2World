# Dataset-Proportional Detection Comparison

## Design

The current scope is five fresh GT+Virtual runs: StreamPETR, PolarFormer,
BEVDepth, BEVFormer and BEVDet4D, 100,000 updates and seed 0. The first three
were started together; BEVFormer and BEVDet4D were authorized as a concurrent
extension. The user initially authorized paired
GT-only/Mixed runs, then explicitly removed the redundant GT-only runs during
startup. Those new GT-only jobs are stopped, without interrupting Mixed.
Reuse the existing GT-only results as baselines. All new Mixed runs start from
the same ImageNet ResNet50 weights, not from previous detector checkpoints or
the qualification weights. Previous runs remain intact.

The only intended training-policy change from the original-resolution campaign
is the Mixed sampler: randomly permute the union of the 10,368 GT and 43,011
Virtual anchors and visit each once per cycle. This yields approximately 19.4%
GT and 80.6% Virtual, without a fixed 4+4 batch quota. The GT-only sampler itself
retains its existing randomized traversal. Each new Mixed run consumes 800,000
supervised anchors at global batch 8: 155,366 GT and 644,634 Virtual draws for
seed 0. At equal updates, the Mixed arm therefore has fewer GT exposures than
the GT-only arm or the earlier 1:1 Mixed experiment; these are different
experimental questions.

Keep four cameras at stored resolution 1280 x 704; all five interleaved 2 Hz
phases; model-specific causal histories; FP32; eight ranks; and two data workers.
Use a fresh 100K cosine schedule with 500-update warmup. Save complete
model/optimizer/per-rank RNG/coverage state and validate every 2K. Select maximum
GT validation ten-class mAP over 12K--100K (45 candidates), with earlier-step
tie breaking, then test the selected checkpoint once. GT val/test contain
1,620/2,754 anchors. Test data never choose the sampling policy or checkpoint.

## Deployment

Remote root:
`$EXPERIMENTS_ROOT/detection_proportional_three_100k_20261020`.

| Model | Active GT+Virtual | New GT-only stopped |
| --- | --- | --- |
| StreamPETR | node-163 | node-161 |
| PolarFormer | node-136 | node-135 |
| BEVDepth | node-164 | node-162 |

Each model passes a new eight-rank Mixed qualification: two updates, full-state
save/resume through four updates, and 16-sample GT evaluation. The original
paired release barrier started both arms before the scope change; the three
Mixed workers now continue independently without restarting. Qualification does
not establish final accuracy. No SparseBEV or other unrequested experiment is
restarted.

Inspect `<root>/<model>/campaign_status.json` and `control/`, with launch logs
in the corresponding `logs/` directory. Training outputs use node-local
`/root/yanglei/experiments/detection_proportional_three_100k_20261020/runs/<model>/<arm>`;
BEVDepth instead uses `<root>/node_runs/<arm>/bevdepth/<arm>` on shared storage.
Source, configs, initializers and infos identities are recorded in manifests.
Keep all checkpoints and results; these launches do not authorize cleanup.

### BEVFormer and BEVDet4D Extension

The two added Mixed-only runs use a separate root:
`$EXPERIMENTS_ROOT/detection_proportional_bev_100k_20261020`.
BEVFormer uses `node-161`; BEVDet4D uses `node-135`, each with eight HCU.
These nodes were checked free after the redundant new GT-only jobs stopped.
No running Mixed worker or frozen source in the first root is modified.

The extension copies the first root's frozen source and dataset-proportional
sampler, reuses each model's established environment and initializer, and
requires its own eight-rank save/resume/evaluation qualification. Formal runs
start fresh after qualification, not from smoke or old detector checkpoints.
Per-model causal history, source image dimensions, budget and evaluation rules
above remain unchanged. Existing GT-only results come from
`detection_original_100k_20261019`, not from the aborted new GT-only jobs.

Each configuration contains only `gt_virtual`; the launcher rejects any
GT-only arm. Checkpoints are node-local at
`/root/yanglei/experiments/detection_proportional_bev_100k_20261020/runs/<model>/gt_virtual`.
Read `<root>/<model>/control/<model>_gt_virtual.status.json` for live progress.
Local deployment scripts: `temp/detection-proportional-bev-100k-20261020/`.

## Evidence and Limits

Local sampler and coverage regressions: 29 passed, including legacy behavior,
merged-cycle coverage, rank order, prefetch independence and deterministic
resume. Remote launch outcomes must be read from the deployment receipts.

At 2026-10-20 22:20 UTC+8, the three Mixed runs had completed 330 / 300 / 350
updates (StreamPETR / PolarFormer / BEVDepth). Each passed eight-rank startup,
sampling/input-shape checks and save/resume/evaluation qualification. The new
GT-only runs were stopped at their last reported updates 160 / 180 / 210; no
old run was resumed or deleted. Startup evidence:
`outputs/detection-proportional-three-100k/20261020/startup_verified_3runs.json`.
This establishes execution, not final accuracy or a completed 2K validation.

At 2026-10-20 22:40 UTC+8, the added BEVFormer and BEVDet4D Mixed runs had
completed 100 and 220 updates, with total loss 16.5333 and 3.6666 respectively.
Both passed eight-rank 2-to-4 full-state recovery and 16-sample evaluation,
then started fresh formal training. First-update domain/index assignments and
1280 x 704 inputs matched the frozen proportional protocol on all eight ranks.
Evidence: `outputs/detection-proportional-bev-100k/20261020/startup_verified_2runs.json`.
Neither added run had reached its first full 2K validation. The existing three
Mixed workers continued running; no new GT-only run was launched.

BEVDepth's earlier GT-only late-training loss/mAP collapse has not been shown
fixed. That GT-only job is not restarted. The sampling change alone is not
evidence of a numerical fix. The first three models' stopped GT-only baselines
did not finish their 100K budgets: their best-so-far validation metrics cannot be described as final
100K test results or as matched completed budgets. Report actual selected steps
and metric splits. All comparisons remain single-seed, project-specific offline
detection results, not official nuScenes leaderboard results.

## BEVDepth 6K Decode Repair (2026-10-21)

The Mixed run stopped during 6K validation because nine construction-vehicle
predictions had zero width. Replaying the failing frame on HCU confirmed finite
weights and finite dimension logits, but a log-width of -107.51 underflowed to
zero in FP32 `exp`. This was a decoder numerical failure, not evidence of OOM
or an external kill. It does not establish that optimization or domain-shift
issues are resolved.

The opt-in `--bevdepth-decode-repair` corrects only zero sizes among decoded
candidates, before NMS, to the smallest normal FP32 positive value. All already
positive dimensions, scores, labels and other coordinates are unchanged;
negative/nonfinite selected dimensions still fail. No detection is discarded,
and no training loss, learning rate, sampler or evaluator threshold is changed.
This is a numerical guard, not a claim that the degenerate boxes are meaningful.

An eight-rank replay of the original 6K checkpoint completed all 1,620 GT val
frames with mAP **10.1522%**. An A/B comparison using the same network forward
retained all **212,855** predictions: exactly nine zero widths changed, and all
other decoded fields were bit-identical. No test data were used. This newly
available 6K metric should not be described as an accuracy gain over the failed
6K evaluation, which had no valid metric.

The isolated revision and receipts are in
`$EXPERIMENTS_ROOT/detection_proportional_three_100k_20261020/bevdepth_decode_repair_20261021`.
The old run, all checkpoints, rank predictions and failure logs remain intact.
New work is limited to node `.164`; the other four models retain their running
source and configuration. A continuation requires a fresh eight-rank
save/resume qualification and the full-val A/B receipt, then checks the original
6K parent hash, eight rank states, sampling order and unchanged 100K schedule.
When resumed, `bevdepth/active_run.json` identifies the active output and log;
old `control/*.failed.json` remains historical evidence, not the new run status.
The current local collector follows this explicit pointer.

Local validation evidence:
`outputs/detection-proportional-three-100k/20261021/bevdepth_decode_repair/validation_receipt.json`.

At 10:35 UTC+8, qualification (save 2 / restore 4 / 16-frame evaluation) and
the real-parent 6,000-to-6,020 bounded continuation both passed. All eight ranks
restored optimizer/RNG state; consumed-anchor counts and first resumed inputs
matched the original sampler, and the first LR matched the existing cosine
position. Formal training resumed from the new complete 6,020 state and reached
6,050 with finite loss 27.0396. Output is the isolated root's `run/`, and the
next periodic validation is at 8K. Original 2K/4K curve points retain their
source attribution; the repaired 6K result is appended as supplemental val.
The first isolated replay attempt started before a source upload completed and
failed at import; its log is retained. The complete-source retry passed, and
that failed launch performed no training updates.
