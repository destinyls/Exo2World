# Four-Model Original-Resolution Detection Benchmark

## Protocol

This independent campaign runs SparseBEV, StreamPETR, PolarFormer and BEVDepth,
each with GT-only and GT+Virtual arms. Each run starts from the same ImageNet
ResNet50 initializer, seed 0, with a fresh 100,000-update cosine schedule and
500-update warmup. Previous runs and datasets remain unchanged. In particular,
PolarFormer does not resume its earlier budget-adjustment branch.

- Four cameras, stored RGB resolution 1280 x 704, no additional resize or crop.
  This refers to the current dataset resolution, not 1920 x 1080 source imagery.
- Reuse the frozen five-phase 2 Hz infos: all 10 Hz anchors remain supervised
  across five interleaved phases. Split membership is inherited from the source
  scene; no source image or annotation is rewritten.
- Historical frames supply sensor information only. Retain each model's causal
  window: PolarFormer current frame; SparseBEV eight frames spaced 0.5 s;
  StreamPETR and BEVDepth offsets -0.5 s, -0.1 s and 0. StreamPETR remains the
  project's fixed-window adaptation, not an unmodified streaming benchmark.
- Eight ranks per run, FP32, one sample per rank, global batch 8. GT-only uses
  eight GT samples/update; Mixed uses four GT and four Virtual samples/update.
- Train anchors: 10,368 GT and 43,011 Virtual. Common GT validation/test:
  1,620 / 2,754 anchors. Missing velocity and history policies are unchanged.
- Save full model/optimizer/rank RNG/coverage state every 2,000 updates and
  validate immediately during training. Validation restores training RNG,
  module modes and rank-local buffers before subsequent updates.
- Preserve the prior selection protocol: 45 candidates, 12K through 100K every
  2K; select maximum validation ten-class mAP, ties to the earlier checkpoint.
  Evaluations at 2K through 10K are supplemental curves, not selection candidates.
  Test only the selected checkpoint after training, with eight-rank coverage.
- Successful completion keeps the selected and final full-state checkpoints,
  all metrics, and losslessly compressed unselected validation predictions.
  Failed or unfinished runs retain their recovery state; no automatic retry.

## Deployment

Root: `$EXPERIMENTS_ROOT/detection_original_four_100k_20261020`.

| Model | GT-only node | GT+Virtual node | Checkpoint storage |
| --- | --- | --- | --- |
| SparseBEV | node-125 | node-126 | Node-local |
| StreamPETR | node-161 | node-163 | Node-local |
| PolarFormer | node-135 | node-136 | Node-local |
| BEVDepth | node-162 | node-164 | New shared campaign directory |

The coordinator checks device occupancy and storage before release. Existing
containers are not stopped. Shared checkpoint storage for BEVDepth avoids the
limited local disk capacity on its assigned nodes.

Each model must pass the matching original-resolution eight-rank qualification:
Mixed forward/backward, save at step 2, full-state resume through step 4, causal
history response where applicable, and 16-sample GT evaluation. Formal training
does not reuse qualification weights. Qualification is not a final mAP result.

Status is recorded in `status.json`, model-specific `control/` and `logs/`.
Node-local output roots are
`/root/yanglei/experiments/detection_original_four_100k_20261020/runs/`;
BEVDepth output roots are `<root>/node_runs/<arm>/`.
The launch scripts are in `temp/detection-original-four-100k-20261020/`.
Launch and qualification outcomes must be verified in the corresponding
receipts; this protocol document alone does not establish that a run started.

## SparseBEV Compatibility Revision

The initial Mixed run encountered an empty-target compatibility error before
its first 2K checkpoint: the legacy MMDetection sampler returned `(0, 4)` boxes,
while the 3D target array required `(0, 9)`. The integration now assigns positive
box targets only when positive indices exist. Empty scenes remain in training
with background classification supervision and zero box regression loss.
The same empty branch must retain zero-length denoising outputs: otherwise
its normalization collectives and loss keys differ from nonempty ranks.
Empty ranks join the denoising normalization and return differentiable zeros.

Both SparseBEV arms restart from the same ImageNet initializer in a separate
`revisions/sparsebev_empty_gt_v3/` snapshot; the initial and v2 attempts are preserved.
Their node-local output prefix is `runs_sparsebev_empty_gt_v3/`. No protocol,
dataset, or source snapshot of the six other running arms is changed.
The revision requires a native HCU empty-target loss/backward check in addition
to the eight-rank save/resume/evaluation qualification. Its current status and
logs are under the revision root, not the initial SparseBEV control directory.
Native eight-rank regressions also cover one empty rank, all empty ranks, and
nonempty training immediately afterward; every case must complete backward.

## Verified Startup

At 2026-10-20 02:18 UTC+8 all eight runs had eight active ranks, matching paired
source identities, original-resolution tensors, and the expected 8GT or 4GT+4V
first update. SparseBEV v3 reached update 90 in both arms, beyond the failed
initial-attempt step range. StreamPETR and PolarFormer were validating update
2,000; BEVDepth had resumed training after validation, at 2,220 / 2,150.

Use `<root>/active_runs.json` for the current per-model roots. The initial root
manager's blocked status is preserved history, not an aggregate live status.
Local startup evidence is
`outputs/detection-original-four-100k/20261020/startup_verified.json`.
These are startup observations, not final accuracy or convergence results.
