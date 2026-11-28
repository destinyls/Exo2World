# BEVDepth GT/Virtual Comparison

## Question and Controls

Does replacing half of the real-data sampling with generated Virtual RGB improve
camera-only 3D detection? Train independent GT-only 40k and GT+Virtual 40k arms
from the same ImageNet ResNet-50 initialization, initially seed0. Preserve the
recording-aware split already used by the BEVFormer and DiffusionDrive studies.
Do not modify or extend their existing runs.

Both BEVDepth arms use one node with eight accelerators and global batch eight.
FP32/FP16 precision and input-worker count are selected in bounded real-data
throughput tests before formal launch. Keep batch and exposure fixed while
optimizing update time. The resulting manifest is authoritative; numerical
performance across architectures still requires their completed test results.

## Recipe

- Official BEVDepth R50/CenterHead, single frame, four cameras; source commit
  `d78c7b58b10b9ada940462ba83ab24d99cae5833`.
- Image 1280 x 704 -> 800 x 440 -> bottom-pad 800 x 448. Fixed resize/pad,
  no random IDA/BDA in this custom initial recipe.
- Canonical detection frame: x = -native LiDAR y, y = native LiDAR x, z unchanged.
  Camera extrinsics, boxes, yaw, velocity and depth points use the same frame.
- Native sparse LiDAR depth supervision: nearest camera-Z per projected pixel;
  112 bins from 2 to 58 m, downsample factor 16, depth BCE weight 3.
- AdamW, weight decay 1e-7, LR = 2e-4 * global_batch / 64; 500-update warmup
  from one third LR, cosine to 0.001 of base over 40k updates, gradient clip 35.
- Mixed has exactly half GT and half Virtual globally at every eight-rank update.
  Per-step/rank sampling is reproducible independently of prefetch completion.
- Full-state checkpoint every 2k; preserve model, optimizer, AMP scaler and rank
  RNG, plus source/pretrained/index/split identities.

## Data and Metrics

Use source JSON, not executable pickle deserialization, to rebuild a separate
detection-only index. Source-table hashes must match accepted prior conversion
receipts. Require 10,368 GT train, 43,011 Virtual train, 340 GT val and 578 GT
test anchors. The depth inputs must be real nonempty LiDAR files, not placeholders.
Retain empty scenes and valid boxes with zero placeholder point-count metadata.

Run all twenty candidate checkpoints on common GT validation; select maximum
ten-class mAP and choose the earlier step for a tie. Evaluate common GT test once
after selection. Preserve per-rank predictions and merged coverage receipts.
Report per-class AP, aggregate mAP and available TP errors. Do not report NDS or
mAAE with missing annotation attributes. Do not use test for tuning or selection.

## Acceptance and Efficiency

Before launch, require native voxel pooling forward/backward/inference agreement,
real GT/Virtual depth projection checks, finite train/depth losses and gradients,
checkpoint reload, and complete distributed smoke evaluation. Measure update
latency after warmup, data wait, scenes/s and peak device allocation. Keep startup,
checkpoint saving and validation outside the steady-state timing estimate.

Preserve failed qualification attempts and their logs. The formal launcher checks
the qualified batch, precision and loader setting. It does not silently overwrite
or resume another run. A completed smoke qualifies the implementation only;
learned performance and the value of Virtual require completed validation/test.

## Evidence Location

The initial isolated deployment is under remote
`$EXPERIMENTS_ROOT/bevdepth_gt_virtual_20261016`.
`infos/preparation_receipt.json` records the source/index lineage;
`input_checks/receipt.json` records bounded depth/operator checks;
`runs/*/manifest.json`, `performance.json`, `status.json` and `logs/*.exit.json`
record each qualification or formal run. Existing experiment roots stay read-only.
Current completion and throughput must be read from those artifacts, not inferred
from this protocol document.

## Qualification on 2026-10-16

Seven focused CPU tests passed. Native pooling forward/backward/inference matched
the reference. Six GT/Virtual depth inputs were nonempty; twelve real/empty target
cases matched the upstream GPU target method within 7.63e-6 absolute error.
The selected FP32 configuration completed 40 updates, checkpoint reload and
16-sample, eight-rank evaluation without duplicate or missing samples.

Moving the unchanged target formulas into the two-worker-per-rank CPU prefetch
pipeline reduced matched-window mean update time from 0.2972 to 0.2276 seconds
on the same node (steps 6-24): +30.6% throughput and -23.4% update time. Over
35 measured updates the optimized mean was 0.2266 seconds, loader wait 0.36 ms,
and rank-zero peak allocation 6.85 GiB. These are short-window measurements,
not guaranteed whole-run completion times or continuous GPU-utilization readings.

FP16 also completed a short smoke but was not selected: its improvement was
smaller and early losses differed more. Both formal arms retain FP32/global batch
eight. CPU/GPU targets are numerically aligned, not a promise of bitwise-identical
training; the matched short trajectories differed by at most 0.42% in total loss.

## User-Requested 100k Continuation

On 2026-10-16 the user selected full-state continuation of both active arms to
100000 total updates, rather than restarting from ImageNet weights. Use the
latest common complete parent checkpoint and a separate root,
`$EXPERIMENTS_ROOT/bevdepth_continue_100k_20261016`.
Preserve all old results and record the intentional 40k-controller shutdown.

Model, AdamW state, scaler and saved rank RNG are restored. With parent step S,
saved LR L, base LR B and total T=100000, the LR at update k>S is:

```text
0.001 B + (L - 0.001 B) * (1 + cos(pi * (k-S-1)/(T-S-1))) / 2
```

Therefore update S+1 uses exactly L, no new warmup occurs, and update T reaches
0.001 B. This is a piecewise schedule with a 40k-scheduled prefix, not an original
100k cosine run. Both arms use the same S and schedule policy; global batch eight,
FP32, two workers/rank, initialization lineage, split and Mixed 1:1 stay fixed.
At 100k the total sampling exposure is 800k GT for GT-only, and 400k GT plus 400k
Virtual for Mixed, counting the retained parent prefix once.

Keep checkpoints every 2k and evaluate fifty validation candidates, including
the read-only parent checkpoints at or before S. Both arms have identical
selection opportunities; comparisons to a twenty-candidate 40k protocol must
acknowledge this change. Test remains excluded from selection.

Require an eight-rank continuation smoke, successful per-rank restoration
receipts, first update S+1 with the saved LR, and checkpoint reload before
launching both formal arms. Qualification updates are disposable and are not
inherited by formal training. There is no new accuracy claim at launch.
The local evidence is `outputs/bevdepth-benchmark/20261016/qualification.json`.
