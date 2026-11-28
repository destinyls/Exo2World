# TPVFormer GT / GT+Virtual 100K

This is an adapted four-camera semantic occupancy benchmark, not the original
six-camera TPVFormer paper protocol or an official Occ3D score.

## Frozen Recipe

- Two independent seed-0 runs, each 100,000 optimizer updates on eight devices,
  one sample per rank (global batch 8), FP32. The Mixed arm uses **four GT and
  four Virtual anchors per update**, independently shuffled domain cycles.
- GT train: 10,368 anchors; Virtual train: 43,011. Both use the existing frozen
  five-phase 2 Hz infos, retaining every annotated 10 Hz anchor. TPVFormer uses
  the current four-camera frame only, at native 1280 x 704.
- Both start from the same FCOS3D R101-DCN image backbone and FPN checkpoint,
  with a seed-0 occupancy head. The initializer requires every backbone/FPN
  tensor (except optional BN counters) to match, and records a SHA256. It never
  loads detection heads or qualification weights. This is camera-tower pretraining,
  not a full randomly initialized network or an OCC-pretrained model.
- Upstream optimizer recipe: AdamW, peak LR 2e-4, image backbone multiplier 0.1,
  weight decay 0.01, global L2 clipping 35. Warmup: 500 updates from 1e-5;
  cosine spans the declared 100K budget, minimum LR 1e-6 for both parameter groups.
  Scheduler position means consumed optimizer updates and is fully restored.
- Existing qualified adapter settings remain: R101-DCN/FPN, backbone checkpointing,
  frozen first stage/BN, no GridMask, native CE + Lovasz losses. No extra image
  augmentation, mixed precision or altered loss weighting is introduced.
- Native 0.1 m semantic occupancy is reduced exactly to the shared 0.4 m,
  200 x 200 x 16 native-ego target. One ordered CPU prefetch worker per rank,
  depth 2, with a separate optional derived-target cache. Input datasets remain
  read-only; only consumed positions are checkpointed.

With 100K updates, GT-only draws 800,000 GT anchors; Mixed draws 400,000 GT and
400,000 Virtual anchors. This is equal update/global-batch budget, not equal GT
exposure or necessarily equal wall-clock time.

## Evaluation and Recovery

Every 2K updates, all eight ranks save full model/optimizer/scheduler/RNG/sampler
state and evaluate **all 1,620 GT validation anchors**, without padded duplicates.
Evaluation restores model buffers and RNG before continuing training. It happens
during training, not in a deferred sweep after 100K. All 50 validation candidates
are ranked by maximum occupied semantic mIoU, ties favoring the earlier step.
After 100K and all validation candidates complete, the selected weight is tested
once on the same **2,754 GT test anchors**. Test data never participates in selection.

Metrics include occupied-class semantic mIoU, geometric occupied IoU, per-class
IoU and confusion matrices. They use derived-label-valid voxels, not official
visibility masks. Missing-union classes and exact frame/rank coverage are retained
in each receipt. Candidate target histograms must agree across the full split.

All periodic lightweight model weights, logs and evaluation results remain.
Full eight-rank recovery checkpoints retain the latest two plus the validation-best
step. Only this new run's superseded full states may be retired, with a retention
record; no historical experiment is cleaned. A partial checkpoint without a complete
manifest is never eligible for recovery.

## Entry Points

`tools.train` uses a JSON config validated by `common.formal.validate_config`.
It supports the authorized 100K protocol only; qualification is a separate mode
with the **same** initialization, optimizer, scheduler position, sampler and code.
Each arm first updates 0 -> 2, exits, restores all eight full states in a new
process, updates 2 -> 4 and evaluates 16 held-out GT anchors. This short check
does not establish model accuracy; it checks the formal runtime contract.

`tools.train_campaign --config /absolute/config.json` runs that check, waits for
the paired arm's accepted check, verifies matching initial model/source/settings,
then starts formal training **fresh from step 0**. It never continues from the
four-step qualification weights. A failure stops that arm without automatic retries.
Exclusive per-arm locks and one-shot claims prevent duplicate launches.

Run inside a dedicated idle eight-device container using the existing
`tools/runtime.sh` environment. The source bundle and upstream source are hashed;
active experiment code and installed dependencies must not be edited in place.
`tools.deploy` refuses an occupied node and mounts original data/dependencies
read-only. Environment installation is not part of the formal training launcher.

Artifacts beneath each arm:

```text
config.json
qualified.json
logs/{qualification_fresh,qualification_resume,formal}.{log,command.json,exit.json}
qualification/
run/protocol.json
run/status.json
run/train.jsonl
run/checkpoints/
run/validation/step_NNNNNN/{metrics.json,rank_audit/}
run/selection.json
run/test/{metrics.json,rank_audit/}
```

`run/status.json` is the current phase; `run/train.jsonl` contains mean loss and
per-rank samples every ten updates. Successful final completion additionally
requires the formal exit receipt, all 50 complete validation results, selection
and complete test coverage. A live process or a qualification mIoU is not a
completed benchmark result.
