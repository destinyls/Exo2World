# Independent Checkpoint Validation

`scripts/watch_detection_validation.py` runs a node-local coordinator outside the
training processes. `scripts/evaluate_detection_checkpoint.py` evaluates each
checkpoint through the campaign's frozen `common.benchmark.run_evaluation`.

The current deployment follows BEVFormer and BEVFormerV2, each with GT-only and
GT+Virtual arms. One separate eight-HCU node serves the four streams in paired
model rotation. Models are evaluated one at a time; training nodes do not share their
accelerators with the validator.

## Protocol

- All validation uses eight ranks, FP32, unchanged 1280x704 images, the original
  model-specific causal history policy, and all 1,620 common GT validation samples.
- Every complete 2K checkpoint is tracked, including 2K through 10K as supplemental
  curve points. The original 12K through 100K selection candidates remain unchanged.
- Training completion is not a prerequisite. For each model, prioritize the latest
  complete checkpoint shared by both arms, then evaluate both arms at that pinned
  step before moving on. A newer checkpoint does not displace the second arm.
- After two latest-checkpoint pairs, reserve one pair for historical backfill.
  Historical priority is 12K/20K/40K/60K/80K/100K, remaining formal 2K candidates,
  then supplemental 2K-10K points. Both latest and backfill rotate between models.
  Completed or failed jobs are not submitted again. Saved `schedule.json` preserves
  an unfinished pair across coordinator restarts; an unreachable source does not
  block another model's available work.
- Discovery runs after each evaluation and every 60 seconds while idle. This is
  asynchronous validation, not a guarantee of an immediate result at every 2K save:
  one evaluation node can lag training. Skipped live steps stay in the backfill set.
- The watcher never evaluates the test split, chooses a final model, changes
  training configuration, or writes into the training run directories.
- Only atomically completed checkpoint folders with all eight rank-state files
  are accepted. Transfer copies are rate-limited and verified against the source
  manifest hash. Only the watcher's own transfer copy is deleted after success.
- Successful evaluations require complete metrics, a zero-missing/zero-duplicate
  collection, and matching identities and rank partitions. Failed jobs are
  preserved and not silently retried; other streams continue.
- After the original training-end evaluation and retention have finished, completed
  same-identity validation results can be copied and checked instead of recomputed.
  Both ordinary and losslessly archived rank prediction files are supported.

## Operation

The coordinator accepts an explicit deployment config:

```bash
python3 scripts/watch_detection_validation.py --config /path/to/config.json
```

The config pins the frozen campaign source, image, infos hash, source nodes and
node-local run paths, a separate output root, and an exclusive evaluation node.
The deployment-specific `runtime.sh` belongs to that output root and must use the
same model dependencies with its own writable caches. A node occupancy check and
the existing detector node lock prevent launching over another detector job.

Results are written to `results/<model>_<arm>/val_NNNNNN/`. Each corresponding
`jobs/<model>_<arm>/step_NNNNNN/` contains the source identity, command, log, process
record, exit code, and acceptance receipt. `status.json` contains completed curves;
`progress.json` identifies the active evaluation. `status.json` also exposes the
latest/backfill scheduling state and the pinned pair. Changes to `status.json` can lag
while one evaluation is running.

Creating a `STOP` file in the independent output root ends the coordinator after
its active evaluation. It stops only its own container, never a training task.
Do not start a second coordinator over existing output after a crash without
inspecting the controller PID, container, and existing job records. `--resume`
rechecks completed receipts and can start only the recorded, stopped evaluation
container on an otherwise idle node; unfinished attempts remain visible failures.

The original training-end validation/selection/test loop remains intact. These
independent curves provide timely feedback; they do not replace or silently
overwrite that loop, and some final verification work can therefore be repeated.

New runs using the current `common.benchmark` source instead validate in-process
after every 2K checkpoint for all seven detector profiles. They preserve training
RNG and buffers across validation, reuse completed validation at final selection,
and never evaluate test during training. This new default is not injected into
existing frozen training processes; the independent service is their live path.

## Tests

```bash
.venv-release-model/bin/python -m pytest -q tests/test_detection_live_validation.py
```
