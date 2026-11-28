# Shared Temporal Detection Interface

This opt-in interface separates physical observations, supervised anchors and
detection labels. BEVDepth and BEVFormer consume the same infos through separate
adapters; their upstream model packages and environments stay independent.
It does not modify an existing dataset, legacy runner, checkpoint or experiment.

The [additional-model guide](ADDITIONAL_MODELS.md) connects PolarFormer,
SparseBEV, StreamPETR, BEVDet4D and BEVFormer v2 to the same infos and runner.
These opt-in recipes have explicit model-specific temporal windows and current-only
labels. Historical qualification is recorded in the additional-model guide;
a new environment must pass its own bounded train/recovery/evaluation check.
It cannot reuse an older model's qualification receipts or claim full benchmark
reproducibility from CPU tests alone.

## Data Contract

The current source profile is the project's synchronous, four-camera,
1280 x 704 GT/Virtual nuScenes-style export at 10 Hz. This is not a converter for
arbitrary official nuScenes asynchronous sensor tables.

Each physical scene is viewed as five interleaved 2 Hz sequences. Frame `i` is
supervised in phase `i % 5`, exactly once across the five phases. Other frames
may provide unlabelled context in that view. Source `sample_data.is_key_frame`
is never changed. A sensor observation has no global keyframe/labelled flag.

For each `gt_train`, `virtual_train`, `gt_val` and `gt_test`, preparation writes:

| File | Contents |
| --- | --- |
| `*.frames.jsonl` | Sensor paths, physical timestamps, poses and calibration; no boxes or annotation references |
| `*.anchors.jsonl` | Unique domain-qualified frame ID, phase and phase-sequence ID |
| `*.targets.jsonl` | Current-anchor boxes, classes, velocities and velocity-valid mask |
| `*.target_offsets.json` | Byte offsets for reading exactly the requested anchor's label record |
| `manifest.json` | Completion marker, source hashes/counts, coordinate and velocity conventions |

The frozen recording-aware split is reused, not recomputed. All five phases are
retained in train, validation and test. Expected production counts are 10,368 GT
train, 43,011 Virtual train, 1,620 GT val and 2,754 GT test. Preparation checks the
frozen train counts and phase-zero val/test counts. Empty detection frames stay
eligible. Unmapped source categories are counted explicitly in the manifest.

Boxes use geometric center, `[x,y,z,length,width,height,yaw]`, metres/radians,
in current model LiDAR coordinates: right +X, forward +Y, up +Z. Transforms use
column vectors. Velocity uses the same instance at exactly `i-5`/`i+5` within
the source scene, with the real time difference. It does not use intervening
annotations. If neither neighbour exists, velocity is zero with a false validity
flag. Adapter default `missing_velocity="error"` prevents silently treating it
as measured zero. Explicit `"zero"` retains the old zero-fallback convention;
record that choice in the run manifest. A masked velocity loss is not implemented.

## Prepare Infos

Run from the repository root in a Python >=3.10 environment with NumPy. The
converter and reader do not require PyTorch, MMCV, nuScenes-devkit or pickle.

```bash
python -m tasks.detection_3d.common.prepare \
  --gt /path/to/gt_vehicle_nuscenes_1280x704 \
  --virtual /path/to/virtual_vehicle_nuscenes_rgb \
  --frozen-infos /path/to/accepted_recording_split_infos \
  --output /path/to/new_temporal_infos
```

`--frozen-infos` must contain `split_contract.json`, `preparation_receipt.json`
and `{gt,virtual}_native/conversion_receipt.json` from the accepted benchmark.
Preparation verifies source-table hashes, validates sensor references and writes
only the new output. It refuses an existing output or one nested in/around inputs.
A failed conversion leaves its partial output without a completion manifest;
the reader rejects it. Choose a new output for a retry. RGB/LiDAR files are neither
copied nor altered; source paths must remain accessible in the training container.

## Common Reader

```python
from tasks.detection_3d.common import HistoryPolicy, TemporalIndex

policy = HistoryPolicy(offsets_us=(-500_000, -100_000, 0), missing="repeat_first")
train = TemporalIndex("/path/to/new_temporal_infos", "gt", "train",
                      policy=policy, allow_targets=True)
sample = train[5]
targets = train.targets(sample)

validation = TemporalIndex("/path/to/new_temporal_infos", "gt", "val", policy=policy)
inputs_only = validation[5]  # Does not open either target file.
protocol = train.protocol()  # Persist alongside the run configuration.
```

The three timestamps are a qualification candidate, not an official/optimal
model default. Set the history policy explicitly for each experiment and use the
same policy in train/val/test and the GT/Mixed pair. No synthetic ordering clock
is used. History lookup is exact, causal and restricted to the same domain,
physical scene and split. Only missing history before the scene start can repeat
the first observation; internal gaps fail. `valid_history=False` identifies
padding, not an independent observation. `missing="error"` disallows all padding.

The reader is independent of sampling. A sampler should index `len(train)` and
count only committed supervised anchors, not history reads. The shared
`common.sampling.CycleSampler` supplies those indices. A phase-zero-only
diagnostic can use `phases=(0,)`; formal five-phase evaluation uses the default
all-phase set and merges unique predictions before computing AP.

### Training Sampling

All seven detectors default to `--sampling-policy balanced`: GT:Virtual is 1:1
in Mixed training, irrespective of the two dataset sizes. With eight ranks and
one anchor per rank, each update contains four GT and four Virtual anchors.
Each domain is shuffled independently and repeats after its own cycle. Odd-size
smoke batches alternate the extra domain slot across updates; GT-only is unchanged.
This controls supervised anchor sampling, not each model's architecture, losses
or historical inputs.

New `detection-campaign-v2` configs may omit `sampling_policy`; the launcher
resolves it to `balanced` and passes that value explicitly to the runner.
Dataset-proportional sampling requires an explicit
`--sampling-policy dataset_proportional` or the corresponding config value.
Existing explicit configs and frozen experiment snapshots are not rewritten.
Dataset-proportional runs shuffle the merged
GT/Virtual anchor pool without replacement, so every anchor appears once per
complete cycle; individual batches have no fixed domain quota. GT-only keeps
its existing shuffled sequence under either policy.

For the current infos, explicit dataset-proportional Mixed sampling is approximately 19.4234% GT and 80.5766%
Virtual (10,368 and 43,011 anchors). These are supervised anchor proportions,
not counts of physical scenes or historical sensor reads. Causal history and
the five 2 Hz phases remain unchanged. The seed, global draw position, dataset
sizes and sampling policy determine the sequence across all ranks and resumes.
Checkpoint coverage is checked against the exact consumed sequence, excluding
prefetched data.

Changing the policy requires a newly qualified experiment. Ordinary full-state
resume rejects a changed policy; it must not silently reinterpret an old 1:1
run. See [the proportional campaign](../../../docs/detection-proportional-three-100k.md)
for the separate StreamPETR, PolarFormer, BEVDepth, BEVFormer and BEVDet4D
Mixed-only comparison, reusing existing GT-only baselines.

### Shared Metrics and Compatibility

```python
from tasks.detection_3d.common.sampling import CycleSampler
from tasks.detection_3d.common.evaluation import evaluate

sampler = CycleSampler({"gt": 10368, "virtual": 43011}, seed=0,
                       world_size=8, batch_size=1, mixed=True)
domain, index = sampler.sample(step=0, rank=0)
# infos: canonical evaluation records; predictions: one record per anchor token.
# metrics = evaluate(infos, predictions)
```

`common.evaluation` accepts geometric-center model-LiDAR boxes in
`[x, y, z, length, width, height, yaw, vx, vy]` order plus scores and class IDs.
Model-specific decoders must convert their outputs to that convention first.
`runner_data.evaluation_infos()` converts the temporal target records; callers
merge all rank predictions before metric calculation. Native box decoding,
memory reset and model forward calls stay outside the metric implementation.

This is the existing custom four-camera valid-annotation nuScenes distance-matching
protocol, not a new metric: class order, distance filtering, AP thresholds and
missing-attribute handling are unchanged. NDS and mAAE remain unavailable.
The evaluator does not depend on BEVFormer's loader or import any detector;
nuScenes-devkit is loaded only when evaluation runs. Sampling requires only NumPy.

The old `bevdepth.sampling` and `bevformer.evaluation` paths re-export the same
objects for legacy scripts in a full checkout. Their implementations are not
duplicated. Frozen remote experiment bundles remain unchanged. Checkpoint protocol
and source checks are not relaxed for a directory reorganization.

Historical experiment validation lives in `../migrations/`, separately from
`bevdepth/decode_repair.py` and `sparsebev/repair.py`. The shared runner dispatches
explicit continuation requests to the corresponding frozen validator; it never
automatically enables a repair or accepts a different model's transition.

## BEVDepth Adapter

In the dedicated BEVDepth environment:

```python
from tasks.detection_3d.bevdepth.temporal_adapter import BEVDepthAdapter
from tasks.detection_3d.bevdepth.model import build_model

adapter = BEVDepthAdapter(num_frames=len(policy.offsets_us), missing_velocity="zero")
batch = adapter.encode(sample, targets)
model = build_model(pretrained="/path/to/resnet50.pth", num_frames=len(policy.offsets_us))
```

`images` is `[1,T,4,3,448,800]`, current first, then chronological history.
All camera-to-reference matrices map into the current model LiDAR frame. Images
use the existing resize to 800 x 440 and bottom padding to 448. Only current
LiDAR supplies the sparse depth target. `encode(inputs_only)` opens no LiDAR or
labels. Boxes/labels are unbatched tensors, as in `FourCameraData.frame`; wrap them
in lists when calling the upstream `get_targets` for a batch of one.

For the stored original resolution, pass `geometry=ImageGeometry("original")`
to both `BEVDepthAdapter` and `build_model` (import from `.image_geometry`). Images
are then `[1,T,4,3,704,1280]`, depth targets are `[1,4,704,1280]`, image augmentation
matrices are identity, and the view-transformer frustum uses the same dimensions.
The common runner wires this consistently with `--image-input original`.
The default remains the scaled recipe for compatibility with older experiments.

The BEV backbone input and first neck branch both use `80*T` channels.
`build_model()` without `num_frames` remains the legacy single-frame model.
Do not load an old trained single-frame head into a temporal model as a full-state
resume. `history_valid` records repetition; BEVDepth consumes fixed-size repeated
images and does not implement an attention padding mask.

## BEVFormer Adapter

After the existing BEVFormer bootstrap has registered its plugins/configuration:

```python
from tasks.detection_3d.bevformer.temporal_adapter import BEVFormerAdapter, predict_fixed_window

cfg.queue_length = len(policy.offsets_us)
adapter = BEVFormerAdapter(cfg, training=True, missing_velocity="zero")
batch = adapter.encode(sample, targets)
# Move batch tensors/boxes to the model device, then model(return_loss=True, **batch).

evaluator = BEVFormerAdapter(cfg, training=False)
eval_batch = evaluator.encode(inputs_only)
# Move eval_batch['img'] to the device before inference.
model.eval()
predictions = predict_fixed_window(model, eval_batch)
```

History uses a sensor-only pipeline with annotation loading/filtering removed;
current labels still use the existing training pipeline. Unknown history
transforms and random multi-scale geometry are rejected until qualified.
Photometric augmentation remains independent per frame, matching the old loader.
Empty-label history is not treated as negative supervision.

Images are chronological. Relative pose increments use consecutive physical
observations; padding resets history state. Fixed-window evaluation starts with
`prev_bev=None` for each anchor, uses no gradients, and neither reads nor mutates
the old `prev_frame_info` cache. Pass the unwrapped detector, in eval mode. This
helper evaluates one window at a time; shard independent windows across ranks.
It deliberately does not call the upstream history helper that switches the
model back into training mode. Do not mix these predictions with legacy streaming
`video_test_mode` results.

## Add Another Model

Implement `DetectionAdapter.encode(TemporalSample, DetectionTargets | None)` in a
new model sibling. Keep file lookup, phase assignment, time selection and label
access in `common`; keep tensor ordering, augmentation, geometry representation,
loss targets and prediction decoding in the model adapter. Model outputs are
still model-native: transform them to the documented canonical frame in that
model's evaluator, keyed by domain-qualified anchor ID. An implementation must
reject unsupported camera sets/history layouts rather than silently using one
frame. Planning can reuse sensor indexing but needs its own future-label and
eligibility contract, not these detection targets.

## Validation and Deployment Boundary

```bash
python -m pytest tasks/detection_3d/common/tests -q
```

Core tests need pytest/NumPy; tensor-adapter tests additionally need PyTorch/OpenCV
and skip explicitly when absent. Tests cover source immutability, five-phase
coverage, timestamps/padding, domain/split isolation, same-phase velocity,
seek-only labels, camera geometry, BEVDepth tensors/channel configuration and
BEVFormer cache/pipeline contracts. They do not substitute for real GPU forward,
backward, history-feature sensitivity or distributed resume/evaluation checks.

On 2026-10-17, both adapters also completed a real-data eight-HCU qualification:
20 Mixed updates each, a fresh-process resume from update two, historical-image
feature sensitivity on every rank, and 16 GT validation windows merged without
missing or duplicate anchors. Original datasets and legacy experiments were not
modified. This is a bounded functional qualification using the existing HCU
dependencies in an isolated container, not a completed training run, an accuracy
result, or a fresh NVIDIA environment installation. See the retraining plan for
the measured scope and short-run performance limits.

The existing model-specific `benchmark.py` launchers still use their legacy
loaders. The new `common.benchmark` below is a separate opt-in runner for the
[fresh retraining plan](../../../docs/detection-five-phase-retraining-plan.md),
not an automatic migration of running jobs. Accelerator qualification is required
before the new campaign. Importing these modules never launches remote jobs.

## Shared Training and Evaluation Runner

`python -m tasks.detection_3d.common.benchmark --help` exposes the new runner.
Use the appropriate isolated model environment and compiled operators. The
runner fixes the agreed protocol: BEVDepth and BEVFormer each 200k, FP32, eight
ranks, one anchor per rank, and exact four GT/four Virtual per Mixed update.
Both arms start independently from the same ImageNet backbone initialization.
Only `--smoke` allows a one-rank diagnostic; it is not the formal batch protocol.

The runner reuses the existing domain-wise `CycleSampler`. Augmentation is
seeded per `(seed, rank, update)` and isolated from model RNG, so prefetch and
worker restarts do not advance the training RNG or consumed-anchor counts.
Two spawned workers/rank and bounded prefetch are the default. Geometry metadata
remains NumPy rather than being implicitly converted by DataLoader collation.
CPU depth targets use the existing qualified upstream target equations.

For each model, first perform a bounded eight-rank Mixed qualification in a new
directory, stop after two updates, then restart in a new process from full state:
Use a free local rendezvous port (29501 below) and the same port only for
sequential invocations. Explicit loopback avoids unresolved hostnames in
host-network containers; it is for this single-node recipe, not multi-node DDP.

```bash
# Choose bevdepth or bevformer. Reuse the same values in both commands.
MODEL=bevdepth
INFOS=/path/to/new_temporal_infos
WEIGHT=/path/to/resnet50.pth
QUAL=/path/to/new_qualification_directory

torchrun --nnodes=1 --master_addr=127.0.0.1 --master_port=29501 --nproc_per_node=8 -m tasks.detection_3d.common.benchmark \
  --model "$MODEL" --arm gt_virtual --infos "$INFOS" --pretrained "$WEIGHT" \
  --output "$QUAL" --smoke --smoke-steps 20 --stop-after 2
torchrun --nnodes=1 --master_addr=127.0.0.1 --master_port=29501 --nproc_per_node=8 -m tasks.detection_3d.common.benchmark \
  --model "$MODEL" --arm gt_virtual --infos "$INFOS" --pretrained "$WEIGHT" \
  --output "$QUAL" --smoke --smoke-steps 20 --resume "$QUAL/checkpoint_000002"
```

The second invocation restores model/AdamW/per-rank Python, NumPy, torch and CUDA
RNG plus committed coverage. It verifies optimizer update counts, continues at
update three on the original schedule, checks that replacing only historical
images changes BEV features, and evaluates 16 GT validation windows. It never
uses GT test. `qualification.json` is produced only after these steps complete.
This is a finite-update qualification, not a learned mAP benchmark or a guarantee
of bitwise equivalence across devices. Inspect the input/restore/history-response
receipts and the evaluation collection as well as the process exit code.

After reviewing a successful matching eight-rank qualification:

```bash
torchrun --nnodes=1 --master_addr=127.0.0.1 --master_port=29501 --nproc_per_node=8 -m tasks.detection_3d.common.benchmark \
  --model "$MODEL" --arm gt_only --infos "$INFOS" --pretrained "$WEIGHT" \
  --output /path/to/new_gt_run --qualification "$QUAL"
# Launch gt_virtual separately in another new output directory on free resources.
```

The formal gate checks the qualified model, seed, data/code/initial-weight hashes,
window, precision, workers and world size. A qualification that never resumed or
never consumed Virtual does not unlock either arm. Code changes require a new
qualification. Do not modify a code snapshot while its task is running.

Every 2k updates the runner atomically completes a full-state checkpoint, with
per-rank RNG/coverage and a SHA256 of the saved model/optimizer file. Formal
resume requires the latest complete checkpoint in the same run and exactly the
same protocol; extending old schedules or rewinding runs is rejected. Use
`--resume /path/to/run/checkpoint_NNNNNN` with the original arguments. An optional
`--stop-after N` ends at a full-state boundary without running selection/testing.
An interrupted `.incomplete` checkpoint is not silently overwritten; preserve it
and resolve that failed attempt before resumption.

### Validation During Training

All seven shared-runner detectors (BEVDepth, BEVFormer, PolarFormer, SparseBEV,
StreamPETR, BEVDet4D and BEVFormerV2) now validate every 2k updates by default,
immediately after checkpoint completion, then resume the same training process.
Validation uses the full common GT validation set, eight ranks and the model's
unchanged fixed-window predictor. It does not use test data. The 2k-10k points
are supplemental; the formal selection candidate set is unchanged.

`validation_schedule.json` records the schedule; `validation_curve.json` and
`val_NNNNNN/training_validation.json` record completed points. The final selection
loop verifies/reuses these results rather than running inference again. Training
RNG, rank-local buffers and module train/eval flags are restored after validation;
rank-0 buffers are broadcast only within the validation boundary so predictions
match the saved rank-0 checkpoint.

This default implementation shares the training accelerators and pauses updates
while validation runs; it does not overlap training and validation on one device.
For already running frozen campaigns, the separate
[independent validator](../../../docs/detection-independent-validation.md) follows
saved checkpoints without changing or restarting training. Its latest-paired
priority gives current results before historical backlog. Do not deploy changed
common source into a running frozen snapshot. Fresh source still requires a new
matching model qualification before a new formal launch.

Only 12k and later candidates are eligible: 95 per model and arm, through 200k.
Each candidate must prove zero unseen anchors in all used domains. Select maximum
GT val ten-class mAP, ties earliest step, then evaluate common GT test once. All
five phases are merged before computing metrics; no phase-mAP averaging. Every
rank's prediction keys must match its assigned indices, and the merged set must
exactly cover unique domain-qualified anchors. The metric evaluator, not the
model input path, reads GT labels after inference. Complete matching evaluation
receipts can be reused on resume; incomplete/mismatched outputs fail closed.

`manifest.json`, `coverage.json`, `input_rank*_step*.json`, restore receipts,
`performance_*.json`, checkpoint manifests, per-rank predictions, `collection.json`
and `selection.json` capture this protocol. Throughput uses the slowest rank per
update and excludes initial warmup; checkpoint/evaluation time is separate.
Original nuScenes attributes remain unavailable, so NDS/mAAE are not claimed.
