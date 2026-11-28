# Training Efficiency

The 2026-10-21 eight-HCU measurements (local-only artifact, not distributed)
cover all six models, including cold derived-cache and cached-input throughput,
device busy counters, and separate native numerical-replay limitations.
The incremental gradient-check measurements (local-only artifact, not distributed)
observe a further 1.24%-6.34% throughput increase against that prefetched baseline,
with exact same-gradient clipping checks on all eight ranks. These are short
measurements, not long-run speed or accuracy guarantees.

The adapters share an exact CPU target reducer and an ordered input pipeline.
These optimizations retain four cameras at 1280 x 704, all model-specific history,
the common occupancy grid, label semantics, native losses, FP32, optimizer and DDP
configuration. They do not choose a formal sampling ratio or launch formal runs.

## Prepared Native Inputs

The 2026-10-25 eight-HCU results (local-only artifact, not distributed)
measure the following gains over the already-prefetched, warmed baseline:

This table is a historical measurement record. FlashOcc was retired from the
maintained integration on 2026-10-26; its original results are preserved.

| Model | Baseline / prepared s per step | Throughput gain | Prepared HCU busy |
| --- | ---: | ---: | ---: |
| FlashOcc | 0.2690 / 0.2345 | +14.69% | 95.0% |
| OccFormer | 1.2054 / 1.0641 | +13.28% | 83.5% |
| PanoOcc | 1.3176 / 1.2301 | +7.11% | 98.2% |
| COTR | 2.2712 / 2.0694 | +9.75% | 97.6% |
| OPUS | 1.6327 / 1.4583 | +11.96% | 96.0% |

On that snapshot, FlashOcc and PanoOcc pass both strict loss/gradient replay
checks. The other three
exceed the existing tolerance even when replaying the unchanged baseline, so
their throughput improvement is not strict numerical acceptance. Retain the
explicit opt-in and these limits; no formal-training defaults are changed.

The earlier same-state replay follow-up (local-only artifact, not distributed)
separates input-path differences from native replay variability. OPUS passes
eight-rank, elementwise loss/gradient/model/optimizer checks from identical
states, plus prepared-input full-state save, independent resume and 16-anchor
evaluation. This does not overturn its failed independent 24-update
gradient-norm replay or establish unchanged long-run accuracy. OccFormer still
fails same-state gradient checks. COTR passes the short same-state comparison
only in the isolated deterministic-convolution control; that control is not a
training default or an accepted speed optimization. Its subsequent 24-update
independent replay still fails both loss and gradient-norm tolerance, including
the unchanged baseline replay. Do not enable that backend switch as a fix.
None of these findings
authorizes changing existing experiments or enabling a formal-training default.

OccFormer, PanoOcc, COTR and OPUS expose deterministic
`loss_inputs(sensor, target, device)` preparation. The optional
`common.prepared_inputs.prepare_training_sample` executes that same code on CPU
inside the existing bounded loader queue: camera/time ordering, image
normalization, real depth projection where applicable, label conversion and
native metadata. Tensor leaves are pinned for nonblocking device transfer by
the training thread. No model forward/backward, augmentation, device computation
or RNG sampling is moved into the loader.

The default path is unchanged. Prepared samples are used once and must not be
mutated after preparation. The adapter, frame ID and target digest are checked
before use. Raw inputs are retained for inspection; consequently prepared
buffers increase host/pinned memory. Keep the default one loader per rank and
at most two queued samples, especially for OPUS's eight frames. This is not
unbounded caching, a larger global batch, mixed precision or shorter history.

```python
from tasks.occupancy_prediction.common.prepared_inputs import prepare_training_sample

def load(item):
    sensor, target = dataset.sensors(item), dataset.target(item)
    return prepare_training_sample(adapter, sensor, target), target
```

`qualify_suite` and `qualify_distributed` accept `--prepared-inputs` explicitly;
the flag is recorded in the full-state qualification contract. Checkpoint state
contains the consumed cursor, not the speculative queue. Resume rebuilds the
queue from that cursor. Existing formal experiments are not changed. Current
formal entrypoints accept OccFormer, PanoOcc, COTR and OPUS, with prepared inputs
authorized only for PanoOcc. Native COTR/OPUS formal training does not promote
the unaccepted deterministic or prepared-input candidates. See [NEW_MODELS.md](NEW_MODELS.md).

The bounded incremental benchmark is:

```bash
python -m tasks.occupancy_prediction.tools.benchmark_suite \
  --root /absolute/path/to/new-prepared-input-attempt \
  --upstream /absolute/path/to/pinned-upstream \
  --infos /absolute/path/to/frozen-five-phase-infos \
  --reference-grid /absolute/path/to/accepted-code/common/grid.py \
  --models occformer panoocc cotr opus --experiment prepared-inputs
```

All three variants already use ordered prefetch, warm derived-target caches and
the accepted finite-gradient clipping helper. They retain the same input order,
random initialization, RNG, FP32, AdamW, LR and DDP settings. Each runs 24 updates,
excluding the first four. `baseline_replay` repeats the unchanged baseline before
`prepared`, so the primary comparison is against a warmed baseline, not an old
synchronous loader. Every rank checks the first actual prepared native-device
kwargs against the original path byte for byte, and verifies synchronized model
parameters after each variant. Host/pinned allocation and preparation remain in
the timed input pipeline; equivalence hashing is outside the measured steps.

`summarize_performance` reports both unchanged-path timing variation and the
prepared comparison. Its throughput flag requires at least 2% lower step time
than **both** baseline measurements. The separate strict-acceptance flag also
requires both replay and prepared loss/gradient trajectories to pass the existing
tolerance; a speedup alone is not numerical acceptance. Native loss/gradient-norm
replay variability is retained separately; exact inputs do not prove bitwise
deterministic native atomic operators. Do not present device busy percentage as
achieved FLOPS, or a short benchmark as guaranteed full-run speedup.

### Same-State Diagnosis

Use `--experiment prepared-replay --models occformer cotr opus` with the same
suite arguments and a new output directory to reproduce the bounded diagnosis.
After two warmup updates, four paired points each restore model parameters and
buffers, optimizer and Python/NumPy/Torch/device RNG before baseline,
unchanged-baseline replay and prepared-input execution. All eight ranks compare
actual input values and layouts exactly, every gradient/model/optimizer tensor
element with `rtol=2e-4, atol=1e-5`, and predictions on the same 16 GT anchors.
Only the baseline branch advances to the next point. No tolerance is relaxed.

ATen traces include DDP buffer broadcasts and reducer/allocation bookkeeping;
their operation counts are diagnostic, not a native-graph equality criterion.
The first frozen diagnosis receipt included those counts in its combined flag.
The follow-up summary retains that raw receipt and reports numerical acceptance
separately, requiring input/RNG equality and all elementwise/prediction checks.

`--deterministic-convolutions` is an explicit benchmark-only control for
`prepared-replay` or `prepared-inputs`. Both reference and candidate then use
`cudnn.benchmark=False, cudnn.deterministic=True` in that subprocess. This does
not make all operators deterministic: the tested HCU stack has no strict
deterministic implementation for 3D grid-sampling and trilinear-upsampling
backward. Fixed-input repeated backwards demonstrated variation, including
operators present in the native model traces. This identifies a source of
variation, not a quantitative attribution of every training discrepancy.
Neither the backend control nor the diagnosis changes formal configuration.

### Ordered-Operator Diagnosis

`--deterministic-resampling --fresh-variants` is restricted to isolated
`prepared-inputs` benchmarks for OccFormer, COTR and OPUS. It is **not a formal
training profile or an accepted performance default**. Each of the three
24-update variants starts in its own process with the same initialization,
sample order, LR and eight-rank layout. This excludes reused DDP reducers and
native process caches as an explanation for a between-variant difference.

The scoped diagnostic keeps native sampling/interpolation forwards and uses
ordered segment reductions for sampling input gradients, analytic coordinate
gradients and separable transpose interpolation for interpolation backwards.
Strict deterministic algorithms remain enabled, including native indexing
backwards; unsupported operations raise instead of falling back to warnings.
The baseline bilinear ATen forward is called explicitly because PyTorch's strict
mode otherwise selects a numerically different forward decomposition. These
scoped substitutions include checkpoint recomputation and are removed on exit.

Run `tools.verify_resampling` in the isolated runtime before a model comparison.
It checks exact native forwards, native/CPU gradient parity at the unchanged
`rtol=2e-4, atol=1e-5`, and three bitwise repeated backwards. An operator pass is
not a model pass. The fresh-process model receipt separately retains loss and
gradient-norm trajectories and final parameter hashes. It does not establish
continuous optimizer-state equality or long-run accuracy. This reference
implementation can be substantially slower; numerical acceptance alone is not
permission to enable it as a speed optimization.

The earlier ordered-operator follow-up (local-only artifact, not distributed)
passes all 20 HCU operator cases and OPUS's fresh-process eight-rank 24-update
comparison: loss and gradient norms are exact, as are final parameters. However,
the prepared reference takes 5.5583 s/step versus the earlier native profile's
1.4583 s/step, so it is not promoted as a default optimization. COTR still fails
continuous replay despite a passing same-state point. OccFormer's roughly
17.91 s/step reference was stopped for cost before continuous acceptance; it is
not a numerical pass. Default adapters and formal runs remain unchanged.

The subsequent fused diagnostic adds `--fused-resampling` only to these bounded
benchmarks. It fuses grid corner construction and gather/weighted segment sums,
retains stable key ordering, disables FP fusion, and avoids materializing the
full edge-by-channel contribution tensor. Interpolation has a sparse separable
gather candidate. Triton caches are container-local and rank-isolated, not on
shared storage. FP32 and the original tolerances remain unchanged.

COTR's real native backward captures identify `ms_deform_attn_backward`'s
`grad_value` as the first observed differing output; the other two outputs in
those captures agree. `--ordered-attention` retains native forward and native
location/attention-weight derivatives, replacing only the value accumulation.
This is a scoped diagnostic, not a formal adapter patch. The 16 captured cases
pass native-gradient parity and exact repeated execution. `--compare-fused`
and COTR's `--compare-ordered-attention` compare complete gradients, model and
optimizer states against the unfused reference before running fresh trajectories.

Fresh trajectory receipts now also hash final gradients, BN/other buffers,
optimizer and RNG per rank, outside timing. Missing endpoint evidence in older
receipts must not be described as an endpoint pass. Endpoint equality does not
establish equality at every intermediate update or unchanged full-run accuracy.
Results and remaining speed gates are recorded in the
fused diagnostic report (local-only artifact, not distributed).
No candidate becomes a training default merely by beating the slow reference:
compare net throughput against the original native path as well.

The earlier v9 fused COTR candidate passes the fresh eight-rank, 24-update comparison after
the value-gradient fix; OPUS passes the same checks. Their prepared timings are
4.9343 and 2.6349 s/step, respectively, versus earlier native measurements of
2.0694 and 1.4583 s/step. Thus neither is promoted as a speed optimization.
OccFormer drops to 2.8716 s/step from the much slower ordered reference, but its
independent replay still exceeds tolerance from gradient norm at update 4 and
loss at update 5. It is neither a numerical pass nor a default optimization.
The report separates operator parity, same-state comparisons, continuous replay
and net performance. Its endpoint acceptance is
computed from complete per-rank hashes, not just a successful process exit.

The v11 follow-up identifies OccFormer's remaining variation in native DCNv1
input backward. `--ordered-dcn` (OccFormer and fused diagnosis only) preserves
native forward, offset and weight derivatives and replaces only the input VJP.
`tools.verify_deform_conv` checks eight captured first-step inputs before model
comparison. `--compare-ordered-dcn` adds the same-state model gate. All three
models then pass three independent eight-rank, 24-update trajectories, including
exact endpoint hashes. The original update-4 OccFormer divergence is absent in
this bounded test, not a claim about 100K accuracy.

The v11 prepared times are OccFormer 2.7047, COTR 4.8851 and OPUS 2.8783 s/step.
OPUS regresses against v9; none is near the earlier native times, so these are
still diagnostic candidates, not default performance profiles. A separate v12
strided-coordinate experiment lowers OPUS's four-step baseline from 3.0715 to
2.6642 s/step, but its endpoint hashes differ from v11. Its short loss/norm
comparison meets the original tolerance; full tensor/continuous equivalence is
not established. It was not promoted or used for a 24-step candidate comparison.
The installed resampling kernels remain v11; v12 is retained in its isolated
source snapshot and package and can be selected by a diagnostic-only hook.
See the report's latest section for both successful
correctness checks and failed or incomplete performance gates.

Activation checkpointing, BatchNorm behavior, global batch and precision are
deliberately unchanged. Some native backbones train BatchNorm statistics;
disabling recomputation can change those buffers and is not a free throughput
switch. Larger batches, checkpoint-policy changes or mixed precision require
their own configuration and numerical validation, rather than silently changing
the experimental baseline.

## Pending Kernel Candidate Validation

October 25, 22:26 UTC+8: diagnostic-only `stride-tree-cf` now writes the existing
CHUNK16 segment reduction directly into contiguous NCHW/NCDHW output. The
installed kernel, stable ordering, arithmetic and formal defaults are unchanged.
Targeted checks: 50 passed, 14 hardware skips, Ruff passed. HCU validation is
pending. The v23 package has 134 files and SHA256
`51d4b5572487a1391469e074dfd5ac0b1e6e14850e9b71ccb3d48c03bbf22e09`.
Two bounded SSH attempts failed (banner timeout, then 90-second timeout);
deployment to `kernel_candidates_v13_node164/opus_channel_first_v23` is unknown.
No launch command was sent. On reconnect, inspect deployment/status/processes
before any retry. The prepared `run_v23.py` only gates synthetic layout cases,
real four-step VJPs, same-state/16-anchor equivalence and one untraced prepared24
timing; it cannot promote the candidate. Independent full-state/fresh replay
and net-speed acceptance are still mandatory. Do not repeat old passed gates.

October 25, 22:01 UTC+8: v18 captured the first actual failing rank0 COTR dot.
Eight of 1000 outputs exceed tolerance; all eight installed values match an
ordered FP32 cumulative sum exactly. The tree result is closer to a diagnostic
FP64 sum, but FP64 is not a replacement acceptance reference. Highest matmul
precision and TF32 disabled were recorded. Capture and CPU analysis are retained
under `cotr_matching_capture_v18`; numerical rejection remains a rejection.

The v19 diagnostic `matching_dot_ordered` retains voxel-order FP32 additions,
transposes costs for coalesced loads and skips only zero entries of validated
binary masks. Its real-capture micro gate includes preprocessing in timing,
requires the installed FP32 reference to repeat exactly, and checks all outputs
and candidate repeats. `cotr_matching_ordered_v19` has exited zero: all 1000
outputs and repeats are bitwise equal, but 300.706 ms versus 82.458 ms fails the
local speed objective. Do not promote or repeat it. The next bounded candidate
prefetches 32 indices/values while adding them in unchanged order, rather than
changing the reduction tree; local tests do not establish its HCU result.
No formal path calls either kernel. The separate `opus_profile_v20` two-four-step
operator queue has completed both phases with exit zero. Matched convolution
backward shapes rise from 91.24 to 324.02 ms and from 19.54 to 201.48 ms;
six large `[32,64,4,176,320]` layout copies cost about 237 ms in the candidate.
The channels-last output allocation followed by a whole-volume channels-first
copy in `segment_input_gradient` is a concrete next diagnostic target, not a
validated optimization. The v21 fixed-32 prefetch matching micro gate failed
at compilation because this server's Triton has no `tl.gather`. Independent v22
uses a one-row mask selection instead, retaining addition order. Do not rerun
v21. V22 now passes all 1000 real-dot values and repeats bitwise, but costs
399.773 ms versus 82.458 ms installed, slower even than v19. Stop tuning this
ordered-dot branch after these two unsuccessful speed candidates; do not launch
their full-model gates. Preserve the installed matching implementation and move
to the concrete whole-output-copy hotspot. Convolution algorithm changes, if
attempted, still need isolated original-tolerance and full-state gates rather
than simply disabling determinism or changing the reference.
Profile timings cannot serve as speed acceptance. Subsequent snapshots must
reuse existing numerical gates only when their relevant code remains unchanged.

October 25, 21:45 UTC+8: the matched `.164` OPUS native run has completed
successfully at **1.46198 s/update**, versus stride-tree **2.43520 s/update**:
**+66.57% step time / -39.96% throughput**. The eight-rank data, initialization,
source and optimizer controls match, excluding the intentionally controlled
determinism implementation flags. Reuse the passed v14 full-state/replay gates,
but do not promote it or repeat this native reference: net speed still fails.

Both v15 COTR whole-update profiles completed. Large-K skinny BMMs in the
Hungarian mask cost and some 3D convolution backward kernels are real hotspots;
the geometric-transform BMM is unchanged. Do not sum overlapping CPU/ATen/device
profile rows or call profiling latency throughput. The diagnostic v16 two-pass
FP32 matching dot passes six synthetic real-shape cases, exact repeats and
synthetic assignments, reducing about 82 ms/dot to 0.76-2.81 ms on the large
shapes. This does not establish real matching equivalence or model throughput.

The opt-in `benchmark_pipeline --trace-matching-dot` is COTR-only and bounded
to four isolated deterministic updates. It intercepts only matching einsums
inside the already-detached assignment operation, compares raw dots and final
costs at the unchanged tolerance, and requires exactly identical assignment
indices and labels. It leaves loss gradients outside matching untouched,
restores the original instance methods on exit, and marks throughput unusable.
The independent snapshot is `cotr_matching_real_v17`. Its real-data trace failed
at the first focal-cost dot on all eight ranks, despite the synthetic cases
passing. Original-tolerance rejection is retained; no assignment/state/replay
or speed acceptance follows from it. Do not repeat this unchanged candidate.
Local-only follow-up records the first failing rank0 operands and elementwise
tolerance ratios for offline diagnosis; deploy it only as a new snapshot.
Passing a future matching trace alone cannot replace full-state/replay and
net-speed gates.
The following paragraphs retain historical progress; their pending native/profile
items have now been resolved as above. Formal defaults remain unchanged.

October 25, 21:26 UTC+8 follow-up: `followup_v14` on `.164` uses the explicit
OPUS `stride-tree` profile. Its FP32 channel reduction preserves the installed
tree while avoiding whole-image channels-last copies. Eight synthetic cases
with real observed shapes/strides, four real updates (96 coordinate VJPs per
rank), and the same-state/16-anchor gate pass. Both 24-update trajectories have
finished; all 32 rank/capture full-state comparisons pass the original tolerance,
including exact RNG. Three fresh-process 24-step runs also pass with zero LOSS
and gradient-norm differences and bitwise-equal per-rank endpoints. Uninstrumented
prepared time is 2.4352 s/update (baseline/replay: 2.6437/2.6480). The runner has
finished; a matched native reference is still required for net-speed acceptance.
Do not restart `run_v14.py` or promote this candidate yet.

COTR's timed resampling/attention backward paths account for only about 25 ms
per update, not the measured 2.8067 s gap to native. A separate `cotr_profile_v15`
snapshot adds `benchmark_pipeline --profile-update`: exactly four updates, only
rank0's warmed fourth update is profiled, with compact operator/shape/CPU/device
summaries. The mode excludes concurrent trace/state/resampling instrumentation
and marks its receipt `throughput_usable=false`. Profile native and deterministic
paths only after the existing v14 device work ends (now started sequentially).
Defaults are unchanged;
do not attribute the gap to convolutions or another operator before measuring it.

The last successful read confirms the v15 native profile was running; two later
SSH banner timeouts prevented final readback. Do not infer completion or retry
unknown launches blindly. The matched OPUS native helper is prepared locally,
but dispatch is unverified. Read its command/exit receipts before any launch.
The existing heartbeat follows these independent outputs; no formal defaults
have been changed. A compact v14 summary is retained with the report.

Update at October 25, 20:46 UTC+8: the isolated v13 checks on the user-assigned
node `.164` have finished. COTR fixed-segments passes its real-capture and
same-state gates, plus all eight ranks' exact endpoints and scalar trajectories
over three fresh 24-step runs (prepared: 4.8826 s/update). A matched native
reference completed at 20:54 on the same node: 2.0759 s/update, with identical
eight-rank inputs and experiment controls. The candidate adds 135.20% step time
and fails net-speed acceptance; do not promote it. OPUS stride passes the single
same-state gate but fails the independent full-state comparison from step 2;
do not rerun or promote this unchanged candidate. Cached IR confirms a changed
channel-reduction layout, which is the next repair target. Detailed evidence is
in `outputs/occupancy_prediction/fused-resampling-20261025/README.md`.

Node `.125` remains outside this validation allocation. Existing defaults,
frozen snapshots, tolerances (`rtol=2e-4`, `atol=1e-5`) and results are unchanged.
The following sequence describes acceptance for new candidates; reuse completed
gates when their code and inputs have not changed.

Three explicit, non-formal profiles are now available in `benchmark_pipeline`,
`benchmark_suite` and `diagnose_prepared_replay`:

- `--kernel-profile stride --kernel-root <code_strided_v12>` loads only the
  coordinate VJP from that immutable snapshot, verifying its manifest hash.
  It does not overwrite or silently promote the installed v11 kernel.
- `--kernel-profile stride-tree` selects the new diagnostic-only coordinate VJP
  with an explicit installed-order reduction. It takes no external kernel root;
  only OPUS is allowed. The same full-state and speed gates still apply.
- `--kernel-profile fixed-segments` is limited to ordered-attention COTR.
  Stable `sort` and fixed-size `searchsorted` boundaries replace dynamic
  `unique/counts/cumsum`. The CHUNK16 reduction order is unchanged and every
  output voxel has one writer, including empty segments. Dense empty segments
  may still cost more; speed is a hypothesis until measured on HCU.

Minimal sequence once a dedicated node is available:

1. Freeze one new adapter snapshot for both reference and candidate commands.
   Retain the existing `code_strided_v12` snapshot as the OPUS kernel root.
   Use the established static localhost eight-rank launcher and runtime; do not
   overwrite any historical source directory or reuse a completed output path.
2. For OPUS, one four-update `benchmark_pipeline` run with `--single-variant
   baseline --steps 4 --warmup 1 --kernel-profile stride --kernel-root <v12>
   --trace-coordinate-reference <v11>` records the first unequal coordinate VJP
   on identical inputs, shape/stride and elementwise error. This is a diagnostic
   trace, not a timing result. Inputs/forward/value-VJP remain unchanged.
3. Run the existing same-state/16-anchor gate with `--compare-fused` and the
   candidate profile. COTR additionally requires `--compare-ordered-attention`.
   Inspect `strict_same_state`; process exit alone is not acceptance.
4. For OPUS, compare separate installed/stride **24-update** runs from the same
   new adapter snapshot, with identical `--single-variant baseline --steps 24
   --warmup 4 --capture-state-steps 1 2 4 24`. Keep the original prepared-input,
   deterministic-convolution, deterministic-resampling and fused flags. Each
   rank saves full tensors plus RNG/LR/sampler cursor, rather than hashes alone.
   Run `tools.compare_kernel_states --reference <installed-output> --candidate
   <stride-output> --reference-profile installed --candidate-profile stride
   --steps 1 2 4 24 --output <new-comparison.json>`. Missing ranks/states or changed
   source/data/input/LR are rejected. Only the explicitly selected kernel differs.
5. Run `tools.benchmark_attention_segments --captures <fused_v7/cotr> --output
   <new-attention.json> --profile` on the existing real COTR captures. It checks
   native/installed elementwise parity, exact repeats and alternating whole-VJP
   latency. The separate operator profile identifies CPU/device overhead without
   treating instrumentation time as end-to-end speed.
6. Only passing candidates proceed to `benchmark_suite --fresh-variants` with
   their profile, the unchanged 24-update/4-warmup protocol, and **no tracing or
   full-state capture**. All three fresh branches must use identical kernel and
   manifest identities. Keep this within-candidate replay separate from the
   cross-kernel numerical comparison; do not relax `combine_fresh_variants`.

`compare_kernel_states` evaluates every element at explicit capture points,
not unrecorded intermediate states. It reports near-zero failures instead of
hiding them behind norms or endpoint hashes. State captures contain trusted
Python RNG serialization: load only files produced by these isolated tools.
Captures stay in the remote diagnostic output directory, not source or local
datasets. At most four capture steps per rank are permitted.

Capture/trace receipts have `throughput_usable=false`; the performance summarizer
rejects them. Even an uninstrumented within-candidate throughput pass is not
net-speed acceptance against the preserved native reference. Do not promote a
candidate until same-state, full-state, continuous replay and net speed all pass.
Local tests alone are not evidence that an HCU candidate has passed those gates.

## Supported Controls

- `aggregate_native` builds bounded per-voxel histograms instead of repeatedly
  scanning the fine grid for every class. Occupied-majority, smaller-ID tie breaks,
  all-free blocks and unknown labels are unchanged.
- `OccupancyDataset(..., target_cache=Path(...))` optionally caches the exact
  derived uint8 targets in a separate writable directory. Source path, size,
  modification/change time, inode, data identity and grid contract identify the
  cache entry. Arrays carry SHA256 checksums; malformed entries fail closed.
  Atomic replacement prevents partial reads. Original datasets are never written.
  Optional-cache write errors warn and return the computed valid target, so a full
  cache disk does not itself interrupt training. Source errors and invalid cache
  reads are not silently ignored.
- `ordered_prefetch(plan, load, workers=1, ahead=2)` overlaps deterministic CPU
  loading with the current device update, preserving order. The queue is bounded;
  exceptions propagate and threads join on exit. There are no worker device calls
  or random augmentations. The default is one CPU loader per rank, not an unbounded
  thread pool. Eight-history-frame inputs use more host memory than current-only
  inputs; increase concurrency only after measuring memory and shared-storage load.
- `qualify_distributed` enables this loader by default and accepts
  `--input-workers`, `--prefetch-ahead` and optional `--target-cache`. Setting
  `--input-workers 0` restores synchronous loading. It records data wait and total
  step time separately from the historical update-only `seconds` field.

The plan must be produced by the existing sampler without changing its policy.
Persist the **consumed** sampler cursor with a checkpoint, not the number of
speculatively prefetched inputs. On resume, discard the old queue and rebuild from
that cursor. The bounded qualification uses an explicit fixed plan and preserves
Python/NumPy/Torch RNG in the training process. Do not put random augmentation in
the background callback without an explicit per-sample RNG contract.

The derived target contains 640,000 bytes per anchor, approximately 0.61 MiB plus
the small NPZ header. Caches are optional and created lazily; this interface does
not preconvert the full dataset. Source archives must remain present to validate
identity. Any future change in target semantics must change the grid contract or
cache version. A manually altered cache is not a replacement for source data.

## Bounded Eight-Device Measurement

Use the same isolated-container environment as [qualification](README.md).
Keep a frozen, previously accepted `common/grid.py` as the reference implementation:

```bash
python -m tasks.occupancy_prediction.tools.benchmark_suite \
  --root /absolute/path/to/new-performance-attempt \
  --upstream /absolute/path/to/pinned-upstream \
  --infos /absolute/path/to/frozen-five-phase-infos \
  --reference-grid /absolute/path/to/accepted-code/common/grid.py
```

Each model starts four times from the same in-memory initialized model and fresh
AdamW state, using the same eight-rank input plan and RNG seeds. Each variant runs
eight updates; the first two are excluded from throughput. Variants are:

1. `baseline`: reference reduction and synchronous loading, no derived cache.
2. `baseline_replay`: unchanged baseline again, to measure native replay variability.
3. `prefetch_cold`: fast reduction, ordered prefetch and first-time cache creation.
4. `prefetch_cached`: same prefetch with those derived targets already cached.

The benchmark requires exact per-anchor target hashes and consistent frame/index
order, first-input/model/RNG fingerprints, and finite gradients. It separately
records loss/gradient-norm agreement (`rtol=2e-4`, `atol=1e-5`) without relabeling a
failed numerical check as a pass. On the tested HCU path even the unchanged
baseline replay exceeds this tolerance despite matching initial fingerprints.
Thus a completed throughput receipt is **not numerical-trajectory qualification**
or an accuracy claim. Both control and optimized numerical differences remain
in the receipt; no backend precision or numerical tolerance is changed for speed.
The eight-step balanced plan is qualification coverage, not a formal GT/Virtual
sampling decision. No profiling weights are used for subsequent experiments.

`receipt.json` reports mean per-step slowest-rank end-to-end latency, global
samples/second, data wait, update time and peak allocated device memory. Update
time includes adapter preprocessing, host-to-device copies, computation and DDP
communication; it is **not** a pure kernel or communication profile. The baseline
and optimized cases retain the same per-step finite-gradient checks.

`*.devices.jsonl` samples all visible DRM `gpu_busy_percent` counters every 0.5 s.
Restrict utilization summaries to the timed post-warmup windows. Missing counters
mean unavailable, not idle. This is instantaneous device busy time, not achieved
FLOPS, memory bandwidth, VRAM occupation or proof of training quality.

These are short, fixed-order measurements. First-time imports/native compilation,
model initialization, checkpoint I/O, validation and full-epoch cache coverage are
outside steady-step timing. OS page-cache effects and longer-run variation remain;
do not extrapolate a short warm-cache speedup to an entire formal run without a
representative sustained measurement. Higher utilization alone is not the goal:
compare samples/second under unchanged scientific settings.

## Gradient Validation

`common.gradients.checked_clip_grad_norm` retains PyTorch's L2 norm reduction and
gradient scaling, using `error_if_nonfinite=True` to reject NaN/Inf before scaling.
It also rejects absent or zero-norm gradients. A finite positive global L2 norm
implies that all participating gradients are finite, so the old per-parameter
`isfinite(...).all()` host waits are redundant. Loss validation is still required
before backward; neither optimizer, precision nor DDP communication is changed.
This helper targets the existing dense-gradient, full-replica DDP path, not a
sharded optimizer or a different norm definition.
Both `qualify` and `qualify_distributed` use the shared helper. Saved state,
optimizer/scheduler configuration and resumption rules are unchanged; previous
frozen qualification receipts still describe their own recorded source revision.

The separate incremental benchmark compares this check against the **already
prefetched, warm-target-cache** pipeline:

```bash
python -m tasks.occupancy_prediction.tools.benchmark_suite \
  --root /absolute/path/to/new-update-check-attempt \
  --upstream /absolute/path/to/pinned-upstream \
  --infos /absolute/path/to/frozen-five-phase-infos \
  --reference-grid /absolute/path/to/accepted-code/common/grid.py \
  --experiment gradient-checks
```

Each arm starts a fresh eight-rank process, runs 24 updates and excludes the first
four from throughput. Derived targets are populated before measurement. On the
optimized arm's first backward, both clipping implementations run on copies of
the **same real gradients**; every rank must have exactly equal norms and clipped
gradients. This check is outside the timed interval. CPU regression additionally
compares AdamW parameter/state updates and NaN/Inf/missing/zero/overflow rejection.

`tools.summarize_update_checks` requires successful exits, complete eight-rank
records, matching data/code/input/initial-state identities and the exact-clipping
proof. Independent-process loss/norm trajectory differences are reported
separately with the original tolerance, not hidden or converted into a pass.
`gradient_check_clip_host_seconds` includes pending device work and host waits;
it is not a kernel-only profile. Initialization, cache population, checkpointing
and evaluation remain outside this short steady-step measurement.
Per-step JSON printing is also outside the recorded update interval.
