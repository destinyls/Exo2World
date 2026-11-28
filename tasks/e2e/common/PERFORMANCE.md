# E2E Training Throughput

The five-model path can overlap exact CPU image decoding with native device
work. It does not change image geometry, histories, targets, loss, precision,
sampling order, batch size or optimizer. Existing qualification runs and frozen
remote runtimes are not modified.

## Integration

`pipeline.training_batches(adapter, data, indices, device, prefetch=2)` yields
native training dictionaries in the supplied index order. One CPU thread per
rank prepares at most two samples ahead. Only deterministic image decoding runs
on that thread; metadata, label construction and device operations remain on
the caller. The adapter declares its exact `TRAIN_FRAME_OFFSETS`. Repeated
padded history frames are decoded once per sample, then cloned before use.

The caller owns sampling and checkpoints: save the **consumed** sample cursor,
not the prefetch cursor. Reconstruct the queue after restoration. Exit the
context manager on errors or early stopping to close the worker cleanly. The
zero-prefetch path preserves synchronous loading.

The other opt-in setting is PyTorch DDP's
`gradient_as_bucket_view=True`. Keep `find_unused_parameters=True` for these
native graphs. Do not enable `static_graph`, change precision, remove losses,
increase batch size or replace native operators as an implicit speed tweak.

## Bounded Measurement

Build a new runtime using the model README and use eight reserved idle devices:

```bash
python -m torch.distributed.run --nproc_per_node=8 --master_port=29755 \
  --module e2e_common.benchmark --infos /absolute/frozen-e2e-infos \
  --output /absolute/performance/model/baseline --mode baseline
python -m torch.distributed.run --nproc_per_node=8 --master_port=29755 \
  --module e2e_common.benchmark --infos /absolute/frozen-e2e-infos \
  --output /absolute/performance/model/prefetch_bucket_view \
  --mode prefetch_bucket_view
python -m e2e_common.performance /absolute/performance/model
```

Both modes use the same native initialization seed, eight-rank global
batch 8, fixed 4 GT + 4 Virtual sequence and LR schedule. This is a bounded
execution comparison, not a formal sampling-policy decision. Identical samples
are read outside timing to warm image and derived-target caches in both modes.
Two warmup updates are excluded; six updates are measured by default. Timing
includes input preparation, backward and optimizer work and uses the slowest
rank's full wall time, not only GPU kernel time. Full validation and checkpoint
qualification are not repeated. No test split or formal weights are used.

Input/sequence identity and per-term loss/gradient differences are reported.
The short numerical comparison uses `rtol=1e-4, atol=1e-5`. A failure is not
silently ignored or fixed by changing the tolerance; it may require a native
baseline replay to distinguish nondeterminism from a regression. A short
throughput improvement is not a guarantee of convergence, long-run equivalence
or the same speed with a different resolution/batch/hardware.

Measurements: 2026-10-21 results (local-only artifact, not distributed).
No formal campaign is launched by this interface.

## Numerical Qualification

For an unresolved model, `e2e_common.numerics` restores registered model state,
buffers, the optimizer and RNG before each of baseline, baseline replay and
prefetch-only trials in one process. It compares the full input dictionary
(including labels), RNG, every loss, parameter gradient and updated parameter.
DDP bucket views are **off** unless explicitly requested. Use a fresh output
directory for each probe:

```bash
python -m torch.distributed.run --nproc_per_node=8 --master_port=29755 \
  --module e2e_common.numerics --infos /absolute/frozen-e2e-infos \
  --output /absolute/numerics/model --steps 2
python -m e2e_common.performance /absolute/numerics/model --numerics
```

The gate exits nonzero if either baseline replay or prefetch fails, or fewer
than two updates were checked. It keeps `rtol=1e-4, atol=1e-5`; matching total
loss alone cannot qualify an optimizer update. `--deterministic-conv`,
`--strict-determinism` and `--trace-stages` are diagnostic settings, not formal
training defaults. Strict determinism can fail on unsupported native kernels;
do not replace that failure with `warn_only=True` and call it a pass.

The corrected BEV-Planner profile passed eight-rank, two-update baseline
replay and prefetch comparisons at the unchanged tolerance, with bitwise
equal losses/gradients/parameters. Its separate eight-update timing pair
also had identical losses and gradient norms (0.379 to 0.266 seconds/update).
GenAD's earlier two-update pass failed at step three. A first-step local
gradient probe isolated fused GRU weight-backward jitter before DDP reduction.
The scoped non-fused GRU profile now passes eight ranks and eight consecutive
updates with bitwise equal losses, gradients and updated parameters in both
baseline replay and prefetch. Its GRU formula, weights, dropout=0, optimizer
and FP32 precision are unchanged. Its separate paired timing also has identical
losses and gradient norms: 1.0421 to 0.7186 seconds/update (31.04% less time),
with the same corrected profile on both sides. GaussianAD's complete ordered
profile now passes eight ranks and four updates per trial with bitwise equal
losses, gradients and parameters; its throughput decision is recorded separately.
These are bounded correctness checks,
not convergence, final accuracy or full-run equivalence. SSR and LAW retain
their previous results and were not rerun.

Use the complete profile: deterministic convolution, strict algorithms,
ordered bilinear input/coordinate derivatives and ordered Conv2d bias sums
for BEV-Planner. GenAD additionally requires ordered deformable-attention
backward and the non-fused GRU profile (`--ordered-gru`). Native model formulas,
loss terms, optimizer, LR, precision and history interpolation are preserved.
Do not enable only the prefetch flag against the old unstable backend profile.

`benchmark --mode prefetch` enables the qualified CPU prefetch-only path;
bucket views remain off. It permits only qualified complete model profiles and requires
eight passing numerical receipts and their source runtime. GenAD's early
two-update receipts are explicitly rejected: GenAD needs the GRU repair and
at least eight complete updates per trial. Model/input/operator source changes invalidate reuse.
GaussianAD requires at least four updates and all seven tested switches:
ordered grid, coalesce, exact sparse FP32, ordered sparse backward, ordered
cross-entropy, ordered DCN, and ordered Gaussian deformable aggregation.
Both timed modes apply exactly the same corrected backend profile:

```bash
python -m torch.distributed.run --nproc_per_node=8 \
  --module e2e_common.benchmark --infos /absolute/frozen-e2e-infos \
  --output /absolute/new-prefetch-result --mode prefetch \
  --numerical-receipts /absolute/passed-eight-rank-numerics \
  --qualified-runtime /absolute/runtime-used-for-that-check
```

Run the paired baseline with `--mode baseline` and the same qualification
arguments. Compare using `e2e_common.performance ROOT --candidate prefetch`.
This interface remains bounded and does not start a formal campaign.

Follow-up: numerical findings (local-only artifact, not distributed).

GaussianAD remains separately gated. Its complete opt-in profile includes
`--ordered-coalesce`, `--exact-spconv`, `--ordered-sparse`,
`--ordered-cross-entropy`, `--ordered-dcn`, `--ordered-grid`, and
`--ordered-gaussian-aggregation`. They preserve summation,
cross-entropy and deformable convolution formulas; shared packages are not
modified. The final aggregation fix preserves the native forward and replaces
atomic feature/location/weight gradient sums with bounded ordered derivatives.
The compact aggregation backward removes only points rejected by the native
strict `(0, 1)` camera visibility mask, before grid-gradient reduction. It
preserves query order, the original 32768-point chunk boundaries, per-level
accumulation, native forward and all visible-point derivatives. This avoids
long zero-contribution edge-pixel segments without deleting Gaussian anchors.
`reference_derivatives` retains the uncompressed implementation as an oracle.
Use `numerics --aggregation-reference-baseline` with the complete GaussianAD
profile to compare that oracle against compact replay/prefetch over four
updates, including every gradient and updated parameter. Source-hash checks
prevent old receipts from qualifying a changed operator.
Sparse pair order and duplicate-anchor gather derivatives are also canonicalized.
Each candidate is compared with the native operator before the full-model check.
Earlier attempts and failed receipts remain preserved. Never
enable a GaussianAD candidate based on a partial receipt or a single loss.
Passing this gate means repeatability and prefetch equivalence under the repaired
profile, not bitwise identity with the old nondeterministic training trajectory.
None of these settings is a formal-training default. Numerical qualification
alone is not evidence of a throughput gain.

The uncompressed GaussianAD reference measured 84.2359 s/update. Stable
visibility compaction measured 38.4981 s/update on the same eight-HCU,
warm-cache, two-warmup/four-measured-step workload: 54.30% less time (2.19x).
The four-update comparison against the uncompressed oracle is bitwise equal
for losses, reduced gradients and updated parameters on all eight ranks;
the first-update local-gradient check is also bitwise equal.
All six timed updates also match retained reference losses and gradient norms.
Peak memory remains 34.01 GiB/rank. This qualifies the opt-in compact operator,
not long-run convergence or accuracy. Input waiting is only 0.5021 s/update,
so remaining prefetch timing was intentionally stopped (1.30% ideal headroom),
and prefetch stays off. No formal training or existing workload was switched.

### Fused Gaussian Level VJP

`gaussian_level_vjp.py` reduces launch and temporary-tensor overhead in the
compact aggregation backward. Its Triton pointwise kernel disables FP fusion;
the feature-gradient kernel visits each stable-sorted pixel segment in the
same sequential order as the previous `torch.segment_reduce`. Native ATen
sampling and channel sums remain unchanged. There are no atomics, tree-sum
substitutions, precision changes or visible-anchor pruning. Query count is a
runtime argument, avoiding JIT recompilation for each visibility count.

This optional path requires Triton in the accelerator environment; it was
tested in the existing HCU environment without changing shared packages.
CPU/non-FP32 helper calls retain the compact reference. The older implementations
remain available as `reference_derivatives` (uncompressed) and
`compact_reference_derivatives` (38.5-second reference).

Use `numerics --aggregation-compact-baseline` with all seven GaussianAD switches
to compare the new VJP directly against the compact reference. The `n21` check
passed on eight ranks: four updates per path have bitwise-identical losses,
reduced gradients and updated parameters, with first-update pre-DDP gradients
also identical. This check does not rerun another model or qualify a formal
training run. The source-hash gate includes the new kernel for GaussianAD,
but does not invalidate unrelated models for an unused Gaussian-only source.

The qualified fused VJP measured **24.5987 s/update**, versus the retained
38.4981-second compact reference: **36.10% less time, 1.565x throughput**.
Both use eight HCU ranks/global batch 8, two warmup and four measured updates.
All six timing updates match input hashes, losses, gradient norms and LR;
peak allocated memory remains 34.01 GiB/rank. Prefetch and bucket views remain
off, with no formal job launched. See
`qualified-fused-aggregation` (local-only artifact, not distributed).

### Packed Sparse Convolution

`ordered_sparse.py` packs only valid pairs while validating and sorting the
existing host copy. The input-index order used by weight-gradient GEMMs,
GEMM shapes, FP32 arithmetic, and kernel-offset accumulation order are unchanged.
`sparse_indexed_add.py` fuses the one-to-one read/add/write into a single
non-atomic kernel; it is only called after both pair axes pass uniqueness and
bounds checks. CPU calls retain the indexed reference operations.

A scoped cache reuses packed indices for unchanged native indice tensors.
It uses weak object identities and tensor version counters, not device pointers;
it is limited to eight entries and 256 MiB. Modified pairs/counts or changed
input/output bounds cause revalidation, and cross-stream reuse waits for the
preparation event. Inference tensors without version counters bypass the cache.

Use `numerics --sparse-reference-baseline` with the complete GaussianAD profile
to compare `_SparseReference` against the packed/fused implementation. Do not
also select an older aggregation baseline: the accepted fused aggregation stays
identical on both sides of this sparse-only comparison. The new kernel is
included in the active-operator source hash gate.

The `n23` eight-rank check passed with zero error in all losses, full reduced
gradients and updated parameters over four updates per path; first-update
pre-DDP gradients also match exactly. With the same two warmup/four timed
updates, the packed sparse profile measured **18.7254 s/update** against the
retained n21 result of 24.5987: **23.88% less time and 1.314x throughput**.
Peak allocated memory fell from 34.01 to 29.95 GiB/rank. All six timing updates
also match inputs, individual losses, gradient norms and LR exactly. Prefetch
and bucket views remain off, and no formal training was launched. See
`qualified-packed-sparse` (local-only artifact, not distributed).

### Device Sparse Pair Preparation

`sparse_pair_plan.py` replaces the large device-to-host pair copy and CPU sorts
with checked integer maps on the accelerator. Integer exchanges detect repeated
input/output rows; invalid indices are masked before any access and reported
before convolution starts. Lexicographic `nonzero` then produces exactly the
same input-sorted pair order as the host reference. The convolution GEMMs,
offset accumulation, FP32 arithmetic, losses and optimizer are unchanged.

Only the small per-offset counts move to the CPU. Dense temporary maps are
limited to 512 MiB; larger layouts and CPU calls retain
`canonical_indices_reference`. The existing bounded, version-aware pair cache
is unchanged. Variable row counts and pair strides are runtime kernel arguments
to avoid compiling a new kernel for every scene's occupancy size.

Use `numerics --sparse-host-plan-baseline` to compare the accepted packed-sparse
host preparation directly with device preparation. This is distinct from
`--sparse-reference-baseline`, which selects the older, unpacked convolution.
Neither flag changes Gaussian aggregation. The device-plan source is part of
the active-operator identity check; an old qualification does not authorize a
changed kernel.

The `n27` eight-rank check passed: all individual losses, full reduced gradients
and updated parameters are bitwise equal to the n23 host-plan path over four
updates, including replay and prefetch. First-update pre-DDP gradients also
match exactly. The 11 captured sparse shapes produced identical canonical
indices, and invalid/duplicate indices, strided/inverse layouts and empty
offsets passed the device checks. This remains a bounded correctness check,
not a formal training or convergence result.

The qualified device plan measured **16.5383 s/update**, versus the retained
18.7254-second n23 result: **11.68% less time and 1.132x throughput**.
Peak allocated memory remains 29.95 GiB/rank. All six timing updates match
inputs, individual losses, gradient norms and LR exactly. Prefetch and bucket
views remain off; no formal run or other model was changed. See
`qualified-device-sparse-plan` (local-only artifact, not distributed).
