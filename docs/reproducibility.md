# Reproducibility

## Evidence Levels

Use the following labels when reporting results:

1. **Static validation**: syntax, configuration, and repository checks pass.
2. **Engineering smoke**: one real batch or sample completes successfully.
3. **Training validation**: a recorded run produces finite losses and complete
   checkpoints.
4. **Held-out evaluation**: fixed test samples and metrics compare checkpoints.
5. **Paper-level reproduction**: published protocol, dataset version, weights,
   and evaluation suite reproduce the reported result.

Do not describe levels 1 or 2 as model-quality validation.

## Isolated Accelerator Validation: 2026-10-16

The [reproduction quickstart](reproduction-quickstart.md) was exercised in new
containers and three separate Python environments, using authorized real data
and read-only initialization assets. Existing experiment environments, source,
data, checkpoints and running jobs were not modified.

| Component | Actual check | Result |
| --- | --- | --- |
| VideoGeneration | Real Wan2.2 5B and Stage 1 adapters; update 1, full-state resume to exactly update 2; four-camera inference | Passed; finite losses 0.358404 / 0.431140; 32 LoRA tensors checked for a finite update; four 448 x 256 RGB videos each decoded to 5 frames |
| Gaussian renderer | Fresh native build; semantic-feature and color-only forward/backward | Both passed; 264 nonzero pixels and finite nonzero color gradients in the 64 x 64 operator test |
| DiffusionDrive | Native deformable aggregation; two updates with fresh model/optimizer/scheduler/RNG restoration between them; validation prediction | Passed; finite losses 36.771183 / 29.461061; both parameter updates observed; one prediction with 59,967 finite numeric elements |
| BEVFormer | GT update, fresh model/optimizer/RNG restoration, Virtual update; temporal prediction | Passed; finite losses 27.370165 / 25.558737; six validation predictions; oracle-box evaluator sanity check passed |

Video used seed 43, five frames, two denoise steps, Prompt-On and constant LR.
Planning and detection used seed 0 and single-device batches; planning's smoke
scheduler decays each step, while detection uses constant LR. These are bounded
engineering checks, **not** the formal schedules. The oracle score uses perfect
ground-truth boxes and is not BEVFormer's learned detection performance.

All checks used Linux x86_64, Python 3.10.12, BW/HCU 64 GiB and HIP 6.3.25405.
Video used vendor PyTorch 2.5.1; planning/detection used vendor PyTorch 2.7.1,
NumPy 1.23.5, MMCV 1.7.2 and math SDPA. The host-provided base image IDs were:

```text
video:  sha256:09822e7616a3f9794284341aee19e1dfd531c2d2cb58168a40b14fcf818fdf9a
legacy: sha256:a951dccd09a262ff7ef7c7104c272cba1bc7d88023fd3711b7c0337b4934b97f
```

The new MMCV wheel SHA-256 is
`fadcfd98b99476d875ece1fec444c048d457652867178ce35c1b42e9ac3f97c4`.
These vendor binaries are not bundled or promised to be publicly downloadable.
The isolated environments expose only explicitly recorded framework binaries
from those images, not their complete system site-packages.

The checks found and fixed two source defects: color-only Gaussian backward
read absent semantic features, and the video trainer could enter another epoch
after reaching its step limit. Native two-mode renderer tests and an exact-step
resume test cover these fixes. Dependency/loader compatibility is documented in
the quickstart, rather than silently changing existing campaigns.

Raw receipts, resolved dependency lists, source hashes and logs are retained
under the local `outputs/source-reproduction-20261016/` artifact directory;
they are not included in the source-only distribution. Each documented smoke
produces its own receipt for a new user to inspect.

This validation does **not** establish full-resolution 37/81-frame training,
Stage 1-to-Stage 2 transfer, multi-GPU resume equivalence, video fidelity,
paper metrics, or NVIDIA CUDA compatibility. No trained result is inferred
from two updates. Public release of the custom datasets/final weights remains
a separate licensing and distribution requirement.

## Required Experiment Record

Every training run should preserve:

```text
experiment/
├── resolved_config.env
├── environment.txt
├── dataset_manifest.json
├── trainable_parameters.json
├── source_revision.txt
├── logs/
└── checkpoint-N/
```

At minimum record:

- Git commit and dirty diff hash;
- Python, PyTorch, CUDA, driver, GPU, and dependency versions;
- model and checkpoint paths plus SHA-256 fingerprints;
- dataset metadata and split hashes;
- random seed and distributed world size;
- batch size, gradient accumulation, and effective global batch;
- optimizer, learning rates, scheduler, warmup, precision, and clipping;
- frame count, stride, camera order, resolution, and preprocessing parameters;
- trainable module names and parameter counts;
- cross-view, side-adapter, prompt, and LoRA configuration.

## Determinism

Set and record seeds for Python, NumPy, PyTorch, CUDA, and distributed samplers.
Exact bitwise reproducibility is not guaranteed across CUDA, driver, attention
kernel, or hardware changes. Report those changes instead of assuming identical
outputs from a shared seed.

## Checkpoint Validation

Before resume or inference:

1. Reject zero-byte and incomplete shards.
2. Verify all expected Transformer shards exist.
3. Inspect LoRA metadata and target-module topology.
4. Confirm side-adapter and cross-view keys load as expected.
5. Use model-only resume when optimizer groups no longer match.
6. Decode a fixed sample before starting a long job.

The highest step number is not sufficient proof that a checkpoint is complete.

## Inference Protocol

Checkpoint comparisons must share:

- the same held-out sample IDs;
- identical conditions and prompt;
- identical seed;
- identical denoise steps, shift, and guidance;
- identical frame count, FPS, and output encoding;
- identical camera order and visualization layout.

Save both synchronized surround outputs and per-view videos. Quantitative
metrics should be accompanied by the metric implementation, dependency version,
and aggregation rule.

## Public Release Checklist

Before publishing a release:

```bash
python scripts/check_open_source_readiness.py
python -m unittest discover -s tests -v
python -m unittest discover -s occ_render/tests -v
make lint
git diff --check
git status --short
```

The final command must produce no output for a tagged source release.

Then verify on a CUDA machine:

1. `prepare_condition_dataset.py --help` and a one-scene preprocessing smoke.
2. Dataset audit on the produced metadata.
3. One-step training with the documented launcher.
4. Checkpoint save and model-only reload.
5. One held-out inference sample with all four views.

Weights and datasets must be distributed only under their own licenses.
