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
make package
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
