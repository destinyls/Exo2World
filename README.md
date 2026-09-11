# Exo2World

[![CI](https://github.com/Huster-YZY/GenieDrive/actions/workflows/ci.yml/badge.svg)](https://github.com/Huster-YZY/GenieDrive/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Occupancy- and box-conditioned multi-view driving video generation on
Wan2.2-Fun-5B-Control.**

Exo2World is the current research extension of GenieDrive in this repository.
It generates synchronized surround-view videos from RGB context, Semantic OCC,
Box Gaussian, and scene-text conditions. The default recipe learns short-range
geometry control at 37 frames, then adapts the model to 81-frame sequences.

[Overview](#overview) | [Installation](#installation) | [Data](#prepare-the-data) |
[Training](#training) | [Inference](#inference) |
[Reproducibility](#reproducibility-and-validation) | [Citation](#citation)

> [!IMPORTANT]
> This repository contains research code, not datasets, base-model weights, or
> trained Exo2World checkpoints. Passing CPU-only CI proves the public code
> contract and lightweight tests; it does not prove paper-level reproduction,
> visual quality, or closed-loop driving performance.

## Overview

```text
GT RGB video       -> Wan VAE -> target latent
Semantic OCC video -> Wan VAE -> OCC side adapter --+
Box Gaussian video -> Wan VAE -> Box side adapter ---+-> Wan Transformer
Scene prompt       -> text encoder ------------------+

multi-view tokens <-> register cross-view attention
```

The public pipeline currently supports:

- four synchronized cameras in the fixed order
  `CAM_FRONT,CAM_RIGHT,CAM_BACK,CAM_LEFT`;
- 1280 x 704 RGB, Semantic OCC, and Box Gaussian conditions;
- independent OCC and Box side adapters (`width=640`, `blocks=8` by default);
- learnable `full_ref` register tokens without a real reference image;
- register cross-view attention every two DiT blocks;
- Prompt-On training with synchronized per-scene text dropout;
- Stage 1 at 37 frames and Stage 2 at 81 frames;
- checkpointed distributed training and checkpoint-specific inference.

For the exact model and tensor contracts, read
[Architecture](docs/architecture.md). For preprocessing invariants and split
rules, read [Data Contract](docs/data-contract.md).

### Training stages at a glance

| Stage | Frames / stride | Trainable components | Purpose |
| --- | --- | --- | --- |
| Stage 1 | 37 / 2 | OCC/Box adapters, `full_ref`, native register cross-view modules, configured LoRA | Learn geometry and view layout |
| Stage 2 | 81 / 1 | LoRA on `self_attn`, `ffn`, and `register_cross_view_block.attn` | Long-sequence temporal adaptation |
| Detail (optional) | 37 / 2 | Low-LR LoRA on `self_attn`, text `cross_attn`, and `ffn` | Experimental appearance ablation |

Stage 2 keeps the Stage 1 structure modules active in the forward pass but
freezes their native parameters. The optional detail stage is not part of the
default recipe and should not be presented as a quality improvement without a
held-out comparison.

## Repository Layout

```text
.
├── occ_rasterizer/              # Gaussian occupancy rasterizer
├── occ_render/
│   ├── config/                  # Wan2.1/Wan2.2 model configuration
│   ├── data_processing/         # Dataset and condition preparation
│   ├── examples/wan2.2_fun/     # Inference entrypoints
│   ├── scripts/wan2.2_fun/      # Training entrypoints
│   ├── tests/                   # Model-side unit tests
│   └── videox_fun/              # VAE, Transformer, pipeline, and data code
├── scripts/                     # Public repository checks
├── tests/                       # Lightweight repository-contract tests
└── docs/                        # Architecture, data, and reproduction docs
```

Local datasets, weights, checkpoints, logs, Slurm jobs, experiment plans, and
developer memory are intentionally excluded from the public source tree.

## Requirements

- Linux
- Python 3.10 or newer
- CUDA-compatible PyTorch for training and GPU inference
- FFmpeg
- NVIDIA GPU memory appropriate for the chosen resolution and frame count
- a separately licensed Wan2.2-Fun-5B-Control checkpoint
- a nuScenes-compatible dataset for the provided preprocessing path

The 5B model and 81-frame recipe are hardware intensive. The documented
default uses eight processes and batch size one per process. Exact memory and
throughput depend on the PyTorch/CUDA stack, attention kernels, and GPU model.

## Installation

Clone the repository and create an isolated environment:

```bash
git clone https://github.com/Huster-YZY/GenieDrive.git
cd GenieDrive
conda create -n exo2world python=3.10 -y
conda activate exo2world
```

Install the PyTorch build recommended for the target CUDA driver first. Then
install the research dependencies and the editable package:

```bash
python -m pip install --upgrade pip
pip install -r occ_render/requirements.txt
pip install -e occ_render
```

Build the CUDA Gaussian rasterizer:

```bash
pip install ./occ_rasterizer/diff-gaussian-rasterization
```

Place the separately obtained Wan2.2-Fun-5B-Control files under a local path,
for example:

```text
occ_render/models/Diffusion_Transformer/Wan2.2-Fun-5B-Control/
```

Model and dataset licenses are independent of this repository. They are not
redistributed here; see [Third-Party Notices](THIRD_PARTY_NOTICES.md).

## Prepare the Data

The production preprocessing route is direct single-frame rendering. It reads
calibration, ego pose, sample ordering, and 3D boxes through the official
nuScenes-compatible API, then writes model-resolution RGB, Semantic OCC, Box
Gaussian, and metadata into one directory.

Expected source layout:

```text
Exo2World-Dataset/
├── gts/
├── samples/
└── v1.0-trainval/
    └── split.json
```

Generate Prompt-On training conditions:

```bash
cd occ_render
python data_processing/prepare_condition_dataset.py \
  --mode single_frame \
  --dataset_path /path/to/Exo2World-Dataset \
  --eval_mode train \
  --final_output_name videos_train_single_frame_occ_box_1280x704 \
  --prompt_mode semantic \
  --camera_names CAM_FRONT,CAM_RIGHT,CAM_BACK,CAM_LEFT \
  --width 1280 \
  --height 704 \
  --coarse_origin -64 -64 -6 \
  --coarse_res 0.1 0.1 0.1 \
  --gaussian_scale 0.08 \
  --gaussian_opacity 0.90 \
  --alpha_threshold 0.15
```

Audit every generated split before training:

```bash
python data_processing/audit_condition_dataset.py \
  --root /path/to/Exo2World-Dataset/videos_train_single_frame_occ_box_1280x704 \
  --meta /path/to/Exo2World-Dataset/videos_train_single_frame_occ_box_1280x704/meta_single_frame_occ_box_prompt.json \
  --min-frames 37 \
  --split-file /path/to/Exo2World-Dataset/v1.0-trainval/split.json \
  --allowed-splits train,val \
  --grid-output /path/to/audits/train_first_frame_grid.jpg
```

The audit automatically checks file existence, decoding, frame counts, camera
order, resolution agreement, split-definition disjointness, and metadata scene
membership. It also saves a first-frame RGB/OCC/Box grid; a human must inspect
that grid before accepting geometric alignment. The legacy `refine_occ005`
accumulation route remains an experimental preprocessing path; its assumptions
are documented in [Data Contract](docs/data-contract.md).

## Training

Run all training commands from `occ_render/`. Paths are supplied as environment
variables so machine-specific locations never enter source control.

### Prompt condition

Prompt conditioning is enabled by using non-empty `text` fields in the metadata.
The public launcher defaults to:

```text
TEXT_DROP_RATIO=0.1
```

This applies dropout once per synchronized multi-view sample: approximately 90%
of samples retain the scene prompt and 10% become unconditional examples for
classifier-free guidance. It does not drop prompts independently by camera.
Keep `--prompt_mode semantic` during preparation and `TEXT_DROP_RATIO=0.1`
during both stages for the documented Prompt-On recipe.

### Stage 1: 37-frame structure training

```bash
STAGE=stage1 \
MODEL_NAME=/path/to/Wan2.2-Fun-5B-Control \
DATASET_NAME=/path/to/videos_train_single_frame_occ_box_1280x704 \
DATASET_META_NAME=/path/to/videos_train_single_frame_occ_box_1280x704/meta_single_frame_occ_box_prompt.json \
OUTPUT_DIR=/path/to/experiments/exo2world_stage1 \
MAX_TRAIN_STEPS=8000 \
CHECKPOINTING_STEPS=500 \
TEXT_DROP_RATIO=0.1 \
bash scripts/wan2.2_fun/train_occ_box_two_stage.sh
```

### Stage 2: 81-frame refinement

```bash
STAGE=stage2 \
MODEL_NAME=/path/to/Wan2.2-Fun-5B-Control \
DATASET_NAME=/path/to/videos_train_single_frame_occ_box_1280x704 \
DATASET_META_NAME=/path/to/videos_train_single_frame_occ_box_1280x704/meta_single_frame_occ_box_prompt.json \
STAGE1_CHECKPOINT_DIR=/path/to/experiments/exo2world_stage1/checkpoint-8000 \
OUTPUT_DIR=/path/to/experiments/exo2world_stage2 \
MAX_TRAIN_STEPS=12000 \
CHECKPOINTING_STEPS=500 \
TEXT_DROP_RATIO=0.1 \
bash scripts/wan2.2_fun/train_occ_box_two_stage.sh
```

`STAGE1_CHECKPOINT_DIR` initializes Stage 2 Transformer and LoRA weights. Stage
2 creates a new optimizer, scheduler, output directory, and step counter; its
`MAX_TRAIN_STEPS=12000` means 12,000 Stage 2 updates, not 12,000 cumulative
updates across both stages.

### Run both stages sequentially

```bash
STAGE=both \
MODEL_NAME=/path/to/Wan2.2-Fun-5B-Control \
DATASET_NAME=/path/to/videos_train_single_frame_occ_box_1280x704 \
DATASET_META_NAME=/path/to/videos_train_single_frame_occ_box_1280x704/meta_single_frame_occ_box_prompt.json \
STAGE1_OUTPUT_DIR=/path/to/experiments/exo2world_stage1 \
STAGE2_OUTPUT_DIR=/path/to/experiments/exo2world_stage2 \
STAGE1_MAX_TRAIN_STEPS=8000 \
STAGE2_MAX_TRAIN_STEPS=12000 \
STAGE1_CHECKPOINTING_STEPS=500 \
STAGE2_CHECKPOINTING_STEPS=500 \
TEXT_DROP_RATIO=0.1 \
bash scripts/wan2.2_fun/train_occ_box_two_stage.sh
```

The wrapper starts Stage 2 only after Stage 1 exits successfully and expects
the final Stage 1 checkpoint to exist.

### Resume an interrupted stage

Use the same output directory and trainable topology for a full-state resume:

```bash
STAGE=stage2 \
MODEL_NAME=/path/to/Wan2.2-Fun-5B-Control \
DATASET_NAME=/path/to/videos_train_single_frame_occ_box_1280x704 \
DATASET_META_NAME=/path/to/videos_train_single_frame_occ_box_1280x704/meta_single_frame_occ_box_prompt.json \
STAGE1_CHECKPOINT_DIR=/path/to/experiments/exo2world_stage1/checkpoint-8000 \
OUTPUT_DIR=/path/to/experiments/exo2world_stage2 \
RESUME_FROM_CHECKPOINT=latest \
MAX_TRAIN_STEPS=12000 \
TEXT_DROP_RATIO=0.1 \
bash scripts/wan2.2_fun/train_occ_box_two_stage.sh
```

`RESUME_FROM_CHECKPOINT=latest` restores model, optimizer, scheduler, sampler,
and global-step state from the highest checkpoint inside `OUTPUT_DIR`. A named
checkpoint such as `checkpoint-5000` is also accepted. Do not use full-state
resume after changing trainable parameter groups. For an intentional topology
change, use `RESUME_MODEL_ONLY=1` and record that the optimizer and scheduler
were rebuilt. LR rebasing is disabled by default; enable
`RESUME_REBASE_LR_SCHEDULER=1` only as an explicit experimental change.

Before any resume, reject zero-byte files and confirm at least the expected
state files are present:

```bash
CHECKPOINT=/path/to/experiments/exo2world_stage2/checkpoint-5000
test -s "$CHECKPOINT/optimizer.bin"
test -s "$CHECKPOINT/scheduler.bin"
test -s "$CHECKPOINT/sampler_pos_start.pkl"
test -s "$CHECKPOINT/transformer/config.json"
find "$CHECKPOINT" -type f -size 0 -print
```

The final `find` command should print nothing. A large checkpoint suffix alone
is not evidence that the checkpoint is complete.

## Inference

Inference must match the checkpoint's camera order, dimensions, condition
prefixes, frame count, cross-view topology, and LoRA targets:

```bash
python examples/wan2.2_fun/predict_occ_side_adapter.py \
  --base_model_path /path/to/Wan2.2-Fun-5B-Control \
  --transformer_path /path/to/checkpoint-12000/transformer \
  --lora_path /path/to/checkpoint-12000/lora.safetensors \
  --condition_dir /path/to/videos_test_single_frame_occ_box_1280x704 \
  --meta_path /path/to/videos_test_single_frame_occ_box_1280x704/meta_single_frame_occ_box_prompt.json \
  --condition_prefix SEMANTIC \
  --box_condition_prefix BOX_GAUSSIAN_NUSC_FRONTNESS \
  --camera_names CAM_FRONT,CAM_RIGHT,CAM_BACK,CAM_LEFT \
  --sample_idx 0 \
  --video_length 81 \
  --height 704 \
  --width 1280 \
  --num_inference_steps 50 \
  --guidance_scale 5.0 \
  --shift 5.0 \
  --dtype bf16 \
  --save_path samples/exo2world_test
```

Inspect the generated `debug_inputs.png` before interpreting model quality. It
must show RGB, Semantic OCC, and Box Gaussian from the same sample and frame.
For checkpoint comparisons, keep sample IDs, prompt, seed, denoise settings,
camera order, and output encoding fixed.

## Reproducibility and Validation

Every formal experiment should preserve the source revision and dirty diff,
environment, GPU/CUDA versions, dataset and split hashes, base-model and
checkpoint hashes, random seed, distributed topology, resolved training
configuration, trainable parameter names, logs, and complete checkpoints. See
[Reproducibility](docs/reproducibility.md) for the full record schema.

Use explicit evidence labels when reporting results:

| Level | What it establishes |
| --- | --- |
| Static validation | Syntax, links, configuration, and repository checks pass |
| Engineering smoke | One real batch or inference sample completes |
| Training validation | Finite losses and complete checkpoints are recorded |
| Held-out evaluation | Fixed test samples and metrics compare checkpoints |
| Paper-level reproduction | Published data, weights, protocol, and evaluator reproduce the result |

Do not describe static validation or a one-sample smoke as model-quality
validation.

Run the public checks before opening a pull request:

```bash
make check
make test-model
make lint
make package
git diff --check
git status --short
```

The lightweight repository checks do not require private data or model weights.
`git status --short` must be empty for a tagged release. Training,
preprocessing smoke tests, and checkpoint inference require the separately
licensed assets and CUDA environment described above.

## Release Scope and Known Limitations

This release provides source code, portable launchers, explicit data/model
contracts, two-stage training configuration, inference, and lightweight tests.
It does not provide:

- Exo2World or nuScenes data;
- Wan2.2-Fun-5B-Control weights;
- trained Exo2World checkpoints;
- an official benchmark/evaluator package or published benchmark table;
- native CARLA coordinate conversion;
- evidence of closed-loop or real-vehicle driving performance;
- a guarantee that another CUDA/software stack is bitwise deterministic.

Outputs are research artifacts and must not be used as safety-certified driving
predictions. Exact reproducibility across different drivers, GPUs, and attention
kernels is not guaranteed; record these differences with every result.

## Contributing and Support

Contributions are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) and the
[Code of Conduct](CODE_OF_CONDUCT.md) before opening a pull request. Use the
[issue tracker](https://github.com/Huster-YZY/GenieDrive/issues) for reproducible
bugs and feature proposals.

Report security vulnerabilities according to [SECURITY.md](SECURITY.md), not
through a public issue. Include the command, resolved configuration, source
revision, environment, and a minimal non-private log excerpt in bug reports.

## Citation

Use the repository's [CITATION.cff](CITATION.cff) through GitHub's **Cite this
repository** action, and cite the upstream GenieDrive, VideoX-Fun/Wan2.2-Fun,
and Gaussian rasterization work used by your experiment. Do not cite a smoke
test as a reproduced research result.

## Acknowledgements

This codebase derives from and extends GenieDrive, VideoX-Fun/Wan2.2-Fun, and
the Gaussian rasterization implementation under
`occ_rasterizer/diff-gaussian-rasterization`. We thank the respective authors
and contributors. Preserve all attribution and component license notices when
redistributing modified versions.

## License

Repository-level original code is distributed under the [MIT License](LICENSE).
The `occ_render` package retains its Apache-2.0 license, and rasterizer/vendor
components retain their upstream terms. Models and datasets are not covered by
the repository license. Review [Third-Party Notices](THIRD_PARTY_NOTICES.md)
before use or redistribution.
