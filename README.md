# Exo2World

[![CI](https://github.com/destinyls/Exo2World/actions/workflows/ci.yml/badge.svg)](https://github.com/destinyls/Exo2World/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/downloads/)
[![Component licenses](https://img.shields.io/badge/licenses-component--specific-yellow.svg)](THIRD_PARTY_NOTICES.md)

**Occupancy- and box-conditioned multi-view driving video generation on
Wan2.2-Fun-5B-Control.**

Exo2World is the current research extension of GenieDrive in this repository.
It generates synchronized surround-view videos from RGB context, Semantic OCC,
Box Gaussian, and scene-text conditions. The default recipe learns short-range
geometry control at 37 frames, then adapts the model to 81-frame sequences.

[Modules](#autonomous-driving-tasks) | [Overview](#overview) | [Installation](#installation) | [Data](#prepare-the-data) |
[Training](#training) | [Inference](#inference) |
[Reproducibility](#reproducibility-and-validation) | [Citation](#citation)

> [!IMPORTANT]
> This repository contains research code, not datasets, base-model weights, or
> trained Exo2World checkpoints. Passing CPU-only CI proves the public code
> contract and lightweight tests; it does not prove paper-level reproduction,
> visual quality, or closed-loop driving performance.

## Autonomous Driving Tasks

Start with the [27-model reproduction index](docs/reproduction/README.md),
[unified data/weight catalog](docs/reproduction/assets.md), and
[independent-validation scope](docs/reproduction/validation.md). They distinguish
public initializers, authorized private assets and unavailable trained packages.

The repository connects video synthesis to planning, detection and occupancy prediction. The modules
have separate environments and entrypoints; they are not a single Python package.

| Task | Implementation and source | Task guide |
| --- | --- | --- |
| Video generation | [VideoGeneration / Occ2Video](tasks/video_generation/occ_render/README.md) | [video_generation/](tasks/video_generation/README.md) |
| E2E driving | DiffusionDrive, SparseDrive-S, MomAD, SSR, LAW, BEV-Planner, GenAD map-free, GaussianAD map-free | [e2e/](tasks/e2e/README.md) |
| 3D object detection | BEVDepth, BEVFormer, BEVFormer v2, PolarFormer, SparseBEV, StreamPETR, BEVDet4D, BEVHeight, BEVHeight++ | [detection_3d/](tasks/detection_3d/README.md) |
| Occupancy prediction | SurroundOcc, TPVFormer, STCOcc, FB-OCC, GaussianFormer, SparseOcc, OccFormer, PanoOcc, COTR, OPUS | [occupancy_prediction/](tasks/occupancy_prediction/README.md) |

Start with the [multi-task release guide](docs/multitask-release.md) for source
availability, isolated dependencies, dataset/weight acquisition and CPU tests.
BEV-Planner/GaussianAD upstream sources and all Occupancy upstream repositories
are acquired separately at pinned revisions; local adapters are included here.

The data flow is `GT/Virtual OCC -> conditions -> generated RGB dataset ->
planning/detection/occupancy prediction`. VideoGeneration also uses real GT RGB as the training target.

Raw recordings enter through [GT/Virtual OCC dataset construction](data_tools/occupancy/README.md),
which reuses an authorized external V2X-Real snapshot rather than duplicating its
algorithms. Restricted source and the labeled static map are separately acquired.
See [module boundaries and release preparation](docs/model-modules.md) for source
provenance, environment isolation, camera conventions, and external assets.

Source lives once under `tasks/<task>/<implementation>/`; see the
[task index](tasks/README.md). Existing `occ_render`, `occ_rasterizer`, `models/*`
and downstream `reproductions/*` command paths remain relative compatibility
symlinks, so the commands below continue to work. Shared benchmark
utilities remain in `scripts/`; cluster launchers are historical operational
tools, not portable installation commands. Do not execute them on an unfamiliar
server or use them to recreate an existing experiment directory.
See [workspace layout](docs/workspace-layout.md) for source, local artifacts,
compatibility paths and the publication boundary.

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
- native 1920 x 1080 RGB, Semantic OCC, and Box Gaussian videos; model input uses an aspect-preserving 1280 x 720 resize followed by an 8-pixel top/bottom center crop to 1280 x 704;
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
├── tasks/
│   ├── video_generation/
│   │   ├── occ_render/          # VideoGeneration: Wan training/inference and preparation
│   │   └── occ_rasterizer/      # Gaussian occupancy renderer and extension
│   ├── e2e/
│   │   ├── diffusiondrive/      # Four-camera diffusion planner
│   │   ├── sparsedrive/         # Map-free two-stage planner
│   │   ├── momad/               # Adapted four-camera map-free planner
│   │   ├── ssr/ law/ bev_planner/ genad/ gaussianad/
│   │   ├── registry.json        # Model and protocol index
│   │   └── batch.py             # Explicit sequential batch planning/execution
│   ├── planning -> e2e          # Legacy path compatibility
│   ├── occupancy_prediction/    # Shared GT/Virtual voxel contract and ten adapters
│   └── detection_3d/
│       ├── common/              # Five-phase infos, adapters and paired runner
│       ├── bevdepth/            # Depth-supervised baseline
│       ├── bevformer/           # V1 baseline and shared V2 upstream source
│       ├── polarformer/
│       ├── sparsebev/
│       ├── streampetr/
│       ├── bevdet4d/
│       ├── bevformer_v2/
│       └── bevheight/ bevheight_plus/
├── data_tools/occupancy/         # GT/Virtual OCC build interface to authorized external source
├── scripts/                     # Dataset tools, benchmark utilities, repository checks
├── tests/                       # Lightweight repository-contract tests
├── docs/                        # Architecture, data, and reproduction docs
├── outputs/                     # Local results, previews and release candidates (ignored)
├── temp/                        # Local configs, staging and verification logs (ignored)
├── local/                       # Archived launchers and source snapshots (ignored)
├── models/                      # Compatibility aliases, not duplicate source
├── occ_render -> tasks/video_generation/occ_render
├── occ_rasterizer -> tasks/video_generation/occ_rasterizer
└── reproductions/               # Legacy aliases and private historical deployment records
```

Local datasets, weights, checkpoints, logs, Slurm jobs, experiment plans, and
developer memory are intentionally excluded from the public source tree.
The older `output/` directory remains local-only. Existing result paths and
model environments are not relocated. Source exports include the reviewed task
modules and relative execution aliases, not local archives. MomAD's sanitized
adapted open-loop source and MIT license are included; historical deployment
snapshots and closed-loop assets are not.

## Requirements

The requirements below apply to VideoGeneration. Use the module-specific guides
for E2E and detection models; do not combine their stacks in one environment.

- Linux
- Python 3.10 for the pinned reproduction recipes
- CUDA-compatible PyTorch for training and GPU inference
- FFmpeg
- NVIDIA GPU memory appropriate for the chosen resolution and frame count
- a separately licensed Wan2.2-Fun-5B-Control checkpoint
- a nuScenes-compatible dataset for the provided preprocessing path

The 5B model and 81-frame recipe are hardware intensive. The documented
default uses eight processes and batch size one per process. Exact memory and
throughput depend on the PyTorch/CUDA stack, attention kernels, and GPU model.

## Installation

Follow the [three-task reproduction quickstart](docs/reproduction-quickstart.md)
for separate environments, public weight downloads, licensed-data requirements
and real accelerator smokes. CUDA and HCU results must be reported separately.
The original broad requirements files are not complete environment lockfiles.

Clone the repository, then create a **new** environment for each task you need:

```bash
git clone --branch codex/e2e-detection-occupancy-20261128 https://github.com/destinyls/Exo2World.git
cd Exo2World
export PYTHON=python3.10
export ENVS="$HOME/venvs/geniedrive"
bash scripts/reproduction/setup_env.sh video "$ENVS/video" cuda
# Optional downstream tasks, each in a separate environment:
bash scripts/reproduction/setup_env.sh planning "$ENVS/planning" cuda
bash scripts/reproduction/setup_env.sh detection "$ENVS/detection" cuda
```

Activate only the required environment. Build the Gaussian renderer when
preparing conditions from raw OCC:

```bash
source "$ENVS/video/bin/activate"
python -m pip install --no-build-isolation --no-deps ./occ_rasterizer/diff-gaussian-rasterization
```

Place the separately obtained Wan2.2-Fun-5B-Control files under a local path,
for example:

```text
occ_render/models/Diffusion_Transformer/Wan2.2-Fun-5B-Control/
```

Model and dataset licenses are independent of this repository. They are not
redistributed here; see [Third-Party Notices](THIRD_PARTY_NOTICES.md).
Our four-camera GT/Virtual datasets and trained OCC/Box adapter weights are not
publicly downloadable from this source release. Public base weights alone do
not reproduce our reported results; the quickstart states each asset's access
boundary and the artifacts that a minimal verification must produce.

## Prepare the Data

For raw V2X recordings -> GT Vehicle / Virtual Ego OCC -> nuScenes-style export,
follow [data_tools/occupancy](data_tools/occupancy/README.md). This upstream data
build is distinct from the OCC-to-image condition processing described below.

For the five GT/Virtual dataset versions, portable archives, and private-only
ModelScope upload preparation, see [Dataset Release Guide](docs/modelscope-datasets.md).
This preparation does not make the datasets publicly available.

The production preprocessing route is direct single-frame rendering. It reads
calibration, ego pose, sample ordering, and 3D boxes through the official
nuScenes-compatible API, then writes RGB, Semantic OCC, Box Gaussian, and
metadata into one directory. The default `native` profile retains 1920 x 1080;
the inference loader resizes those inputs to 1280 x 720 and center-crops to
1280 x 704. Historical checkpoint reproduction instead uses the explicit
`training_1280` profile described below; these two render paths are not
pixel-equivalent and must not be silently interchanged.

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
  --final_output_name videos_train_single_frame_occ_box_1920x1080 \
  --prompt_mode semantic \
  --camera_names CAM_FRONT,CAM_RIGHT,CAM_BACK,CAM_LEFT \
  --width 1920 \
  --height 1080 \
  --coarse_origin -64 -64 -6 \
  --coarse_res 0.1 0.1 0.1 \
  --gaussian_scale 0.08 \
  --gaussian_opacity 0.90 \
  --alpha_threshold 0.15
```

Audit every generated split before training:

```bash
python data_processing/audit_condition_dataset.py \
  --root /path/to/Exo2World-Dataset/videos_train_single_frame_occ_box_1920x1080 \
  --meta /path/to/Exo2World-Dataset/videos_train_single_frame_occ_box_1920x1080/meta_single_frame_occ_box_prompt.json \
  --min-frames 37 \
  --split-file /path/to/Exo2World-Dataset/v1.0-trainval/split.json \
  --allowed-splits train,val \
  --grid-output /path/to/audits/train_first_frame_grid.jpg
```

The audit automatically checks file existence, decoding, frame counts, camera
order, resolution agreement, split-definition disjointness, and metadata scene
membership. It also saves a first-frame RGB/OCC/Box grid; a human must inspect
that grid before accepting geometric alignment. The legacy `refine_occ005`
accumulation package is retained with its own launcher, outside the default
four-camera entrypoint; its assumptions are documented in [Data Contract](docs/data-contract.md).

### Virtual OCC to Conditions

The persistent entrypoint is
[`scripts/prepare_virtual_conditions.py`](scripts/prepare_virtual_conditions.py).
It reuses the same production OCC and Box renderers, not the temporary
experiment launchers. Run from the repository root in the accelerator environment
with the Gaussian rasterizer installed. No training or inference job is launched
by this preparation command.

The supported Virtual export contains `gts/` or `gts.zip`, `samples/`, and
`v1.0-trainval/` or `v1.0-trainval.zip`. Each selected scene must have 81
synchronized frames at 10 Hz and four cameras calibrated at 1920 x 1080. The
OCC contract is the existing 0.1 m ego-frame dataset, not `gts_0.2.zip`.
Pre-generated `*_infos_*.pkl` files are not used.

To exclude all pose-variation candidates from a frozen strict audit and publish
an independent nuScenes dataset, use:

```bash
python scripts/filter_virtual_dataset.py \
  --dataset-path /path/to/virtual_vehicle_nuscenes_full \
  --audit-report /path/to/strict_inventory/report.json \
  --expected-excluded 168 \
  --output-dir /path/to/virtual_vehicle_nuscenes_clean
```

This keeps exact-constant and outside-bounds motion sequences, filters the API,
auxiliary annotations and PKL splits, and copies only retained sample/OCC assets
(both original resolutions when present). Original poses, calibration, labels
and the source dataset stay unchanged. Packaged `samples/LIDAR_TOP.zip` and
training indexes keyed by `sample_token` are supported. The output has no source symlinks or
hardlinks; a `.partial` directory becomes final only after validation. Camera
compatibility blanks remain blanks. The manifest records exclusion lists,
nuScenes SDK checks and file SHA256 readback; filtering alone does not establish
static-background or generation quality.

```bash
python scripts/prepare_virtual_conditions.py \
  --dataset-path /path/to/virtual_vehicle_nuscenes_full \
  --output-dir /path/to/new-virtual-condition-run \
  --eval-mode train \
  --scene-names scene-name-a scene-name-b \
  --condition-profile training_1280 \
  --rasterizer-path /path/to/occ_rasterizer \
  --dry-run
```

Remove `--dry-run` to render. Alternatively, replace `--scene-names ...` with
`--scene-start 0 --num-scenes 3` to select a sorted API range. As in the existing
API index, `train`/`trainval` include train and val, never test; use `--eval-mode
test` explicitly for test scenes. Without a selection, only one scene is
prepared. Custom `--prompt` must be non-empty; the default is the Prompt-On
text used in the verified Virtual samples.

For the historical Stage 2 checkpoint-12000, `training_1280` preserves original
poses and calibration, applies the 2/3 intrinsic scaling and 8-pixel vertical
crop, and rasterizes OCC and Box **directly at 1280 x 704**. It does not render
1920 x 1080 conditions and resize the resulting videos. `--condition-profile
native` instead preserves native-resolution conditions for the native inference
route. Both profiles keep the frozen full-point Gaussian settings; neither uses
point thinning, pose smoothing, static fusion, or an approximate renderer.

The new output directory contains:

```text
condition_manifest.json       # Selection, source/code hashes, command, geometry, status
source_subset/                # Unchanged API tables, selected OCC and camera files
scene000/
  render.log
  condition_receipt.json      # Full decode, dimensions, frame counts, fps and SHA256
  conditions/
    meta_single_frame_occ_box_prompt.json
    SEMANTIC_000000_CAM_FRONT.mp4
    BOX_GAUSSIAN_NUSC_FRONTNESS_000000_CAM_FRONT.mp4
    RGB_000000_CAM_FRONT.mp4
    ...                      # Same three streams for all four cameras
```

Only selected OCC volumes are extracted, not the entire `gts.zip`. Original
API tables are retained so sorted scene indices remain valid. Existing run
directories are never overwritten. Failures retain logs and a `failed` manifest;
use a new output directory for another attempt. `complete` requires all 12
videos per scene to decode fully with exactly 81 frames at the selected size
and 10 fps, and scene/camera/token metadata to match the source selection.

Read-only verification and an OCC/Box overlay for a `training_1280` scene:

```bash
python scripts/prepare_virtual_conditions.py \
  --output-dir /path/to/new-virtual-condition-run --validate-only
python scripts/visualize_occ_box_conditions.py \
  --input-dir /path/to/new-virtual-condition-run/scene000/conditions \
  --metadata /path/to/new-virtual-condition-run/scene000/conditions/meta_single_frame_occ_box_prompt.json \
  --output /path/to/new-local-condition-viewer
```

The overlay is for alignment inspection only: OCC and Box remain separate model
inputs. Virtual `RGB_*` files are API-compatibility images, **not GT or RGB
reference inputs**. Inference must use `--skip_gt_compare` and
`--require_non_empty_prompt`; the historical `training_1280` route also requires
the explicit `--allow_non_native_condition_input` flag to avoid a second
resize/crop. See the complete command in the
[Virtual condition guide](docs/virtual-conditions.md). Shape/hash checks establish
engineering correctness, not photorealism or geometric alignment by themselves.

### Real GT RGB at 1280 x 704

`scripts/export_gt_rgb_dataset.py` creates an independent real-GT dataset using
the same 1920x1080 -> 1280x720 -> center-crop 1280x704 geometry as Virtual RGB.
It updates camera intrinsics, image metadata and infos mirrors, while preserving
poses, 3D annotations, 10 Hz timing, LiDAR and both OCC payload resolutions.
It includes resumable staging, no-overwrite publication and nuScenes-devkit
validation. The source remains unchanged; model-specific training infos must be
rebuilt and must not apply the source crop twice. See the
[GT RGB export guide](docs/gt-rgb-nuscenes.md) for pilot and full export commands.

### DiffusionDrive GT / Virtual Benchmark

The [paired benchmark protocol](docs/diffusiondrive-gt-virtual-benchmark.md)
defines GT-only versus GT+Virtual training with shared GT validation/test sets,
recording-level leakage checks, a coherent native-to-model coordinate adapter,
balanced temporal sampling, and three matched seeds. Its runner preserves
full-state checkpoints, selects models on validation only, and produces a held-out
comparison. Execution status and measured results must be checked separately;
the implementation is not evidence of a performance improvement.

### Virtual RGB Dataset Build

`scripts/build_virtual_rgb_dataset.py` orchestrates read-only 0.1 m OCC/Box
rendering, checkpoint-12000 Prompt-On inference, native JPG saving before MP4
compression, and an independent four-camera, 10 Hz nuScenes-style export.
Camera intrinsics use the historical 1920x1080 -> 1280x720 -> 1280x704 transform
exactly once; poses, extrinsics and 3D annotations are preserved.

Start with `plan` and `pilot --config /path/to/site.json`. The six-scene pilot
covers train/val/test, stationary/moving poses and both camera rigs. Its first
scene runs alone, then remaining scenes use the configured devices. Completed
stages are checked and reused on restart; `full --accept-pilot` is a separate,
explicit visual-acceptance gate. No model retraining is performed.

For full eight-device processing, `scripts/run_virtual_rgb_fleet.py` uses a
global **Condition -> verification -> Video Generation -> export** schedule.
All 840 scene Conditions must finish before any diffusion worker starts.
`node --stage all` transitions automatically; `--stage conditions`,
`seal-conditions` and `--stage generation` allow separate operation. Condition
and RGB completion counts are reported independently. Failed or incomplete
Conditions block inference, and verified prior results can be reused from a
new isolated run without overwriting an active snapshot.

See [the dataset build guide](docs/virtual-rgb-dataset-build.md) for configuration,
recovery, validation and the full output contract. Generated RGB is not GT RGB;
this four-camera export is not a drop-in official six-camera nuScenes benchmark.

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
DATASET_NAME=/path/to/videos_train_single_frame_occ_box_1920x1080 \
DATASET_META_NAME=/path/to/videos_train_single_frame_occ_box_1920x1080/meta_single_frame_occ_box_prompt.json \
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
DATASET_NAME=/path/to/videos_train_single_frame_occ_box_1920x1080 \
DATASET_META_NAME=/path/to/videos_train_single_frame_occ_box_1920x1080/meta_single_frame_occ_box_prompt.json \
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
DATASET_NAME=/path/to/videos_train_single_frame_occ_box_1920x1080 \
DATASET_META_NAME=/path/to/videos_train_single_frame_occ_box_1920x1080/meta_single_frame_occ_box_prompt.json \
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
DATASET_NAME=/path/to/videos_train_single_frame_occ_box_1920x1080 \
DATASET_META_NAME=/path/to/videos_train_single_frame_occ_box_1920x1080/meta_single_frame_occ_box_prompt.json \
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
  --condition_dir /path/to/videos_test_single_frame_occ_box_1920x1080 \
  --meta_path /path/to/videos_test_single_frame_occ_box_1920x1080/meta_single_frame_occ_box_prompt.json \
  --condition_prefix SEMANTIC \
  --box_condition_prefix BOX_GAUSSIAN_NUSC_FRONTNESS \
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

For training-free quality search, add
`--quality_search_plan config/inference_quality_search.json` to
`predict_occ_side_adapter.py`. The model is loaded once, all raw candidates are
preserved, and `quality_report.json` records automatic gating and selection.
Optional `--quality_postprocess_selected` is accepted only when rescoring ranks
the conservative deflickered output above the raw candidate. See
[the detailed inference guide](occ_render/README.md#training-free-candidate-search).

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

All three task entrypoints passed isolated **single-device HCU** checks on
2026-10-16: real updates, checkpoint restoration and predictions, plus native
Gaussian-renderer forward/backward. See the [exact tested scope and environment](docs/reproducibility.md#isolated-accelerator-validation-2026-10-16)
and [commands for a new environment](docs/reproduction-quickstart.md).
This is not full-size training, NVIDIA CUDA validation, or paper reproduction;
custom data and final trained weights are still separately authorized assets.

Run the public checks in an isolated test environment before opening a pull request:

```bash
python3 -m venv .venv-release
.venv-release/bin/python -m pip install -r requirements-dev.txt
make check PYTHON=.venv-release/bin/python
git diff --check
git status --short
```

The lightweight repository checks do not require private data or model weights.
For the full model-side CPU suite, use Python 3.12 and
`requirements-test-model.txt` in a separate environment, then `make test-model`;
see [Contributing](CONTRIBUTING.md). Package the three modules with
`scripts/export_source_release.py` and verify the resulting manifest as described
in the [release guide](docs/model-modules.md#build-a-source-release).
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
[issue tracker](https://github.com/destinyls/Exo2World/issues) for reproducible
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
