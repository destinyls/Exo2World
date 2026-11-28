# Exo2World Video Pipeline

This directory contains the Wan2.2-Fun-Control data, training, and inference
implementation used by Exo2World. Start with the repository-level
[README](../../../README.md) and the [architecture document](../../../docs/architecture.md).

## Module Boundary

This is the **VideoGeneration / Occ2Video** module, physically stored in
`tasks/video_generation/occ_render/`. The root `occ_render/` and
`models/VideoGeneration/` aliases point here; all names access the same files.
Downstream planning and detection have separate [task directories](../../../README.md)
and environments. The renderer is a sibling under `../occ_rasterizer/`; the
nested `occ_rasterizer/` link preserves historical execution paths.

| Layer | Maintained source |
| --- | --- |
| Video Transformer and cross-view registers | `videox_fun/models/wan_transformer3d.py` |
| OCC/Box side adapters | `videox_fun/models/wan_occ_adapter.py` |
| VAE and text encoding | `videox_fun/models/wan_vae.py`, `wan_text_encoder.py` |
| Generation pipeline | `videox_fun/pipeline/pipeline_wan2_2_fun_control.py`, `pipeline_wan_fun_control.py` |
| Training loop | `scripts/wan2.2_fun/train_control.py` |
| Checkpoint-specific inference | `examples/wan2.2_fun/predict_wan22_fun_control_occ_box.py` |
| Condition geometry and rendering | `data_processing/refine_occ005/`, `../occ_rasterizer/` |
| Virtual RGB dataset orchestration | `../../../scripts/build_virtual_rgb_dataset.py`, `../../../scripts/run_virtual_rgb_fleet.py` |

The default generator camera order is FRONT, RIGHT, BACK, LEFT. Downstream
adapters use explicit channel names and may reorder views; never reuse positional
indices without the associated calibration. Native conditions are 1920 x 1080;
the training-matched model input is resize to 1280 x 720, then center-crop to
1280 x 704. Generated dataset intrinsics must reflect that same transform.

Base weights, Stage 1/2 checkpoints and datasets are external assets. The
[component notices](../../../THIRD_PARTY_NOTICES.md) also describe the renderer's
research-only license; the repository MIT license does not override it.

## Supported Public Entrypoints

| Task | Entrypoint |
| --- | --- |
| Prepare RGB/OCC/Box conditions | `data_processing/prepare_condition_dataset.py` |
| Prepare archived/unpacked Virtual OCC/Box conditions | `../../../scripts/prepare_virtual_conditions.py` |
| Visualize training-profile OCC/Box overlays | `../../../scripts/visualize_occ_box_conditions.py` |
| Audit a condition dataset | `data_processing/audit_condition_dataset.py` |
| Stage 1/2 training | `scripts/wan2.2_fun/train_occ_box_two_stage.sh` |
| Direct training configuration | `scripts/wan2.2_fun/train_occ_box_prompt_side_adapter.sh` |
| Check VAE reconstruction ceiling | `scripts/wan2.2_fun/audit_vae_roundtrip.py` |
| Inference | `examples/wan2.2_fun/predict_occ_side_adapter.py` |

Cluster-specific Slurm jobs, storage paths, and experiment IDs are not public
entrypoints.

## Installation

Start with the [independent environment and asset guide](../../../docs/reproduction-quickstart.md).
The 2026-10-16 isolated HCU smoke passed real training, exact-step full-state
resume, four-camera decoding and separate native renderer checks; see the
[tested scope](../../../docs/reproducibility.md#isolated-accelerator-validation-2026-10-16).
This reduced five-frame test does not certify full-size Stage 1/2 training.
It supplies Python 3.10 application pins, separate CUDA/vendor installation,
the immutable base-model revision, dataset availability and real smoke commands.
The broad upstream `requirements.txt` is retained for provenance; prefer
`requirements-reproduce.txt` for this pipeline. From the repository root:

```bash
PYTHON=python3.10 bash scripts/reproduction/setup_env.sh video /new/venvs/video cuda
/new/venvs/video/bin/python tasks/video_generation/occ_render/smoke.py --help
```

CUDA recipes and vendor HCU runtimes have different binary dependencies. A
successful HCU smoke does not certify a clean NVIDIA rebuild. Build the Gaussian
extension separately before generating conditions from raw OCC; prepared-video
inference does not test the renderer. No remote experiment environment should
be upgraded in place.

The default model configuration is:

```text
config/wan2.2/wan_civitai_5b.yaml
```

The upstream base model must be obtained separately and passed through
`MODEL_NAME` or `--base_model_path`.

## Data Preparation

The default `native` profile retains the native 1920 x 1080 resolution.
The inference loader converts native conditions at model input: it applies an
aspect-preserving 2/3 resize to 1280 x 720, then center-crops 8 pixels from the
top and bottom to obtain 1280 x 704. Normal inference rejects condition videos
that were already resized. Historical training-compatible reproduction uses
`--condition_profile training_1280 --width 1280 --height 704`: OCC/Box are
rasterized directly with transformed intrinsics, and RGB uses the corresponding
cover-resize/crop. Inference on this explicit profile requires
`--allow_non_native_condition_input`; it must not resize/crop those videos again.
Direct target rasterization and resizing a native Gaussian video are not
pixel-equivalent.

```bash
python data_processing/prepare_condition_dataset.py \
  --mode single_frame \
  --dataset_path /path/to/Exo2World-Dataset \
  --eval_mode train \
  --final_output_name videos_train_single_frame_occ_box_1920x1080 \
  --camera_names CAM_FRONT,CAM_RIGHT,CAM_BACK,CAM_LEFT \
  --coarse_origin -64 -64 -6 \
  --coarse_res 0.1 0.1 0.1 \
  --width 1920 \
  --height 1080
```

The output metadata must declare one consistent camera order and reference RGB,
Semantic OCC, and Box Gaussian for every camera. Validate it before training:

```bash
python data_processing/audit_condition_dataset.py \
  --root /path/to/conditions \
  --meta /path/to/conditions/meta_single_frame_occ_box_prompt.json \
  --min-frames 37 \
  --split-file /path/to/Exo2World-Dataset/v1.0-trainval/split.json \
  --allowed-splits train,val \
  --grid-output /path/to/audits/train_first_frame_grid.jpg
```

The command verifies split membership and writes a grid for manual geometric
alignment review. Passing the command does not by itself certify visual
alignment; inspect the saved grid before training.

See [Data Contract](../../../docs/data-contract.md) for required fields and split
rules.

### Virtual Exports

Use the persistent Virtual entrypoint from the repository root:

```bash
python scripts/prepare_virtual_conditions.py \
  --dataset-path /path/to/virtual_vehicle_nuscenes_full \
  --output-dir /path/to/new-virtual-condition-run \
  --scene-names scene-name-a \
  --condition-profile training_1280 \
  --rasterizer-path /path/to/occ_rasterizer
```

It selects 81-frame sequences, extracts only their OCC volumes from `gts.zip`
(or copies unpacked volumes), preserves all source poses/calibration/API tables,
and calls `data_processing/prepare_condition_dataset.py` for each scene. A
`complete` manifest is written only after all four RGB/OCC/Box streams pass full
decode, frame/fps, metadata and checksum checks. RGB in this Virtual workflow is
explicitly not GT or a reference input; use `--skip_gt_compare` for inference.
Use `--dry-run` for a read-only source/command check and `--validate-only` to
recheck a completed run without a GPU. See
[Virtual Conditions](../../../docs/virtual-conditions.md) for profiles, output layout,
inference and local visualization commands.

## Two-Stage Training

The wrapper resolves common defaults and prints the effective stage topology
before launching `train_control.py`.

### Common Defaults

```text
TRAIN_MODE=control
FIX_SAMPLE_HEIGHT=704
FIX_SAMPLE_WIDTH=1280
NUM_CAMERA_VIEWS=4
MIXED_PRECISION=bf16
TRAIN_BATCH_SIZE=1
NUM_PROCESSES=8
OCC_SIDE_WIDTH=640
OCC_SIDE_NUM_BLOCKS=8
BOX_SIDE_WIDTH=640
BOX_SIDE_NUM_BLOCKS=8
ENABLE_CROSS_VIEW_ATTN=1
CROSS_VIEW_ATTN_MODE=register
CROSS_VIEW_ATTN_EVERY_N=2
REGISTER_CROSS_VIEW_USE_GATE=0
ENABLE_VIEW_EMBEDDING=0
FINETUNE_TYPE=lora
LORA_RANK=32
LORA_ALPHA=64
LORA_DROPOUT=0.05
```

### Stage 1

```text
VIDEO_SAMPLE_N_FRAMES=37
VIDEO_SAMPLE_STRIDE=2
GRADIENT_ACCUMULATION_STEPS=2
FREEZE_SIDE_ADAPTERS=0
TRAIN_LEARNABLE_FULL_REF=1
TRAIN_CROSS_VIEW_NATIVE=1
LORA_TARGET_NAME=self_attn
```

```bash
STAGE=stage1 \
MODEL_NAME=/path/to/Wan2.2-Fun-5B-Control \
DATASET_NAME=/path/to/train-conditions \
DATASET_META_NAME=/path/to/train-conditions/meta_single_frame_occ_box_prompt.json \
OUTPUT_DIR=/path/to/experiments/stage1 \
MAX_TRAIN_STEPS=12000 \
CHECKPOINTING_STEPS=500 \
bash scripts/wan2.2_fun/train_occ_box_two_stage.sh
```

### Stage 2

```text
VIDEO_SAMPLE_N_FRAMES=81
VIDEO_SAMPLE_STRIDE=1
GRADIENT_ACCUMULATION_STEPS=1
FREEZE_SIDE_ADAPTERS=1
TRAIN_LEARNABLE_FULL_REF=0
TRAIN_CROSS_VIEW_NATIVE=0
LORA_TARGET_NAME=self_attn,register_cross_view_block.attn,ffn
LORA_SKIP_NAME=side_adapter,register_cross_view_block.ffn
STRICT_LORA_ONLY_TRAINABLES=1
```

```bash
STAGE=stage2 \
MODEL_NAME=/path/to/Wan2.2-Fun-5B-Control \
DATASET_NAME=/path/to/train-conditions \
DATASET_META_NAME=/path/to/train-conditions/meta_single_frame_occ_box_prompt.json \
STAGE1_CHECKPOINT_DIR=/path/to/experiments/stage1/checkpoint-8000 \
OUTPUT_DIR=/path/to/experiments/stage2 \
MAX_TRAIN_STEPS=8000 \
CHECKPOINTING_STEPS=500 \
bash scripts/wan2.2_fun/train_occ_box_two_stage.sh
```

`TRAIN_CROSS_VIEW_NATIVE=0` freezes native register cross-view weights but keeps
the module active in the forward pass. Stage 2 updates its attention through
LoRA.

### Optional Detail Ablation

`STAGE=stage_detail` freezes structure control and trains LoRA on
`self_attn,cross_attn,ffn`. It is maintained for controlled experiments, not as
the default quality-improvement claim. Use held-out data to determine whether it
helps.

## Inference

```bash
python examples/wan2.2_fun/predict_occ_side_adapter.py \
  --base_model_path /path/to/Wan2.2-Fun-5B-Control \
  --transformer_path /path/to/checkpoint/transformer \
  --lora_path /path/to/checkpoint/lora.safetensors \
  --condition_dir /path/to/test-conditions \
  --meta_path /path/to/test-conditions/meta_single_frame_occ_box_prompt.json \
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

Do not override LoRA targets, cross-view settings, or learnable `full_ref`
topology without matching the checkpoint. The predictor reads compatible values
from checkpoint metadata when available.

### Training-Free Candidate Search

The side-adapter predictor can load the model once, generate several inference
candidates, reject corrupt outputs, and promote the strongest candidate without
changing any model weight:

```bash
python examples/wan2.2_fun/predict_occ_side_adapter.py \
  --base_model_path /path/to/Wan2.2-Fun-5B-Control \
  --transformer_path /path/to/checkpoint/transformer \
  --lora_path /path/to/checkpoint/lora.safetensors \
  --condition_dir /path/to/test-conditions \
  --meta_path /path/to/test-conditions/meta_single_frame_occ_box_prompt.json \
  --condition_prefix SEMANTIC \
  --box_condition_prefix BOX_GAUSSIAN_NUSC_FRONTNESS \
  --sample_idx 0 \
  --video_length 81 \
  --height 704 \
  --width 1280 \
  --fps 10 \
  --dtype bf16 \
  --save_path samples/exo2world_quality_search \
  --quality_search_plan config/inference_quality_search.json \
  --quality_postprocess_selected
```

The default plan compares the baseline, two nearby CFG values, and one alternate
seed. It scores flow-compensated temporal residuals, edge stability, detail,
exposure, Semantic OCC alignment, and Box Gaussian alignment. The selected
per-camera videos remain at `sample_XXXXXX/CAM_*.mp4`; raw candidates and their
resolved parameters are retained under `quality_candidates/`, while
`quality_report.json` records all metrics and gates.

`--quality_postprocess_selected` applies conservative global color deflicker and
mild sharpening, then rescoring chooses between the raw and postprocessed
variants. `--quality_use_gt_reference` is an explicit oracle diagnostic and is
recorded in the report; do not use that mode for an independent benchmark.

For an existing candidate set, use
`data_processing/select_inference_candidate.py` with a JSON manifest instead of
rerunning inference. This route improves selection and temporal presentation,
but does not claim to repair severe model-level topology errors.

## Checkpoint and Input Audits

Before interpreting results:

1. Confirm checkpoint shards are complete and non-empty.
2. Confirm missing/unexpected key reports are understood.
3. Inspect `debug_inputs.png` for RGB/OCC/Box alignment.
4. Decode every per-view output and verify frame count.
5. Compare checkpoints with the same sample, seed, prompt, denoise schedule, and
   guidance.

## Tests

CPU utility, scheduler, geometry and nuScenes export tests, from the repository
root in a separate Python 3.12 environment:

```bash
python3.12 -m venv .venv-release-model
.venv-release-model/bin/python -m pip install -r requirements-test-model.txt
make test-model PYTHON=.venv-release-model/bin/python
```

ComfyUI is an optional integration, not part of this source edition. Importing
`occ_render` without that extension returns empty node mappings; an installed
extension's dependency errors are not suppressed.

Full preprocessing and training smokes require licensed data, model weights,
CUDA, and the Gaussian rasterizer extension.
