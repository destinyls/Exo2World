# Original Three-Task Reproduction Recipes

This page preserves the original VideoGeneration, DiffusionDrive and BEVFormer
smoke recipes. For all 27 E2E/Detection/Occupancy integrations, native-resolution
workflows and the current acquisition index, start at
[the per-model reproduction guide](reproduction/README.md). These historical
smoke commands do not replace the newer model-specific formal protocols.

Use the **whole source release**, not an isolated task subfolder: dataset
conversion and experiment utilities live in `scripts/`. Each task has its own
Python environment and plugin namespace. Never install these packages into a
running experiment's environment. Commands below run from the repository root
unless a `cd` is shown. All output directories must be new.

## What Is Available

| Asset | How to obtain it | What it reproduces |
| --- | --- | --- |
| Model and adapter source | This source release, including all three task directories | Implementations and data conversion |
| Wan2.2-Fun-5B-Control | [Alibaba-PAI model repository](https://huggingface.co/alibaba-pai/Wan2.2-Fun-5B-Control) | Base video model, **not** trained OCC/Box adapters |
| SparseDrive Stage 1 and four DiffusionDrive anchors | Upstream releases; download command below | Planning initialization, **not** our final GT/Virtual checkpoints |
| ImageNet ResNet-50 | PyTorch model download; command below | Detection backbone initialization |
| Original nuScenes | Registered download from [nuScenes](https://www.nuscenes.org/nuscenes) under its own terms | Original six-camera benchmark data, not the custom four-camera dataset |
| Four-camera GT Vehicle and Virtual RGB | Obtain an authorized copy from the dataset owner | This repository's adapted GT/Virtual experiments |
| OCC supervision and prompts | Authorized source dataset and its matching `gts`/metadata | OCC/Box rendering and video training |
| Exo2World Stage 1/2 and our downstream final weights | Obtain from the experiment owner, or train using the supplied code | Exact experiment inference and reported results |

There is currently **no public download URL in this release** for the custom
GT/Virtual datasets or trained Exo2World adapters. Do not interpret an internal
server path as a public distribution channel. A source release plus public base
weights is not enough to reproduce our paper metrics. Do not substitute NAVSIM
DiffusionDrive weights for the nuScenes implementation. Follow each upstream
license; the Gaussian renderer's research-use terms are separate from the
repository license.

## Independent Environments

Linux x86_64 and Python 3.10 are required by these recipes. Install OS build tools
(`build-essential`, `python3.10-dev`, `python3.10-venv`, `git`, `ffmpeg`, `libgl1`,
`libglib2.0-0`) and the accelerator driver/toolkit first. CUDA extension builds
need a **devel** image/toolkit, not a runtime-only image.

| Task | CUDA recipe | Application dependencies |
| --- | --- | --- |
| VideoGeneration | PyTorch 2.5.1 / torchvision 0.20.1, CUDA 12.1 | `tasks/video_generation/occ_render/requirements-reproduce.txt` |
| DiffusionDrive | PyTorch 1.13.1 / torchvision 0.14.1, CUDA 11.7; MMCV 1.7.2 | `tasks/e2e/diffusiondrive/requirements-reproduce.txt` |
| BEVFormer | Same legacy framework pair, separate venv | `tasks/detection_3d/bevformer/requirements-reproduce.txt` |

These are version-pinned **application recipes**, not universal GPU lockfiles.
The CUDA recipes have not been exercised on NVIDIA hardware in this validation.
CUDA and HCU binary wheels are not interchangeable. The legacy MMCV CUDA wheel
index is built for torch 1.13.0; OpenMMLab's 1.13.x compatibility is used here.
See [MMCV 1.x installation](https://mmcv.readthedocs.io/en/v1.7.2/get_started/installation.html).
Do not upgrade to MMCV 2.x / MMDetection 3.x / a modern pip MMDetection3D.
The bundled MMDetection3D source supplies BEVFormer V1 imports.
The legacy environments retain NumPy 1.23.5, as required by DiffusionDrive's
dataset code; NumPy 1.24+ removes aliases used by that implementation.

```bash
export PYTHON=python3.10
export ENVS="$HOME/venvs/geniedrive"
bash scripts/reproduction/setup_env.sh video "$ENVS/video" cuda
bash scripts/reproduction/setup_env.sh planning "$ENVS/planning" cuda
bash scripts/reproduction/setup_env.sh detection "$ENVS/detection" cuda
```

The script refuses an existing environment, constrains the chosen PyTorch pair,
runs `pip check`, and records `resolved-packages.txt` and `environment.json` in
that environment. The latter exercises a real device gradient and, for legacy
models, compiled MMCV focal-loss forward/backward. It is **not** a model smoke.

On HCU, start a **new** container from a compatible vendor image, source
`/opt/hyhal/env.sh`, and replace `cuda` with `vendor`. The installer exposes only
the image's torch/torchvision/Triton/flash-attn distributions through explicit symlinks in
a new venv, recorded in `vendor-binaries.json`. It does **not** inherit the entire
system site-packages or modify those binaries. Other dependencies install into
the new venv. This is not a PyPI-only framework rebuild: the exact vendor image
remains a required binary dependency. Set `PYTHON` to the image's Python 3.10.
Set `MMCV_WHEEL` only to a wheel
built for that exact torch/DTK/Python combination; otherwise the installer builds
MMCV from source. Preserve image digest, driver/DTK version, build log and wheel
checksum. The script never replaces vendor torch with a CUDA wheel.

Two packaging/compiler fixes are explicit and recorded. Decord 0.6.0's Linux
`py3-none` wheel contains a stale CPython 3.6 tag in its internal `WHEEL` file;
the installer corrects only that tag and its RECORD entry in the private venv,
and writes `decord-metadata-repair.json`. Its ctypes library is unchanged and
must still pass actual video decoding. The HCU MMCV source build applies
`mmcv-1.7.2-hip-half.patch`, giving CARAFE's half-precision shuffle an explicit
native-half cast, and records source/patch/wheel hashes under `mmcv-build/`.
Neither workaround modifies a system package or an existing environment.

The legacy HCU planning/detection smoke explicitly selects PyTorch **math-SDPA**:
the vendor base image does not bundle a matching FlashAttention library. This
is the GPU attention implementation, not the deformable-aggregation reference
fallback. Native MMCV and planning aggregation remain mandatory. The chosen
backend is recorded; do not infer numerical equality with a different attention
backend or change an existing formal campaign to match this smoke.

Run one task per process with only that task's `PYTHONPATH`. Allocate a free
device using the scheduler or container device controls. On a shared machine,
setting a visibility variable alone does not reserve a device.

The isolated HCU checks on 2026-10-16 used Python 3.10.12, a BW device with
64 GiB memory and HIP 6.3.25405. Video used vendor PyTorch 2.5.1 with its matching
FlashAttention binary; planning and detection used vendor PyTorch 2.7.1, math
SDPA and a newly compiled MMCV 1.7.2 wheel, in separate virtual environments.
The images were supplied by the host administrator and are not redistributed
with this repository. Match the framework/toolkit binaries before reusing a
native wheel; these HCU results do not validate the CUDA recipes above.

## Assets and Data

### Public Initialization Assets

```bash
python3 scripts/reproduction/fetch_assets.py --task planning --output "$HOME/assets/dd-init"
# Or only ResNet-50 for detection:
python3 scripts/reproduction/fetch_assets.py --task detection --output "$HOME/assets/bev-init"
```

The planning download contains `sparsedrive_stage1.pth`,
`resnet50-19c8e357.pth`, and `kmeans/` with det/map/motion/plan arrays.
`download_receipt.json` records HTTPS source URLs, byte counts and SHA-256.
The four small anchors are checked against pinned digests from an actual
upstream download. The receipt records content, not a publisher-signed checksum. Keep it with
your experiment and compare it before reuse. Only load trusted `.pth` and `.pkl`
files; legacy PyTorch/pickle formats can execute code while loading.
The legacy ResNet-50 archive cannot be loaded by PyTorch 2.6+'s default
`weights_only=True`. For reviewed official/own files, the downstream smokes
accept `--trust-legacy-checkpoints`; this enables legacy loading **only in that
process** and records the decision. Do not use the flag with untrusted files.

```bash
"$ENVS/video/bin/huggingface-cli" download alibaba-pai/Wan2.2-Fun-5B-Control \
  --revision b8bc1a65ab71d054ba4636dc0dac104aa4df2686 \
  --local-dir "$HOME/assets/Wan2.2-Fun-5B-Control"
```

Do not silently replace this 5B Control model with Wan 1.3B/14B, another Control
variant, or a final adapter checkpoint. Keep the snapshot revision and file
hashes. The trained Stage 1/2 directory must include its Transformer config,
all weight shards and matching LoRA metadata; full-state resume additionally
requires optimizer, scheduler, RNG and sampler state.

### Four-Camera Data

For the adapted downstream tasks, an authorized dataset has the following form:

```text
gt_vehicle_nuscenes_1280x704/          virtual_vehicle_nuscenes_rgb/
  v1.0-trainval/                       v1.0-trainval/
    scene.json, sample.json, ...         scene.json, sample.json, ...
    split.json                          split.json
  samples/<CAM_...>/*.jpg              samples/<CAM_...>/*.jpg
  ... matching LiDAR and annotations ...
```

The tables, RGB paths, poses and transformed intrinsics must describe the same
frames. See [data contract](data-contract.md) and
[Virtual RGB export](virtual-rgb-dataset-build.md). The custom four-camera/10 Hz
keyframe-only schema is **nuScenes-style**, not a drop-in replacement for the
official six-camera/sweep protocol. All paths in the converted infos must resolve
on the machine running the model. Regenerate infos after moving a dataset; do not
reuse someone else's absolute-path pickle.

```bash
"$ENVS/planning/bin/python" scripts/diffusiondrive_benchmark_data.py \
  --gt /data/gt_vehicle_nuscenes_1280x704 \
  --virtual /data/virtual_vehicle_nuscenes_rgb \
  --output /data/new-canonical-infos
```

This produces `gt_train.pkl`, `gt_val.pkl`, `gt_test.pkl`, `virtual_train.pkl`,
`mixed_train.pkl` and split/preparation receipts. It uses recording/time-aware
split checks and changes native LiDAR +X-forward into model +Y-forward for
labels, poses, extrinsics and points together. Do not rotate canonical infos a
second time. BEVFormer's adapter accepts these same canonical infos. Never fit
anchors or select checkpoints on the test set.

For VideoGeneration, prepare synchronized GT RGB, OCC and Box Gaussian videos
with prompts using the [VideoGeneration guide](../tasks/video_generation/occ_render/README.md#data-preparation).
Native conditions are 1920 x 1080; the default model transform is resize to
1280 x 720 then center-crop to 1280 x 704. The explicit `training_1280` render
profile is different: it rasterizes directly at transformed intrinsics and
requires the diagnostic non-native-input flag at inference. Do not mix profiles
or resize already transformed calibration twice. Virtual RGB is not GT for
video-generator supervision.

## Real Minimal Accelerator Checks

The smokes use real models and authorized real data. They deliberately run only
a few updates and predictions. A pass does not establish convergence, exact
recovery of a multi-rank campaign, visual fidelity or paper/leaderboard metrics.
Run sequentially on a reserved device; do not execute inside the existing
experiment environment. Each command refuses an existing output directory.

### VideoGeneration

```bash
"$ENVS/video/bin/python" tasks/video_generation/occ_render/smoke.py \
  --base-model "$HOME/assets/Wan2.2-Fun-5B-Control" \
  --conditions /data/gt-conditions \
  --meta /data/gt-conditions/meta_single_frame_occ_box_prompt.json \
  --output /data/new-smoke-video
```

This keeps the real 5B backbone and Stage 1 adapter topology, but reduces the
workload to four cameras, five frames and 448 x 256. It runs an optimizer update,
resumes a full-state checkpoint, runs update 2 and decodes four two-denoise-step
videos. Constant LR with zero warmup is used only for this engineering smoke.
For prepared `training_1280` conditions add
`--allow-non-native-condition-input`. Full 37/81-frame, 1280 x 704 training and
50-step visual quality require a separate full-size run.

Condition rendering has a separate native extension. Build it with the selected
video environment and matching compiler before rendering from raw OCC:

```bash
"$ENVS/video/bin/python" -m pip install --no-build-isolation --no-deps \
  tasks/video_generation/occ_rasterizer/diff-gaussian-rasterization
"$ENVS/video/bin/python" scripts/reproduction/smoke_rasterizer.py --output /data/new-smoke-rasterizer
```

This checks a visible Gaussian and native backward, not dataset geometry.
Prepared-condition video smoke does not validate this extension. Use the
[condition geometry workflow](virtual-conditions.md) to validate geometry and
the native renderer when rebuilding conditions.

### DiffusionDrive

```bash
export REPO="$PWD"
cd tasks/e2e/diffusiondrive/upstream/projects/mmdet3d_plugin/ops
MAX_JOBS=4 "$ENVS/planning/bin/python" setup.py build_ext --inplace
cd "$REPO"
"$ENVS/planning/bin/python" tasks/e2e/diffusiondrive/smoke.py \
  --infos /data/new-canonical-infos --dataset-root /data/gt_vehicle_nuscenes_1280x704 \
  --stage1 "$HOME/assets/dd-init/sparsedrive_stage1.pth" \
  --backbone "$HOME/assets/dd-init/resnet50-19c8e357.pth" \
  --anchors "$HOME/assets/dd-init/kmeans" --output /data/new-smoke-planning \
  --trust-legacy-checkpoints
```

The smoke refuses the slow Torch-reference fallback. It builds the real model,
performs two updates separated by a fresh model/optimizer/scheduler/RNG restore,
then predicts a validation sample. Outputs include a resolved config,
`full_state.pth`, `prediction.pth`, losses and `smoke_receipt.json`.
For this single-device smoke, the collated batch is transferred explicitly,
preserving `DataContainer.cpu_only` metadata. It does not call MMCV 1.x's private
multi-device stream helper, which is incompatible with PyTorch 2.7. This does
not certify an unmodified MMCV multi-GPU launcher on that newer framework.

### BEVFormer

```bash
"$ENVS/detection/bin/python" tasks/detection_3d/bevformer/qualify.py \
  --infos /data/new-canonical-infos \
  --pretrained "$HOME/assets/bev-init/resnet50-19c8e357.pth" \
  --steps 2 --verify-resume-update --output /data/new-smoke-detection \
  --trust-legacy-checkpoints
```

This uses the actual Tiny/R50 model, four cameras and the three-frame queue.
It updates once on GT, rebuilds/restores, updates on Virtual, saves/reloads a
checkpoint and evaluates six validation frames plus an oracle-box sanity check.
The qualification uses constant LR; the formal 40k schedule is unchanged.
Acceptance is `qualification_receipt.json: status=complete`, finite updates,
`rebuilt_and_updated_after_restore=true` and successful predictions.

## From Smoke to Experiments

Use the task READMEs for full Stage 1/2 and downstream training. The deployment
scripts are historical campaign tooling; their successful execution is not
required to run the portable smokes. Set new output directories and explicitly
choose frame count, sampler, budget, seeds and distributed world size before a
formal run. Preserve model/data licenses and evaluate on held-out GT only.

See [reproducibility evidence levels](reproducibility.md). A particular tested
HCU environment cannot certify an untested NVIDIA CUDA image. Record the exact
hardware and native operator build for every accepted run.
