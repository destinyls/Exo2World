# Independent Model Environments

Use a fresh Linux x86_64 checkout and one environment per model. These commands
never target an existing training environment. Native CUDA/HIP compilation needs
a matching **development** toolkit, C++ compiler, Python headers and sufficient
memory. HCU wheels and NVIDIA wheels are not interchangeable. CPU CI does not
qualify either stack. Check [current validation scope](validation.md) first.

```bash
git clone https://github.com/destinyls/Exo2World.git
cd Exo2World
export REPO="$PWD"
export WORK="$HOME/exo-reproduction"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export MAX_JOBS=2
```

Use a new directory for every runtime, environment and result. Read each model
README's variant and initializer before choosing one of the following families.

## Legacy Planning

DiffusionDrive, SparseDrive-S, MomAD, SSR, LAW, BEV-Planner and GenAD map-free
use isolated legacy MMLab environments. The existing version-pinned base setup
installs application dependencies, Torch/torchvision and compiled MMCV:

```bash
export MODEL=diffusiondrive   # replace with the selected model key
export PYTHON=python3.10
bash scripts/reproduction/setup_env.sh planning "$WORK/envs/$MODEL" cuda
source "$WORK/envs/$MODEL/bin/activate"
python -m pip install -r tasks/e2e/common/requirements-legacy-extra.txt
python -m pip install --no-build-isolation --no-deps \
  -e tasks/detection_3d/bevformer/mmdetection3d
```

This is the published Python3.10/Torch1.13.1/cu117/MMCV1.7.2 **candidate CUDA
recipe**, not a newly verified NVIDIA lockfile. A different toolkit must be
qualified independently; do not upgrade packages in place to silence ABI errors.
For a compatible HCU base interpreter, use `vendor` instead of `cuda`; the
existing setup creates a new read-only framework bridge and records its origin.
It requires an authorized vendor image/toolchain, not a public PyPI substitute.

| Model | Additional installation/build |
| --- | --- |
| DiffusionDrive / SparseDrive-S | Build `projects/mmdet3d_plugin/ops/setup.py` inside the newly materialized runtime |
| MomAD | Install `tasks/e2e/momad/requirements-fourcam.txt`; use its adapted open-loop runtime and native ops |
| SSR / GenAD | Compiled MMCV deformable attention; runtime bootstrap registers only required plugin components |
| LAW | `python -m pip install timm==0.9.12`; use its Swin-Tiny initializer |
| BEV-Planner | Fetch pinned source with explicit upstream-terms acceptance; build the runtime's native BEV pooling through its adapter |

Do not install the upstream's entire historical requirements list over these
pins. Some lists contain obsolete wheels or incompatible namespace packages.

## Detection Legacy Family

BEVFormer uses `setup_env.sh detection NEW_ENV cuda` and its bundled rc6
MMDetection3D. BEVDepth uses that family plus native BEVDepth voxel pooling.
The five additional detectors and height families use the model-specific pins:

```bash
export MODEL=sparsebev   # polarformer, streampetr, bevformer_v2, bevdet4d, bevheight, bevheight_plus
python3.10 -m venv "$WORK/envs/$MODEL"
source "$WORK/envs/$MODEL/bin/activate"
python -m pip install 'setuptools<70' wheel ninja
python -m pip install torch==2.0.1 torchvision==0.15.2 \
  --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r "tasks/detection_3d/$MODEL/requirements-reproduce.txt"
MMCV_WITH_OPS=1 python -m pip install --no-build-isolation --no-binary mmcv-full mmcv-full==1.6.0
```

Then install exactly one model-specific MMDetection3D fork with `--no-deps`:

| Model | Editable package |
| --- | --- |
| BEVFormer, BEVDepth, PolarFormer, SparseBEV, StreamPETR, BEVFormer v2, BEVHeight | `tasks/detection_3d/bevformer/mmdetection3d` (rc6) |
| BEVDet4D | `tasks/detection_3d/bevdet4d/upstream` (rc4, native BEVPoolv2) |
| BEVHeight++ | `tasks/detection_3d/bevheight_plus/upstream/nuscense_bevheight_plus` (its own rc4 fork) |

```bash
python -m pip install --no-build-isolation --no-deps \
  -e tasks/detection_3d/bevformer/mmdetection3d
python -m tasks.detection_3d.common.models --model "$MODEL" --check-environment
```

Replace the editable path according to the table; never install both forks.
BEVFormer v2 builds Detectron2 v0.6 after Torch. SparseBEV's qualified fallback
is its native PyTorch sampling path; StreamPETR does not require FlashAttention.
Height and BEVDepth native pooling commands are in their individual READMEs.

## Occupancy Legacy Family

For SurroundOcc, TPVFormer, STCOcc, FB-OCC, SparseOcc, OccFormer, PanoOcc, COTR
and OPUS, use the pinned upstream source's compatible legacy Torch/MMCV1/MMDet2
environment. The shared tested HCU stack is Torch2.7.1/HIP6.3, MMCV1.7.2,
MMDetection2.28.2; see [historical environment records](../../tasks/occupancy_prediction/VALIDATION.md).
For a new CUDA candidate start from the isolated planning base above, then:

```bash
python -m pip install -r tasks/occupancy_prediction/requirements-common.txt
python -m pip install mmsegmentation==0.30.0 einops==0.8.1
```

These common packages are **not** the complete model environment. Read the
selected pinned upstream's installation file for its MMDetection3D fork and
extra native operations before running. Runtime adapters prepare model-local
build copies under `OCC_NATIVE_WORKDIR`; do not patch downloaded source in place.
Use one process/environment per model registry. A missing operator is a blocker,
not permission to substitute dense or approximate computation.

## Modern Gaussian Family

GaussianAD and GaussianFormer are separate modern environments, not legacy
MMLab extensions. The tested HCU family uses Python3.10, vendor Torch2.7.1,
HIP6.3.25405, MMCV2.0.1, MMEngine0.10.7, MMDetection3.0.0,
MMSegmentation1.0.0, MMDetection3D1.1.1 and vendor spconv.

- GaussianFormer: follow [HCU setup](../../tasks/occupancy_prediction/gaussianformer/HCU.md),
  including pinned MMCV/spconv source, separate venv, build and environment check.
- GaussianAD: follow [native setup](../../tasks/e2e/gaussianad/README.md#hcu-environment-and-verification),
  install `requirements-modern-extra.txt`, then run its `ops.py --work NEW_DIR`
  in the new materialized runtime. Its aggregation ABI is **18 channels**, not
  GaussianFormer's 17-channel binary.

There is no validated universal CUDA installer for these two adaptations in
this release. Users without the matching vendor stack must first port/qualify
the native operators. The extras files alone are not a working installation.

## Record the Environment and Stop on Failure

```bash
python -m pip check
python -m pip freeze --all > "$WORK/environment-$MODEL.txt"
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.version.hip, torch.cuda.is_available())'
```

Run the selected model's real bounded train/restore/evaluation next. Import
success or an available device alone is not model acceptance. No automatic
formal training or remote device allocation is performed by these instructions.
