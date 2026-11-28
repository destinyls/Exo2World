# GaussianFormer v1 on HCU

This environment is separate from the other five occupancy adapters' legacy
MMLab stack. Never upgrade an active experiment's environment in place.
Use the shared data, qualification and evaluation contract in
[the task README](../README.md); this document covers the HCU-specific path.

## Dependencies

The Lingchu image provides Python 3.10, vendor Torch 2.7.1 / HIP 6.3.25405,
torchvision and the Hygon compiler/runtime. The adapter creates a new venv with
read-only access to these base packages; it is not a pure PyPI installation.
The base environment must not expose a conflicting MMCV installation ahead of
the venv. The `environment` command below checks actual imported package paths.

Pinned Python packages are in [requirements-hcu.txt](requirements-hcu.txt).
The independent stack uses MMCV 2.0.1, MMEngine 0.10.7, MMDetection 3.0.0,
MMSegmentation 1.0.0 and MMDetection3D 1.1.1. Dependencies that would install
NVIDIA-only binaries are not pulled transitively.

Clone the two repositories in [hcu-sources.json](hcu-sources.json) into a new
qualification root as `gaussian_deps/mmcv2` and `gaussian_deps/spconv-das`, and
check out the exact listed commits. The latter is Hygon's native HIP sparse
convolution implementation, not `spconv-cu117` or a dense substitute. Preserve
their upstream licenses. Fetch the pinned GaussianFormer source using the
task's `tools.fetch_sources` entry point.

Inside a separate container with datasets and existing environments mounted
read-only, and only the new qualification root writable:

```bash
export OCC_QUALIFICATION_ROOT=/absolute/path/to/new-qualification
export OCC_CODE_ROOT=/absolute/path/to/frozen-source-bundle
export HIP_VISIBLE_DEVICES=5  # choose a verified free device
export OCC_BUILD_JOBS=4      # 1..16; increase only with sufficient CPU/RAM
bash "$OCC_CODE_ROOT/tasks/occupancy_prediction/tools/gaussian_setup_hcu.sh"
```

The script refuses an existing `gaussian_env`. The HTTPS package mirror can
be changed with `OCC_PIP_INDEX`. MMCV builds into `gaussian_deps/mmcv2_build`;
compatibility edits are confined to this private copy. Failed build objects
can be reused explicitly with `gaussianformer.dependencies --resume-build`
after checking the retained error log. Do not point it at an installed or
active experiment tree.

## Native Compatibility

- MMCV uses C++17 for Torch 2.7 and an explicit half cast for CARAFE's HIP
  shuffle overload. The builder records before/after source hashes.
- The Gaussian and deformable aggregation extensions are built from source
  against the current Torch/HIP ABI. Header conversion, launch syntax and
  explicit 512-thread launch bounds are isolated build-time adaptations.
- Gaussian aggregation has a compile-time class dimension. This task builds
  **17 channels** (16 occupied classes plus free), not the upstream 18-channel
  binary. The adapter checks this ABI marker before constructing the model.
- The Gaussian query grid contains one query per voxel. The upstream backward
  kernel does not support duplicate query voxel indices; the shared dense
  target grid satisfies this requirement.
- Internal sparse-convolution extents use `ceil` so the common upper Z bound
  is represented. Model image normalization follows the pinned RGB mean/std,
  independently of its backbone's Caffe implementation style.
- Native free class 17 maps to 16 and remains excluded from Lovasz, as in the
  pinned objective. Unknowns are masked from both loss terms; cross-entropy
  still supervises valid free space. The removed unknown class is also removed
  from the native class-weight vector.
- Hygon spconv sums features at duplicate voxel indices. The adapter maps its
  sparse output back to every original Gaussian by coordinates, preserving
  all 144,000 anchors and differentiability instead of reshaping a shorter
  tensor. Both unique and duplicate-anchor cases have numerical probes. This
  explicit coalesce-and-gather convention is not a claim of equivalence to
  NVIDIA spconv's handling of duplicate indices.
  The isolated runtime sets `SPCONV_COALESCE_DUPLICATE_INDICES=1` and
  `SPCONV_COALESCE_DUP_MIN_N=0`, so small probes and the full model use the
  same rule; the vendor's default threshold otherwise skips small tensors.

The architecture retains its published anchor count, decoder and sparse kernel
sizes. Geometry, camera count and semantic labels are adapted to the common
GT/Virtual contract; this is not a claim of reproducing the paper's benchmark.

## Verification

Use a fresh output path for each attempt. The following commands run through
the isolated interpreter and frozen source tree:

```bash
RUNTIME="$OCC_CODE_ROOT/tasks/occupancy_prediction/tools/gaussian_runtime.sh"
bash "$RUNTIME" -m tasks.occupancy_prediction.gaussianformer.environment \
  --output "$OCC_QUALIFICATION_ROOT/environment.json"
bash "$RUNTIME" -m tasks.occupancy_prediction.tools.qualify \
  --model gaussianformer \
  --upstream /absolute/path/to/pinned-occupancy-upstream \
  --infos /absolute/path/to/frozen-five-phase-infos \
  --output "$OCC_QUALIFICATION_ROOT/results/gaussianformer_attempt1"
```

For an independent operator check, `tools.gaussian_ops` builds into a new
output directory; `gaussianformer.probe --built-source <built-gaussian-source>
--output <new-receipt.json>` compares Gaussian aggregation, deformable
aggregation and native `SubMConv3d` outputs and gradients with small numerical
references. The references are test-only, never production fallbacks.

An operator build or a numerical probe is not model acceptance. The shared
qualification must also complete four GT/Virtual updates, step-2 full-state
reload and four held-out GT predictions, with a `qualified_single_device`
receipt. See [VALIDATION.md](../VALIDATION.md) for actual completed checks and
remaining limitations. The separate eight-HCU qualification has also passed
independent-process step-2 restoration, updates through step 4 and 16 GT
predictions. Use the shared `tools.qualify_suite` entrypoint for that protocol;
`OCC_GAUSSIAN_ENV` can point to this existing venv mounted read-only. CUDA wheels,
other HCU architectures and long-duration training require their own verification.
