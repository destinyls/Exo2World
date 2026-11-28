# Model Modules and Source Release Preparation

## Organization

The project groups independently executable implementations by task:

| Task / model | Canonical directory | Guide |
| --- | --- | --- |
| Video generation / Occ2Video | `tasks/video_generation/occ_render/` | [Video guide](../tasks/video_generation/occ_render/README.md) |
| Planning / DiffusionDrive | `tasks/e2e/diffusiondrive/` | [Planning guide](../tasks/e2e/diffusiondrive/README.md) |
| E2E / SparseDrive | `tasks/e2e/sparsedrive/` | [Two-stage guide](../tasks/e2e/sparsedrive/README.md) |
| E2E / MomAD | `tasks/e2e/momad/` | [Independent reproduction](../tasks/e2e/momad/README.md) |
| 3D detection / BEVFormer | `tasks/detection_3d/bevformer/` | [Detection guide](../tasks/detection_3d/bevformer/README.md) |

The video renderer lives beside `occ_render/` at
`tasks/video_generation/occ_rasterizer/`. See the [task index](../tasks/README.md)
for task inputs, outputs and ownership.

Old command paths remain relative execution aliases to the canonical directories;
there is one physical source copy per module. Shared DiffusionDrive benchmark
helpers stay in `scripts/` to preserve their imports. Results and private runtime
files are separate, as described in [workspace layout](workspace-layout.md).
Dataset generation/export is shared infrastructure, not part of a downstream
model's learned architecture.

## Data and Environment Boundaries

VideoGeneration renders native 1920 x 1080 conditions and uses the training
resize/crop to 1280 x 704. Dataset export updates intrinsics with that same
transform. Downstream tasks receive RGB images, annotations, poses and calibrated
camera metadata, not just rendered preview videos.

The generator order is FRONT, RIGHT, BACK, LEFT. The current planning and
detection adapters use FRONT, RIGHT, LEFT, BACK. Match by camera channel name
and reorder images and calibration together. BEVFormer further resizes to
800 x 440 and pads to 800 x 448 inside its own input pipeline.

Use a separate environment for each model. VideoGeneration uses the Wan/diffusers stack;
the downstream models use legacy MMCV/MMDetection stacks and conflicting
`projects.mmdet3d_plugin` namespaces. Compiled CUDA/HIP operators are rebuilt for
the target platform. Source availability does not imply native macOS training
support or successful reconstruction of a patched HCU environment.

## Source Provenance

DiffusionDrive is an adapted nuScenes snapshot descended from
`ae54fd87b32b3762f20e63ffd0af91d343cade85`. Its
[manifest](../reproductions/diffusiondrive/SOURCE_MANIFEST.json) records original
and imported file hashes. It includes the formerly external base configuration;
the documented import changes only path portability, not model computation.
The original source copy and deployment location remain local operational
evidence, not public repository content.

BEVFormer and MMDetection3D base revisions and local changes are documented in
the module README. Preserve the empty-GT fix and compatibility modifications
when exporting: downloading the base commit alone would lose these changes.

## Build a Source Release

Use a clean CPU test environment, independent of all model environments:

```bash
python3 -m venv .venv-release
.venv-release/bin/python -m pip install -r requirements-test-model.txt
make check PYTHON=.venv-release/bin/python
.venv-release/bin/python scripts/export_source_release.py --output outputs/release-candidate
.venv-release/bin/python scripts/export_source_release.py --verify outputs/release-candidate
cd outputs/release-candidate
PYTHONDONTWRITEBYTECODE=1 ../../.venv-release/bin/python -m pytest tests -q -p no:cacheprovider
```

The exporter includes VideoGeneration, all eight E2E adapters, nine detection
modules, ten Occupancy adapters, shared tests, dependencies and documentation.
It flattens licensed vendor source and includes MomAD's adapted open-loop source.
Separately licensed upstream clones, private deployment settings, local evidence,
datasets and weights are excluded. See [release coverage](multitask-release.md).
It refuses an existing destination. `SOURCE_RELEASE_MANIFEST.json` records each
file hash and the allowlisted relative symlink targets; its verifier detects
edits, missing files, changed links and extra files. Local archive aliases are
excluded. Symlink support is required when extracting/copying a candidate. No Git
initialization, commit, push, SSH or training is performed. Publish from a checked
candidate, not by recursively adding this research workspace to Git.

For model-side CPU checks, create a separate Python 3.12 environment with
`requirements-test-model.txt` and run `make test-model`. This includes PyTorch,
the scheduler tests and nuScenes-devkit validation; it still does not execute
CUDA/HIP rendering or full model training. See [Contributing](../CONTRIBUTING.md).

The privacy scanner checks upstream source too. Original upstream documentation
links are not maintained by this project; first-party guide links are checked.
Public download URLs and TorchServe's documented container service account are
not private deployment paths.

## Vendor-Only Staging

Some vendor folders are nested Git checkouts. Parent `git add`/`git archive` can
omit their content or produce unusable gitlinks. This command copies their
working source files into a **new local directory**, includes local changes and
licenses, excludes Git metadata and compiled weights/operators, and verifies
every copied file by SHA-256:

```bash
python3 scripts/export_vendor_sources.py --output outputs/source-release/vendor-source
```

It never modifies the source checkouts or contacts a server. It refuses an
existing destination. The result is **vendor source staging**, not a complete
public release: first-party module files, shared scripts, notices and docs must
also be included in the release tree. Keep the manifest with the staged source.
VideoGeneration is already ordinary source in the parent repository and does
not need this nested-Git flattening step.

Do not change live deployment paths to match the staging layout. Do not run
historical `launch_*`, handoff or cleanup scripts while packaging. New source
imports do not authorize a training restart, dependency upgrade, or Git push.

## Publication Requirements

- Include first-party source, module guides, selected tests, third-party notices,
  vendor source/patch provenance and a documented environment for each module.
- Exclude datasets, checkpoints, logs, private experiment notes, credentials,
  internal endpoints, container IDs and generated media. The local operational
  scripts and historical experiment reports are not automatically public-safe.
- Preserve source licenses. The Gaussian rasterizer license limits use to
  non-commercial research/evaluation; it is not relicensed under root MIT.
  Do not advertise the combined distribution as uniformly MIT/Apache or as
  unrestricted commercial open source. Resolve that dependency's licensing
  scope before such a release claim.
- Run `make readiness` against the **actual release tree**, not just a clean
  module. Resolve private-path findings rather than disabling the scanner.
- Run module/source checks and lightweight tests, then reproduce a small
  accelerator run in clean environments. State what was actually tested.
- Supply external asset acquisition instructions and recording-aware split
  provenance. Do not redistribute datasets/weights under the code license.

The current working tree also contains unrelated research and historical
cluster tooling. A successful source import is not permission to publish the
whole working tree. No commit or remote publication is performed by these tools.

## Deployment Configuration

Cluster addresses and host paths are not source defaults. For a **new**
DiffusionDrive campaign, supply the following environment values before using
the hardware-specific launchers; keep any local shell configuration in `temp/`:

| Variable | Meaning |
| --- | --- |
| `DD_ROOT` | New isolated experiment root |
| `DD_BASE` | Adapted source and its independent environment |
| `DD_PRIOR`, `DD_SIX` | Runtime/initializer provenance directories |
| `DD_DATASETS` | Parent containing GT and Virtual dataset directories |
| `DD_REFERENCE` | Accepted reference experiment for a new formal campaign |
| `DD_PRIOR_BENCHMARK` | Read-only preparation cache for the legacy pilot launcher |
| `DD_IMAGE` | Locally installed Docker image, preferably pinned by digest |
| `DD_RUN_TAG` | Unique campaign/container label |
| `DD_NODE_GT`, `DD_NODE_MIXED` | Distinct GT and Mixed node addresses |
| `DD_NODE_GT_LONG` | Independent long-budget node for the parallel amendment |
| `DD_SMOKE_DATASET` | Exported pilot dataset for the single-device smoke helper |

Missing values stop launch before Docker. Frozen node assignments still must
match the requested execution node; existing code/configuration hashes, duplicate
container checks and occupied-device guards are retained. These launchers model
the historical HCU directory contract, not a universal CUDA installer. Existing
experiments must continue using their original frozen deployment copies; do not
overwrite those copies with the portable source edition.

The resource monitor now discovers the hub's local addresses at runtime. It
continues to use its existing external JSON configuration and strict SSH host-key
verification; packaging does not start a monitoring process.

## Checks Without Accelerator Work

```bash
python3 reproductions/diffusiondrive/import_source.py --verify
python3 -m unittest discover -s tests -p 'test_model_modules.py' -v
```

These checks cover source integrity, relative configuration dependencies,
documentation links, source staging and refusal to overwrite existing files.
They do not execute training, run inference, or certify numerical equivalence on
another accelerator. Existing scientific results retain their original frozen
code and protocol, independently of source-package preparation.
