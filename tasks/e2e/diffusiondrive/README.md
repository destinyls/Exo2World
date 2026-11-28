# DiffusionDrive: Four-Camera Planning

## Reproduce from a Fresh Checkout

Model key: `diffusiondrive`. Initializer catalog key: `resnet50_legacy`.

1. Create the model's isolated [environment](../../../docs/reproduction/environments.md); install its native operators and retain the resolved package versions.
2. Acquire authorized [GT/RGB Virtual data and the initializer](../../../docs/reproduction/assets.md), then generate the shared [infos and frozen splits](../../../docs/reproduction/data.md).
3. Set the following model selection, then follow the complete [installation-to-evaluation workflow](../../../docs/reproduction/e2e.md). Follow the two-stage section (100K Stage 1, 40K Stage 2) and preserve each arm's validation-best parent.
4. Keep outputs outside the checkout. Accept recovery/evaluation receipts before launching a formal run; select on Val and report Test separately.

```bash
export MODEL=diffusiondrive
python scripts/reproduction/assets.py list --model "$MODEL"
python scripts/reproduction/assets.py show --asset resnet50_legacy
```

Trained packages: `diffusiondrive-map-free_gt_only_stage1`, `diffusiondrive-map-free_gt_only_best`, `diffusiondrive-map-free_gt_virtual_stage1`, `diffusiondrive-map-free_gt_virtual_best`. These require owner authorization and do not include full recovery state.

[Current verification scope](../../../docs/reproduction/validation.md) distinguishes CPU contracts, historical HCU evidence and new accelerator checks. The detailed sections below retain their original variant, schedule and resolution; do not mix historical recipes with the explicit native-image workflow above.


**Native images:** `build_two_stage.py --image-protocol gt_virtual_fourcam_native_v2`
creates a separate 1280 x 704 runtime. Both stages must use the new protocol;
old 704 x 256 Stage1/resume weights are not implicitly transferred.
See [image protocols](../common/IMAGE_PROTOCOL.md). Existing experiments stay frozen.

This directory contains the **actual adapted nuScenes model source** used by
the GT Vehicle experiments, not only launch scripts. It is a source snapshot,
not a pristine upstream checkout and not the separate NAVSIM implementation.
The canonical source is `tasks/e2e/diffusiondrive/`; the old
`reproductions/diffusiondrive/` path is a relative compatibility alias, not a
second copy. Results and private run configuration stay outside this module.

New cross-model comparisons use the [common four-camera protocol](../common/README.md).
Its read-only checks accept the existing frozen infos; no historical schedule,
weights, data split or evaluation process is changed by this shared interface.

## Layout and Provenance

```text
tasks/e2e/diffusiondrive/
  README.md
  SOURCE_MANIFEST.json         # Per-file original and imported SHA-256
  import_source.py             # Offline import and verification; never uses SSH
  upstream/
    LICENSE                   # Upstream MIT notice, retained
    requirement.txt
    projects/configs/         # Original recipes and adapted four-camera recipes
    projects/mmdet3d_plugin/   # Model, dataset, sampler, runner and operators
    tools/                    # Train, test, conversion and visualization
    scripts/                  # Upstream command examples
    docs/                     # Upstream training notes
    resources/                # Source illustration assets, not generated outputs
```

Upstream lineage: `hustvl/DiffusionDrive`, commit
`ae54fd87b32b3762f20e63ffd0af91d343cade85`. The remote provenance receipt identifies
that base commit; later four-camera, HCU/operator and full-state changes are
captured by the file hashes, not represented as an upstream Git commit.

The import includes the formerly external frozen base configuration as
`projects/configs/diffusiondrive_configs/_base_remote_train.py`. Config inheritance
is now relative. Deployment-specific data/work paths and two visualization asset
paths were changed to local relative paths. Model math, sampling, checkpoint
logic and operators were not changed. Every imported file records its pre/post
hash in [SOURCE_MANIFEST.json](SOURCE_MANIFEST.json). The explicit map-free V13
adaptation added subsequently is described below; the import manifest remains
the original provenance record, not a claim that this maintained file is unchanged.

```bash
# Verify against the original import; maintained adaptations appear as differences.
python3 tasks/e2e/diffusiondrive/import_source.py --verify
```

## Core Code

| Function | Path below `upstream/` |
| --- | --- |
| Detector/planner wrapper | `projects/mmdet3d_plugin/models/sparsedrive_v1.py` |
| Multi-task head | `projects/mmdet3d_plugin/models/sparsedrive_head_v1.py` |
| Diffusion planning head | `projects/mmdet3d_plugin/models/motion/motion_planning_head_v13.py` |
| Denoising and conditional network | `projects/mmdet3d_plugin/models/motion/diff_motion_blocks.py`, `models/motion/modules/conditional_unet1d.py` |
| Full-state runner and RNG/sampler recovery | `projects/mmdet3d_plugin/apis/full_state_runner.py`, `training_state.py` |
| CUDA/HIP aggregation source | `projects/mmdet3d_plugin/ops/src/` |
| Training / evaluation | `tools/train.py`, `tools/test.py` |

## Environment and External Assets

Use the [step-by-step reproduction guide](../../../docs/reproduction-quickstart.md)
for pinned application dependencies, fresh CUDA/HCU environments, official asset
download commands, canonical data conversion and a two-update full-state smoke.
`requirements-reproduce.txt` supplements the historical upstream requirement
list. Run `smoke.py --help` after installing the environment. The smoke requires
the native aggregation extension and never counts its reference fallback as a
native GPU pass. It does not start the formal experiment coordinator.

The isolated 2026-10-16 HCU run passed two parameter updates, strict full-state
restoration and one validation prediction. See the [tested environment and limits](../../../docs/reproducibility.md#isolated-accelerator-validation-2026-10-16);
this single-device check does not establish multi-rank numerical parity or
planning benchmark performance.

Use a dedicated Linux accelerator environment. This is the legacy MMCV 1.x /
MMDetection 2.x stack, not MMEngine/MMDetection 3.x. The imported
[requirement.txt](upstream/requirement.txt) records upstream Python dependencies,
but is **not a complete hardware lockfile**: compatible PyTorch, compiled MMCV,
`diffusers` and `einops` are also needed. HCU execution used a patched framework
and native operator build; copying source does not reproduce that environment.
Do not run its installation commands inside an existing experiment environment.

Obtain separately: SparseDrive Stage 1 checkpoint, ResNet-50 checkpoint, four
k-means anchor arrays, dataset images and converted info files. No weights,
annotations, credentials, compiled extensions or runtime directories are included.
From `upstream/`, configurations resolve these under `ckpts/` and `data/`.
Never use validation/test data to fit k-means anchors.

For a compatible CUDA environment, the operator build entrypoint is:

```bash
cd tasks/e2e/diffusiondrive/upstream/projects/mmdet3d_plugin/ops
python setup.py build_ext --inplace
```

Build for the target accelerator. The included Torch reference fallback is not
evidence of native-operator equivalence or production throughput. The source
import alone does not establish accelerator compatibility; use the independent
smoke and retain its environment and result receipts.

## Training and Evaluation Entry Points

Run from `upstream/` so the plugin and relative assets resolve. After preparing
a configuration for your own data and an unused output directory:

```bash
cd tasks/e2e/diffusiondrive/upstream
export PYTHONPATH="$PWD:$PWD/../../../../scripts${PYTHONPATH:+:$PYTHONPATH}"
python tools/train.py --help
python tools/test.py --help
# Explicit launch example, not executed by source synchronization:
# python -m torch.distributed.run --nproc_per_node=8 tools/train.py \
#   /absolute/path/to/new_config.py --launcher pytorch --work-dir /new/run --seed 0
```

The imported `gt_vehicle_fourcam_6000.py` is a **historical 6000-step recipe for
native-resolution input**, not the later 1280 x 704 formal 40k experiment. Do not
silently reuse it as the formal protocol. The existing formal configuration
builder, mixture sampler, split converter, eight-rank evaluation and validation
selection remain under [`../../../scripts`](../../../scripts):

- `diffusiondrive_benchmark_data.py`, `diffusiondrive_benchmark_plugin.py`;
- `configure_diffusiondrive_benchmark.py`, `diffusiondrive_formal_protocol.py`;
- `run_diffusiondrive_formal_benchmark.py`, `run_diffusiondrive_formal_parallel.py`;
- `diffusiondrive_distributed_eval.py` and the `check_diffusiondrive_*` checks.

The portable campaign launchers take site-specific values from `DD_*`
environment variables and refuse missing deployment assignments. See the
[deployment configuration](../../../docs/model-modules.md#deployment-configuration).
Existing experiments continue using their original frozen remote copies; do not
deploy these packaging changes into an active campaign. Configure a **new**
campaign before use elsewhere; these are not public one-click launchers.
Details: [GT/Virtual benchmark protocol](../../../docs/diffusiondrive-gt-virtual-benchmark.md).

The formal adapter orders cameras FRONT, RIGHT, LEFT, BACK and applies the
documented LiDAR basis change to labels, points and extrinsics together. The
generator's positional camera order must not be substituted. Mixed batches are
domain-balanced 1:1 in the historical campaign, not uniform sampling of a
concatenated dataset. The new two-stage recipe below uses a different sampler.

## Independent Map-Free Two-Stage Training

`build_two_stage.py` builds an isolated runtime from the maintained model source.
`two_stage_config.py`, `two_stage_plugin.py`, `two_stage_run.py` and
`two_stage_evaluate.py` implement the new campaign; they do not modify or resume
historical runs. This is a custom-data **map-free variant**, not the original
map-supervised nuScenes benchmark.

| Setting | Stage 1 | Stage 2 |
| --- | --- | --- |
| Objective | Detection and temporal representation | Detection, motion and V13 diffusion planning |
| Updates per arm | 100,000 | 40,000 |
| Global batch / devices | 64 / 8 | 48 / 8 |
| Initialization | ImageNet ResNet-50 only | The same arm's best-validation Stage 1 model |
| Optimizer and scheduler | New | New, not inherited from Stage 1 |
| Validation | Detection every 2,000 updates | Planning every 2,000 updates |

Both arms use seed 0 and identical within-stage optimization settings. GT-only
uses 10,368 training samples; GT+Virtual uses 10,368 GT and 43,011 Virtual samples.
The pooled sampler randomly permutes temporal groups, retains frame order within
each group, and consumes every selected group completely. Long-run exposure is
approximately 19.42% GT / 80.58% Virtual; there is no fixed per-batch domain quota.
Existing source images and infos are read-only. The four-camera 1280 x 704 source
is transformed to 704 x 256 model input. Missing CAN values remain an explicit
zero fallback, not measured vehicle state.

The V13 head's `map_free=True` path forbids map tensors and map-attention
operations, while retaining the diffusion decoder and anchor cross-attention.
Default `map_free=False` still requires real map outputs. Map labels are removed
from pipelines rather than fabricated as empty supervision.

Build a fresh runtime and configure it inside a compatible accelerator environment:

```bash
python tasks/e2e/diffusiondrive/build_two_stage.py --destination /new/runtime
cd /new/runtime
python two_stage_run.py prepare --root /new/campaign --runtime /new/runtime \
  --infos /frozen/infos --datasets /datasets --backbone /assets/resnet50-19c8e357.pth
# Repeat qualify on each assigned node, using its arm, before run:
python two_stage_run.py qualify --root /new/campaign --runtime /new/runtime \
  --infos /frozen/infos --datasets /datasets --arm gt_only
python two_stage_run.py run --root /new/campaign --runtime /new/runtime \
  --infos /frozen/infos --datasets /datasets --arm gt_only
```

Create `/new/campaign` before `prepare`. Prepare fits anchors using training infos
only, or verifies compatible cached train-only anchors with `--reuse-anchors`.
Both arms must pass real eight-device training, full-state recovery, stage
transfer and validation before either formal coordinator starts. Qualification
is a finite-step engineering check, not evidence of convergence.

At each 2K boundary the coordinator saves model, optimizer, scaler, RNG, sampler
and temporal state, evaluates on the same eight devices, then resumes training.
Thus validation pauses training briefly; it is not a concurrent evaluator on
additional devices. The LR schedule retains its full stage horizon across these
boundaries. New checkpoints are retained; unresolved failures require an explicit
diagnosis rather than an automatic restart.

After Stage 1 completes 100K and all 50 validations, transfer the checkpoint with
the highest validation `mAP_10class`; ties favor the earlier step. The selected
checkpoint's own-arm path, checksum, successful evaluation and eight-rank coverage
are checked before Stage 2 starts. Test is never used for either selection.
Stage 2 resets optimizer and scheduler and selects the minimum
validation average prefix-L2 across 20 candidates, ties favoring the earlier step,
and evaluates that checkpoint once on held-out GT test. Eight-rank coverage must
be complete (validation 340 predictions / 220 complete futures; test 578 / 374).
Detection is custom valid-annotation distance matching, without official NDS;
planning is offline, not closed-loop or official leaderboard evidence.

For an already-started Stage 2 using the old final-100K transfer rule, preserve
that attempt and use a separate branch rather than swapping weights mid-run:

```bash
python two_stage_run.py prepare-stage2-branch --root /new/stage2-best \
  --stage1-source-root /old/campaign --runtime /new/runner-only-revision \
  --infos /frozen/infos --datasets /datasets
python two_stage_run.py run --root /new/stage2-best \
  --runtime /new/runner-only-revision --infos /frozen/infos \
  --datasets /datasets --arm gt_virtual
```

The branch reuses paired accelerator qualification only when the sole runtime
change is `two_stage_run.py`; model, optimizer, sampler and evaluator code remain
identical. Each arm is blocked until its own Stage 1 and full validation grid
finish. This does not restart a failed Stage 1 or stop another coordinator:
stop the superseded Stage 2 explicitly before launching the new branch on its
node. The new branch starts Stage 2 at step zero, not from old Stage 2 state.

### Explicit Stage 1 Recovery

`recover_stage1.py` implements one authorized continuation of the pinned
GT-only 100K campaign from a complete checkpoint. It uses a separate runtime
and operational root with a frozen `recovery_protocol.json`, checks the device
lease and occupancy, and retains the original model, optimizer, scaler, RNG,
sampler and temporal state. The old failed logs are not overwritten. Successful
continuation validation exits are linked into the original evidence grid;
only after the full grid completes does the qualified best-parent Stage 2 run.

`gradient_diagnostics.py` adds failure-only parameter/gradient/AMP diagnostics
before the existing non-finite-gradient stop. It does not replace gradients,
change the fixed loss scale, skip updates or suppress failures. A restored
process alone does not prove a previous numerical failure has been repaired.
There is no automatic training retry. Existing successful qualification is
reused only while the underlying training and evaluation implementation remains
unchanged; the recovery runtime and parent state are recorded separately.

## Evidence and License

Existing offline experiments established the training, full-state recovery,
validation-selection and eight-rank testing workflow. They do not establish
official leaderboard or closed-loop performance. This import only verifies
source integrity, config dependency closure and lightweight repository checks.

Keep [LICENSE](upstream/LICENSE) and upstream authorship when redistributing.
The parent repository's license does not replace dataset or checkpoint terms.
