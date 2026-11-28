# BEV-Planner Four-Camera Adapter

## Reproduce from a Fresh Checkout

Model key: `bev_planner`. Initializer catalog key: `resnet50_legacy`.

1. Create the model's isolated [environment](../../../docs/reproduction/environments.md); install its native operators and retain the resolved package versions.
2. Acquire authorized [GT/RGB Virtual data and the initializer](../../../docs/reproduction/assets.md), then generate the shared [infos and frozen splits](../../../docs/reproduction/data.md).
3. Set the following model selection, then follow the complete [installation-to-evaluation workflow](../../../docs/reproduction/e2e.md). Follow the single-stage 100K section, including native-image startup and final Test.
4. Keep outputs outside the checkout. Accept recovery/evaluation receipts before launching a formal run; select on Val and report Test separately.

```bash
export MODEL=bev_planner
python scripts/reproduction/assets.py list --model "$MODEL"
python scripts/reproduction/assets.py show --asset resnet50_legacy
```

Trained packages: `bev-planner_gt_only_best`, `bev-planner_gt_virtual_best`. These require owner authorization and do not include full recovery state.

[Current verification scope](../../../docs/reproduction/validation.md) distinguishes CPU contracts, historical HCU evidence and new accelerator checks. The detailed sections below retain their original variant, schedule and resolution; do not mix historical recipes with the explicit native-image workflow above.


**Native images:** opt into 1280 x 704 with
`--image-protocol gt_virtual_fourcam_native_v2` when building a new runtime.
The projection frustum follows this size. See [image protocols](../common/IMAGE_PROTOCOL.md).

Upstream: [NVlabs/BEV-Planner](https://github.com/NVlabs/BEV-Planner).
This uses `configs/bev_next/bev_planner.py`, the native no-map, no-ego-status
baseline. It is **not** the ego-status variant or a map-supervised replacement.

```bash
python tasks/e2e/common/build_native_runtime.py --model bev_planner \
  --destination /absolute/new-runtime/bev-planner
```

Use an independent compatible legacy OpenMMLab environment. `bootstrap.py`
loads the installed MMDetection3D framework, then selectively registers the
upstream camera baseline's ResNet/FPN, depth, projection, transformer and planner
components. It compiles the fork's own BEV pooling sources in a private Torch
extension cache. The checkout's full LiDAR/map registry is not imported.
This explicit compatibility adapter does not bypass upstream version checks
or substitute fake/dense BEV pooling. Do not mix it with another plugin in one
Python process. The verified package versions are in the linked evidence.

`adapter.py` supplies camera-to-model extrinsics, original intrinsics and the
same resize/crop post-transform as the other E2E models. GT future displacements
are converted to cumulative trajectories for the native training loss, which
differentiates them internally. Inference never receives future labels.
The baseline disables history fusion and ego status; each independent anchor
resets the native memory. Data/splits follow [common](../common/README.md).

The 2026-10-21 HCU `bev-planner-v8` runtime passed both GT-only and GT+Virtual:
native BEV pooling, eight-rank training to update 2, independent-process full
state recovery to update 4, and full validation with 340 predictions / 220
complete futures. See [commands and evidence](../common/FIVE_MODEL_STATUS.md).
These checks are not trained-model accuracy or CUDA qualification.

## Native-Image Formal Pair

New native runtimes include `formal.py` and `formal_protocol.py`. The explicit
100K campaign uses the same ImageNet-only ResNet50 and seed0 initialization in
both arms, global batch8, native AdamW LR1e-4/backbone multiplier0.1, cosine
schedule with 500-update warmup, and uniform pooled sampling without a fixed
domain quota. Images remain 1280x704. No vector map or ego-status shortcut is added.

Prepare with `formal.py prepare --root <new-root> --infos <frozen-infos>
--backbone <ImageNet-R50> --qualification <accepted-adapter-summary.json>`.
On separate reserved eight-device hosts, run `formal.py run --root <root>
--arm <gt_only|gt_virtual> --scope startup`. Both new native-image train/restore/
full-validation checks must pass before either arm uses `--scope formal`.
Formal initialization is fresh, not the four-update qualification weights.

Full-state saving and held-out GT validation occur every2K. After all50
candidates, lowest mean prefix-L2 selects the checkpoint (earlier on ties),
followed by one held-out test. Failures stop without automatic retry. Existing
LAW, SSR and DiffusionDrive runtimes are unchanged. The paired queue can run
this model before GenAD, advancing only after both arms finish successfully.

The pinned checkout has NVIDIA Source Code License-NC notices and no root
license file found during integration. Preserve notices and keep this source
out of a public redistribution bundle until its licensing is resolved.
