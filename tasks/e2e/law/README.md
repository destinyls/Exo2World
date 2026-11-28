# LAW Four-Camera Adapter

## Reproduce from a Fresh Checkout

Model key: `law`. Initializer catalog key: `swin_tiny_imagenet`.

1. Create the model's isolated [environment](../../../docs/reproduction/environments.md); install its native operators and retain the resolved package versions.
2. Acquire authorized [GT/RGB Virtual data and the initializer](../../../docs/reproduction/assets.md), then generate the shared [infos and frozen splits](../../../docs/reproduction/data.md).
3. Set the following model selection, then follow the complete [installation-to-evaluation workflow](../../../docs/reproduction/e2e.md). Follow the single-stage 100K section, including native-image startup and final Test.
4. Keep outputs outside the checkout. Accept recovery/evaluation receipts before launching a formal run; select on Val and report Test separately.

```bash
export MODEL=law
python scripts/reproduction/assets.py list --model "$MODEL"
python scripts/reproduction/assets.py show --asset swin_tiny_imagenet
```

Trained packages: `law_gt_only_best`, `law_gt_virtual_best`. These require owner authorization and do not include full recovery state.

[Current verification scope](../../../docs/reproduction/validation.md) distinguishes CPU contracts, historical HCU evidence and new accelerator checks. The detailed sections below retain their original variant, schedule and resolution; do not mix historical recipes with the explicit native-image workflow above.


**Native images:** opt into 1280 x 704 with
`--image-protocol gt_virtual_fourcam_native_v2` when building a new runtime.
See [image protocols](../common/IMAGE_PROTOCOL.md); legacy runs remain unchanged.

Upstream: [BraveGroup/LAW](https://github.com/BraveGroup/LAW), Apache-2.0.
The clone is untouched; `adapter.py` is copied into an isolated runtime.

```bash
python tasks/e2e/common/build_native_runtime.py --model law \
  --destination /absolute/new-runtime/law
```

The native SwinTransformer3D, waypoint decoder, history waypoint supervision
and world-model reconstruction objective are retained. Four physical camera
views replace six. The adapter reads four causal frames from the same 2Hz phase
and uses the [shared split, projection and evaluation](../common/README.md).
Inference metadata excludes GT future trajectories and masks. Missing sequence
history repeats the earliest available frame; it never takes a future image.

Use LAW's legacy OpenMMLab dependencies in a separate environment. Its custom
Swin implementation also requires `timm`, MMEngine and its imported `ipdb`;
see `../common/requirements-legacy-extra.txt`. Do not mix plugin registrations
with SSR or GenAD in one process. Qualification explicitly sets both
`pretrained=None` and `pretrained2d=False`, disables downloads, and does not
measure pretrained model quality.

The 2026-10-21 HCU `law-v8` runtime passed both GT-only and GT+Virtual: eight-rank
training to update 2, independent-process model/optimizer/scheduler/RNG recovery
to update 4, and validation with 340 predictions / 220 complete futures.
See [qualification commands and evidence](../common/FIVE_MODEL_STATUS.md).
Those qualification weights are not pretrained performance results.

## Native-Image 100K Pair

`formal.py` is an opt-in, single-stage campaign runner. Build a **new** native
runtime, then prepare its independent experiment root:

```bash
python tasks/e2e/common/build_native_runtime.py --model law \
  --destination /absolute/new-runtime/law-native \
  --image-protocol gt_virtual_fourcam_native_v2
cd /absolute/new-runtime/law-native
python formal.py prepare --root /absolute/new-experiment \
  --infos /absolute/frozen-e2e-infos \
  --backbone /absolute/swin_tiny_patch4_window7_224.pth \
  --qualification /absolute/five-model-qualification/summary.json
python formal.py campaign --root /absolute/new-experiment
```

Use the Swin-Tiny 2D initializer referenced by the upstream configuration:
<https://download.openmmlab.com/mmaction/v1.0/recognition/swin/swin_tiny_patch4_window7_224.pth>.
Its SHA256 is frozen at preparation. The upstream inflation into SwinTransformer3D
is retained. Both arms start with identical seed0 parameters, independently of
the startup-check weights. `timm==0.9.12` is additionally needed by the native
Swin implementation; install dependencies separately from active experiments.

- Four-camera 1280 x 704 RGB; four causal frames from the same 2Hz phase.
- Eight ranks, global batch 8, native FP32, AdamW 5e-5, backbone multiplier 0.1,
  weight decay 0.01, gradient clipping 35. Fresh 100K cosine schedule with
  500-step linear warmup and minimum ratio 0.001.
- Uniform random permutations of the complete eligible pool. Mixed sampling
  follows dataset counts, not a fixed 1:1 quota. Counts and file hashes are
  written to `protocol.json`; incomplete future masks remain respected.
- Both arms must first pass native-image updates 0->2, independent-process
  full-state recovery 2->4, and complete eight-rank GT validation. The campaign
  then runs GT-only 100K followed by GT+Virtual 100K on the same leased node.
- Every 2K: full model/optimizer/scheduler/per-rank RNG/sampling-cursor checkpoint
  and validation. All 50 candidates participate in lowest average prefix-L2
  selection, earlier step breaking ties; the selected model is tested once.
- Frozen validation has 340 predictions / 220 complete futures; test has
  578 / 374. Existing evaluator formulas, splits and collision naming are retained.
- Native acceleration is disabled until separately qualified. No AMP, batch
  reduction, image resizing, loss removal or test-set tuning is implicit.

The campaign refuses an occupied HCU node and duplicate dispatch, and stops on
failure. Check `campaign_status.json`, `startup/<arm>/ready.json`, and
`runs/<arm>/status.json`; a running startup is not yet formal training.
