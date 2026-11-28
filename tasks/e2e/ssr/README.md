# SSR Four-Camera Adapter

## Reproduce from a Fresh Checkout

Model key: `ssr`. Initializer catalog key: `resnet50_legacy`.

1. Create the model's isolated [environment](../../../docs/reproduction/environments.md); install its native operators and retain the resolved package versions.
2. Acquire authorized [GT/RGB Virtual data and the initializer](../../../docs/reproduction/assets.md), then generate the shared [infos and frozen splits](../../../docs/reproduction/data.md).
3. Set the following model selection, then follow the complete [installation-to-evaluation workflow](../../../docs/reproduction/e2e.md). Follow the SSR-specific performance gate and schedule notes; the default fresh profile is 40K, not the historical extended 100K.
4. Keep outputs outside the checkout. Accept recovery/evaluation receipts before launching a formal run; select on Val and report Test separately.

```bash
export MODEL=ssr
python scripts/reproduction/assets.py list --model "$MODEL"
python scripts/reproduction/assets.py show --asset resnet50_legacy
```

Trained packages: `ssr_gt_only_best`, `ssr_gt_virtual_best`. These require owner authorization and do not include full recovery state.

[Current verification scope](../../../docs/reproduction/validation.md) distinguishes CPU contracts, historical HCU evidence and new accelerator checks. The detailed sections below retain their original variant, schedule and resolution; do not mix historical recipes with the explicit native-image workflow above.


**Native images:** build a new runtime with
`--image-protocol gt_virtual_fourcam_native_v2` for 1280 x 704 input.
See [image protocol and qualification requirements](../common/IMAGE_PROTOCOL.md).
Existing examples/results below retain v1 unless explicitly labeled otherwise.

Native SSR token selection, latent BEV world model and waypoint loss, using the
[shared E2E protocol](../common/README.md). `upstream/` is the pinned, adapted source of
[PeidongLi/SSR](https://github.com/PeidongLi/SSR); its Apache-2.0 license remains
in that checkout. The runtime manifest records the exact commit and adapter files.

## Build

```bash
python tasks/e2e/common/build_native_runtime.py --model ssr \
  --destination /absolute/new-runtime/ssr
```

Use a separate legacy OpenMMLab environment (MMCV 1.x with real compiled ops,
MMDetection 2.x, compatible MMDetection3D, Torch/Torchvision). Preserve the
upstream environment instructions. The local HCU qualification additionally
uses `common/requirements-legacy-extra.txt`; this is not a CUDA lockfile.

`adapter.py` changes camera count to four and consumes the existing frozen
infos. Qualification uses native random initialization, not a claimed paper
checkpoint. Train input contains previous/current/next images; the next image
is only the native world-model training target. Prediction loads only causal
history and the route command. Source RGB is 1280x704; model input is 704x256.

`bootstrap.py` registers the native components without constructing the unused
nuScenes dataset. It does not replace deformable attention or change losses.

## Verification Status

The 2026-10-21 HCU `ssr-v8` runtime passed both GT-only and GT+Virtual: eight-rank
training to update 2, an independent-process full-state restore to update 4,
and complete validation with 340 predictions / 220 complete futures. This does
not establish pretrained accuracy, CUDA compatibility or a formal campaign.
See [qualification commands and evidence](../common/FIVE_MODEL_STATUS.md).
Do not start a formal campaign from a four-update qualification checkpoint.

## Single-Stage Formal Experiment

`formal.py` and `formal_protocol.py` implement independent GT-only and GT+Virtual
runs: 40K updates, seed0, eight devices/global batch8, identical ImageNet R50 and
native head initialization. No separate perception Stage1 is required.

GT has 9,728 eligible anchors; Mixed has 9,728 GT + 40,356 Virtual. Only sequence
endpoints lacking the next 0.5-second RGB world-model target are excluded. Other
partially observed futures keep native masks. Original indexes/splits are unchanged.
Uniform pooled random permutations give approximately 19.42% GT / 80.58% Virtual,
not fixed 1:1 batches. Equal steps/batch do not equalize GT exposure or wall time.

AdamW uses LR5e-5, backbone multiplier0.1, weight decay0.01, clipping35, 500-update
linear warmup from one third, and cosine minimum ratio0.001 at40K. Native FP32,
four 704x256 inputs, deterministic resize/bottom crop, native GridMask, accepted
image prefetch(ahead2) and DDP bucket views are retained.

Every2K updates saves complete model/optimizer/scheduler/per-rank RNG and consumed
sampler cursor, evaluates full GT val340/eligible220 on eight ranks, then resumes.
Validation briefly pauses that arm; it is not deferred until training ends.
Minimum mean prefix-L2 among twenty candidates selects the checkpoint (earlier
step on ties), then GT test578/eligible374 runs once. Legacy `obj_col` is GT
footprint collision, not predicted center collision; report `obj_box_col` correctly.

Run inside a **new materialized runtime** with these two files and the accepted
prefetch adapter (`TRAIN_FRAME_OFFSETS=(-1,0,1)` and `FourCameraData.images`). The
accepted parent is `ssr-perf-v1`; earlier `ssr-v8` lacks these interfaces.

```bash
python formal.py prepare --root /new/experiment --infos /frozen/infos \
  --backbone /weights/resnet50-19c8e357.pth \
  --qualification /receipts/native-summary.json \
  --performance /receipts/performance-summary.json
# On separate idle eight-device nodes with identical paths:
python formal.py run --root /new/experiment --arm gt_only --scope startup
python formal.py run --root /new/experiment --arm gt_virtual --scope startup
# After both new sampler/scheduler/recovery checks pass:
python formal.py run --root /new/experiment --arm gt_only --scope formal
python formal.py run --root /new/experiment --arm gt_virtual --scope formal
```

Code, data indexes, initializer and protocol are frozen. Duplicate attempts fail
closed; failures preserve evidence and are not automatically retried. Accepted
native model checks are reused. See the deployment record (local-only artifact, not distributed).

### Native 1280 x 704 Campaigns

For a v2 image runtime, `prepare` also requires
`--image-qualification /receipts/native-image-qualification.json`: both arms must
have eight-rank training/recovery and complete 340-sample validation from that
exact runtime. The bounded `image_probe` receipt alone is insufficient.
Do not initialize a formal experiment from the qualification's four-step weights.

The formal runner may live in a separate directory from the frozen model runtime.
Use its absolute path with the runtime as the working directory and on `PYTHONPATH`.
The protocol freezes both runner files separately, and child jobs invoke the same
absolute runner path. This allows missing validation to be added to an unchanged,
already checked model runtime without rerunning its successful training/recovery.

Native campaigns default to the 40K budget, optimizer, pooled sampler and periodic
validation above, but use identity image geometry, `prefetch=0` and disabled DDP
bucket views until native-resolution acceleration is independently accepted.

### Explicit Budget Extensions

The paired native campaign was extended to a total of 100K on 2026-10-29 at its
common 2K full-state checkpoint. Keep the parent protocol, runner and results
immutable; deploy the updated runner in a separate continuation directory.
`extend --parent-root PARENT --root CHILD --handoff RECEIPTS --total-steps 100000`
requires successful paired handoff records and the exact 2K parent manifests.
The `run --root CHILD --arm ... --scope formal` entrypoint restores each arm's
optimizer, scheduler, per-rank RNG and consumed sampler cursor. Only the remaining
cosine tail is stretched, preserving the 2K learning rate and reaching the same
minimum ratio at 100K. It does not reset warmup or change model/data settings.

The parent 2K checkpoint is validated first, followed by every 2K through 100K:
50 validation candidates, earliest minimum prefix-L2, one final test. The parent
2K checkpoint remains selectable. This is a budget extension, not a fresh 100K
schedule; previous results and resolution protocols must remain distinguishable.
