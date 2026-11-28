# E2E Image Resolution Protocols

All eight adapters expose an opt-in native-image protocol. Existing runs and
default builders retain their historical resolution; enabling this option does
not modify a running experiment or authorize a new formal campaign.

## Geometry

All sizes below are **width x height**. Native means the GT/Virtual dataset's
stored **1280 x 704 RGB**, not the earlier 1920 x 1080 camera/rendering space.

| Protocol | Stored RGB | Backbone input | Image-space transform |
| --- | --- | --- | --- |
| `gt_virtual_fourcam_v1` | 1280 x 704 | 704 x 256 | Existing model-specific resize/crop recipe, unchanged |
| `gt_virtual_fourcam_native_v2` | 1280 x 704 | 1280 x 704 | Identity; no resize, crop, rotation or flip |

The native tensor is `[B, 4, 3, 704, 1280]`, with an additional temporal axis
where required by a model. Normalization, photometric augmentation and GridMask
remain model-specific. Identity geometry is not a claim of identical training
augmentations or temporal architectures across models.

Camera order, 2 Hz temporal streams derived from all five 10 Hz phases, data
splits, coordinate conversion, target horizons and evaluation formulas are
unchanged. In native mode, `lidar2img` uses the existing dataset intrinsic and
extrinsic matrices without a resize/crop affine. BEV-Planner's projection
frustum and GaussianAD's image-size metadata follow the actual tensor size.

## Build a New Runtime

Run from the repository root. The destination must not exist.

```bash
python tasks/e2e/common/build_native_runtime.py --model ssr \
  --destination /absolute/new-runtime/ssr-native \
  --image-protocol gt_virtual_fourcam_native_v2
```

The same entry supports `law`, `bev_planner`, `genad` and `gaussianad`.
For the other three models:

```bash
python tasks/e2e/diffusiondrive/build_two_stage.py \
  --destination /absolute/new-runtime/diffusiondrive-native \
  --image-protocol gt_virtual_fourcam_native_v2
python tasks/e2e/sparsedrive/build_runtime.py \
  --destination /absolute/new-runtime/sparsedrive-native \
  --image-protocol gt_virtual_fourcam_native_v2
python tasks/e2e/momad/build_runtime.py \
  --destination /absolute/new-runtime/momad-native \
  --image-protocol gt_virtual_fourcam_native_v2
```

The builder freezes `image_protocol.json` and records it in the runtime
manifest. Run configuration/qualification commands from the selected runtime
as described in each model README. Do not edit the frozen JSON in an existing
runtime or overlay source changes into a running job.

## Recovery and Qualification

- Native qualification checks actual input dimensions and records the protocol
  in full-state checkpoints. Legacy weights are not implicitly accepted as a
  native resume or Stage1-to-Stage2 transfer. Fresh initialization from the
  documented backbone remains supported.
- DiffusionDrive, SparseDrive and MomAD must use native Stage1 and native Stage2
  together. Their training and evaluation entries reject a protocol mismatch.
- Preserve the agreed global batch, sampling policy, learning-rate schedule and
  temporal windows. Do not silently lower these when an original-resolution
  configuration exceeds device memory; that requires a separate experiment
  decision or validated memory optimization.
- The image area is five times the old 704 x 256 input. Memory and step time
  must be measured per model; area alone does not predict either exactly.
- A short train/resume/prediction check is **not full validation or evidence of
  convergence**. Qualification from the old resolution is not sufficient for
  a native formal run. In particular, SSR's native formal `prepare` additionally
  requires `--image-qualification` from the same runtime's paired eight-rank
  qualification with full validation/recovery. Legacy acceleration evidence
  does not automatically enable native prefetch or DDP bucket views.

`e2e_common.image_probe` is a bounded eight-rank smoke entry for the five native
adapters after the existing qualifier's 2-step -> resume-to-4-step check. It
checks real RGB dimensions, unchanged camera projections and eight finite
causal predictions. Its receipt explicitly sets `full_validation_tested=false`;
it must not be used to pass the formal qualification gate.

Local regression tests are in `tests/test_e2e_image_protocol.py`; they cover
pixel preservation, projection geometry, all-split configuration, checkpoint
separation, actual tensor guards and unchanged legacy behavior.
