# BEVHeight (Vehicle Adaptation)

## Reproduce from a Fresh Checkout

Model key: `bevheight`. Initializer catalog key: `resnet50_v1`.

1. Create the model's isolated [environment](../../../docs/reproduction/environments.md); install its native operators and retain the resolved package versions.
2. Acquire authorized [GT/RGB Virtual data and the initializer](../../../docs/reproduction/assets.md), then generate the shared [infos and frozen splits](../../../docs/reproduction/data.md).
3. Set the following model selection, then follow the complete [installation-to-evaluation workflow](../../../docs/reproduction/detection.md). Follow the common detector qualification and formal commands, then the height-specific workflow.
4. Keep outputs outside the checkout. Accept recovery/evaluation receipts before launching a formal run; select on Val and report Test separately.

```bash
export MODEL=bevheight
python scripts/reproduction/assets.py list --model "$MODEL"
python scripts/reproduction/assets.py show --asset resnet50_v1
```

No trained checkpoint package is listed for distribution; train from the documented public initializer.

[Current verification scope](../../../docs/reproduction/validation.md) distinguishes CPU contracts, historical HCU evidence and new accelerator checks. The detailed sections below retain their original variant, schedule and resolution; do not mix historical recipes with the explicit native-image workflow above.


The original [BEVHeight](https://github.com/ADLab-AutoDrive/BEVHeight) is pinned at
`dfc9cba0769d04461d45dfd985469a5c1433faf0`. Its roadside HeightNet, DID height
discretization, voxel pooling and BEVHeightHead remain distinct from
[BEVHeight++](../bevheight_plus/README.md). This four-camera vehicle adaptation
is not an official roadside reproduction or a ++ height-only configuration.

## Architecture and Geometry

R50/SECONDFPN feeds native HeightNet, DID (alpha=1.5, 90 bins over [-4,2)) and
native voxel pooling/BEVHeightHead. It is a **single-frame model**, with no
invented temporal queue or extra dense height supervision. Each of the five
2 Hz phases uses its current anchor; historical raw frames remain available to
other models through common infos.

The model-local projection uses signed heights relative to current model-LiDAR
z=0, not a physical road plane, and excludes invalid ray intersections. Calibration
and box coordinates follow the shared canonical coordinate system. Four-camera
inputs use 1280x704 with `--image-input original`; native optimizer/losses stay
local. Mixed anchors default to GT:Virtual = 1:1.

Current camera images and calibrations are sufficient for both training and
inference. No LiDAR auxiliary labels are consumed by this branch. Detection
targets exist only during training; evaluation is sensor-only.

## Environment and Qualification

Use [requirements-reproduce.txt](requirements-reproduce.txt) in an isolated Linux
environment with ABI-matched Torch/MMCV operators. This branch uses the vendored
MMDetection3D 1.0.0rc6, unlike the ++ fork. Import each model in a fresh interpreter.
The native voxel pooling binding has a minimal modern-Torch header/API update;
its mathematical kernel is unchanged and the source manifest records the change.

```bash
python -m tasks.detection_3d.common.models --model bevheight --verify-source
MAX_JOBS=2 python -m tasks.detection_3d.bevheight_plus.build_ops \
  --model bevheight --build-dir /absolute/isolated-cache/bevheight
python -m tasks.detection_3d.common.models --model bevheight --check-environment
torchrun --master-addr=127.0.0.1 --master-port=29542 --nproc_per_node=8 \
  -m tasks.detection_3d.common.benchmark \
  --model bevheight --arm gt_virtual --infos /absolute/infos \
  --pretrained /absolute/resnet50-0676ba61.pth --output /absolute/new-height-run \
  --image-input original --budget 100000 --height-recipe mixed100k_v1 \
  --sampling-policy balanced --seed 0 --smoke --smoke-steps 4 \
  --stop-after 2 --workers 1
```

Resume with the same arguments, replacing `--stop-after 2` with
`--resume /absolute/new-height-run/checkpoint_000002`. Choose an unused rendezvous
port when running checks concurrently. Common data preparation,
ImageNet weight acquisition, box metrics and split rules are in the
[shared guide](../common/ADDITIONAL_MODELS.md). Datasets and trained model weights
are not bundled. `adapter()` and `model_config()` are import-safe public APIs.

## Formal GT-only and Mixed Recipe

`mixed100k_v1` trains **100K updates** from ImageNet R50, not from a short smoke
or an older detector. Use eight ranks, global batch 8 (4 GT + 4 Virtual for Mixed,
8 GT for GT-only), seed 0,
FP32, original 1280x704 images and existing five-phase 2 Hz infos. The model stays
single-frame throughout. AdamW uses peak LR 2.5e-5, weight decay 1e-7, 500-update
warmup from 0.001 of peak, cosine decay to 0.001 of peak, and gradient clipping
at 5. There is no EMA or BEVHeight++ depth-parent transfer in this branch.

After the exact recipe's eight-rank save/resume qualification (directory named
`height` under the qualification root), start a fresh isolated workflow:

```bash
python -m tasks.detection_3d.bevheight_plus.workflow \
  --model bevheight --root /absolute/new-formal-height \
  --arm gt_virtual \
  --qualification /absolute/qualified-height \
  --infos /absolute/infos --pretrained /absolute/resnet50-0676ba61.pth
```

Use `--arm gt_only` for the matched GT-only control, including its save/resume
qualification. The recipe name remains `mixed100k_v1` for checkpoint compatibility;
it does not override the explicit arm. Qualification for GT-only does not qualify
a Mixed run. Keep each arm in its own output directory.

Every 2K updates saves full state and performs eight-rank validation, then
resumes training. Select maximum validation mAP from 12K onward after domain
coverage, breaking ties at the earlier step, and test once. No test data are
used for training or checkpoint selection. The shared launcher does not unify
the two models' architectures or temporal behavior.

See [integration validation](../../../docs/bevheight-integration.md); smoke loss
or checkpoint recovery does not establish convergence or mAP performance.
Upstream retains its [MIT license](upstream/LICENSE) and embedded component notices.

## Optional Execution Optimization

The opt-in `--height-efficiency --workers 4` path uses pinned-memory loading,
grouped loss logging and a BEVHeight-specific grouped count reduction. The six
native task heads share one count collective instead of twelve scalar
collectives; loss normalization stays on-device. This preserves the single-frame objective, FP32,
sampler, optimizer or schedule. Existing runs require an explicit full-state
continuation into a separate output directory, not an implicit retry.
It requires a separate successful Height qualification; a successful ++ probe
does not qualify this model. Do not enable it merely to increase device use.

For this path, exponential box dimensions that underflow to exactly zero are
represented by the smallest normal positive FP32 value after decoding. All
positive dimensions, scores, labels and candidates are retained; nonfinite or
negative predictions still fail validation. This is a numerical representation
repair, not a correction of unrealistic boxes or evidence of improved mAP.
Original failed predictions and the full checkpoint must remain available for
comparison, and complete validation is required before resuming the failed run.

For loss/gradient qualification, compare native and optimized losses on cloned
copies of the **same forward tensors**, including empty-target cases. This
isolates the changed loss calculation from nondeterministic backbone/BEV-pooling
reductions across separate HCU forwards. It is not a claim of bitwise-identical
end-to-end training. The independent 2K probe also checks paired anchor/image/
target hashes and eight-rank save/resume; see the integration report for results.
