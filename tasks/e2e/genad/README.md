# GenAD Map-Free Four-Camera Variant

**Native images:** opt into 1280 x 704 with
`--image-protocol gt_virtual_fourcam_native_v2` when building a new runtime.
See [image protocols](../common/IMAGE_PROTOCOL.md); legacy runs remain unchanged.

This is an explicitly authorized **map-free adaptation**, not unchanged GenAD.
The [wzzheng/GenAD](https://github.com/wzzheng/GenAD) Apache-2.0 upstream remains
untouched. Only new runtime copies receive `map_free.py` transformations.

```bash
python tasks/e2e/common/build_native_runtime.py --model genad \
  --destination /absolute/new-runtime/genad-map-free
```

Retained: native detection, agent motion, generative/CVAE components, waypoint
L1 and agent collision objectives. Removed: map decoder/queries, map losses,
map-motion interaction and map boundary/direction constraints. No dummy maps
or zero-valued map supervision are presented as real annotations.

The adapter uses the [frozen four-camera E2E infos](../common/README.md), not a
new dataset split. Agent supervision takes the first six half-second targets
from the twelve-target source, preserving object count and validity masks.
Detection labels are cloned before native future-label conversion to avoid an
upstream in-place relabelling side effect. The source patch rejects changed
upstream anchors rather than silently applying to an unknown version.
Zero-object frames are retained: the runtime uses an explicit future-mask width
and skips assigning the legacy sampler's empty 2D box buffer to 3D targets.
Background classification and ego planning remain supervised; nonempty target
values and gradients are unchanged by these compatibility fixes.

Use a separate compatible legacy MMCV/MMDetection/MMDetection3D environment.
Qualification uses random native initialization; original map-supervised
checkpoints are not silently loaded into this altered graph. A formal weight
initialization/transfer policy must be declared before a future campaign.

The 2026-10-21 HCU `genad-v8` map-free runtime passed both GT-only and GT+Virtual:
eight-rank training to update 2, new-process model/optimizer/scheduler/RNG restore
to update 4, and complete validation with 340 predictions / 220 complete futures.
See [qualification commands and evidence](../common/FIVE_MODEL_STATUS.md).
This verifies the adapted graph, not the original map-supervised model's accuracy.
No CUDA qualification is claimed.

## Native-Image Formal Pair

New runtimes include a 100K `formal.py` entry shared with BEV-Planner, while
retaining GenAD's own graph, losses, causal three-frame history and optimizer:
AdamW LR2e-4, backbone multiplier0.1, weight decay0.01, clip35. Both arms use
ImageNet-only ResNet50 and identical seed0 heads, global batch8, 1280x704 input,
500-update warmup and a fresh100K cosine schedule. Mixed uses uniform pooled
permutations, not1:1 domain sampling. Epoch-dependent trajectory warmup must
remain disabled as in the pinned configuration.

Prepare and run `formal.py` with the same arguments as the
[BEV-Planner formal entry](../bev_planner/README.md#native-image-formal-pair).
Both new eight-rank train/restore/full-validation checks must pass first;
qualification weights never initialize formal training. Save full state and
validate every2K, select the best of50 validation candidates by prefix-L2,
then test once. A queued campaign is not evidence of a running or qualified
native-image experiment; use its startup and run receipts for actual status.
