# Paired Occupancy Experiments

`tools.train` and `tools.train_campaign` support TPVFormer, SurroundOcc,
STCOcc, FB-OCC, GaussianFormer and SparseOcc with independent GT-only and GT+Virtual arms. Each arm uses seed 0,
100,000 updates, eight devices, FP32 and one sample per rank. GT-only draws
8 GT anchors per update; Mixed draws 4 GT and 4 Virtual anchors through
independent shuffled cycles. This is equal update budget, not equal GT exposure.

The existing frozen five-phase infos contain 10,368 GT and 43,011 Virtual
training anchors, 1,620 GT validation anchors and 2,754 GT test anchors.
All inputs retain four cameras at 1280 x 704. The common occupancy target is
the exact 0.1 m to 0.4 m aggregation documented in [README.md](README.md).

| Model | Initialization | Peak LR / backbone multiplier | Clip | Warmup | Input history |
| --- | --- | --- | --- | --- | --- |
| TPVFormer | FCOS3D R101-DCN backbone and FPN | 2e-4 / 0.1 | 35 | 500, from 1e-5 | Current |
| SurroundOcc | Same R101-DCN backbone; native 512-channel FPN and OCC head initialized with seed 0 | 2e-4 / 0.1 | 35 | 500, from 1e-5 | Current |
| STCOcc | Upstream BEVDet image tower and compatible depth/forward layers; changed depth-bin and 3-D/OCC layers seeded | 1e-4 / 1.0 | 5 | 200, from 1e-7 | -1 s, -0.5 s, current |
| FB-OCC | Official R50 depth-pretrain image backbone, neck and depth net; OCC/fusion layers seeded | 2e-4 / 1.0 | 5 | 200, from 2e-7 | Current |
| GaussianFormer | FCOS3D R101-DCN backbone; native 128-channel neck and Gaussian layers seeded | 2e-4 / 0.1 | 35 | 500, from 1e-5 | Current |
| SparseOcc | nuImages R50 backbone; native neck/decoder/head seeded | 5e-4 / 0.1 | 35 | 500, from 1e-5 | Eight frames, 0.5 s spacing |

All use AdamW, weight decay 0.01 and a declared 100K cosine schedule ending
at 1e-6. The STCOcc cosine schedule is an adaptation, not its original step
schedule. STCOcc uses real LiDAR depth supervision only during training,
native multi-scale occupancy losses and independent-anchor history resets;
this does not reproduce the upstream persistent 16-frame streaming protocol.
SurroundOcc retains its native multi-scale losses. Existing qualified geometry,
classes, operators and precision remain unchanged. Model recipes differ across
families, but are identical between the two arms of a family.

GaussianFormer uses the independently qualified `gaussian_runtime.sh` environment
and native HCU Gaussian/deformable/sparse operators, not dense substitutes.
Set `OCC_GAUSSIAN_ENV` to its existing read-only environment for every invocation.
SparseOcc retains its qualified PyTorch multi-view sampling path and assigns
`sampling_offset` parameters the same 0.1 LR multiplier as the image backbone.
Its 100K cosine schedule and absolute warmup follow this benchmark, not the native
epoch-based step schedule. The same semantic-only target adapter and missing-history
policy used in qualification remain in effect; these are not official leaderboard recipes.

FB-OCC retains the qualified current-frame path (`do_history=False`) and real
LiDAR depth supervision during training. Its 100K cosine schedule, FP32 and
independent-anchor sampling follow this paired benchmark, not the upstream
16-frame streaming, step schedule or EMA recipe. Both arms use the same official
`r50_256x705_depth_pretrain.pth` initializer with its SHA256 recorded. All image
and depth tensors must match exactly; no pretrained occupancy head is loaded.
Disabled camera embeddings are zeroed without consuming RNG, avoiding native
uninitialized state in a branch multiplied by zero.

STCOcc retains its native 88 depth bins (`[1, 45, 0.5]`). Its official detection
initializer has 59 bins. Only the explicitly checked bin-dependent cost-volume,
fusion-input and depth-output tensors are freshly initialized when their shapes
differ; compatible depth weights and the complete image backbone/neck are loaded.
Unexpected missing or incompatible image/depth tensors remain errors. The exact
loaded and freshly initialized keys are recorded in the run protocol.
The native disabled camera-embedding branch is initialized to finite zeros:
its otherwise uninitialized allocation is still multiplied by zero in forward.
This avoids rank-dependent state and potential NaN propagation without changing
the active branch or consuming additional random numbers.

Each new arm first performs two updates, saves all eight rank states, exits,
and resumes in another process for two updates and the same 16 held-out GT
anchors. Both arms must pass exact state restoration, rank coverage, matching
initial model hashes and matching scientific settings before starting fresh
formal training. Qualification weights never initialize the formal runs.
Native source/build directories and rank logs are isolated by invocation ID,
including when container process IDs repeat.

Every 2K updates, training saves full state and evaluates the entire GT
validation split. The highest occupied semantic mIoU among all 50 candidates
selects the final model; ties prefer the earlier step. That model is tested
once on the GT test split. Reports retain per-class IoU, occupied IoU, confusion
matrices and exact eight-rank coverage. Derived label validity is used because
official visibility masks are unavailable; these are not official Occ3D scores.

Keep all periodic model weights, metrics and logs, and the latest two plus
validation-best complete recovery states. Only superseded full states created
by that run are retired, with a receipt. Source data and other experiments
remain read-only. Use a separate source package and output directory per new
experiment; do not edit a running experiment's frozen source.

For a new arm, run `tools.train_campaign --config /absolute/config.json` in
its dedicated runtime. It is a one-shot fresh launcher. For an authorized
continuation, `tools.resume_campaign --config ... --checkpoint ... --operation ...`
uses the original frozen trainer and checks its existing contract. Keep the
source, configuration and schedule of resumed experiments unchanged. The
[TPVFormer recipe](tpvformer/TRAINING.md) documents its original experiment.
