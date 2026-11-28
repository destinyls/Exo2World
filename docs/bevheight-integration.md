# BEVHeight Family Integration

## Scope

Implement BEVHeight++ vehicle branch first, then the original BEVHeight with an
explicit vehicle adaptation. Share existing sampling, infos, evaluation and state
management, while preserving model architecture, losses, optimizers and history
differences. Existing frozen experiments and original datasets are unchanged.
The initial qualification below did not authorize formal training. A subsequent
user-approved Mixed-only campaign uses the explicit recipe described below;
publishing remains outside its scope.

| Property | BEVHeight++ | BEVHeight |
| --- | --- | --- |
| Architecture | Native depth/height fusion | Native HeightNet/DID |
| Initialization | ImageNet, depth stage, allowlisted frozen transfer | ImageNet |
| Observations | Current + 8 historical, 0.5 s interval | Current only |
| Auxiliary point targets | Current depth and signed height | None |
| Height bins | Uniform [-4,2), 80 | DID alpha=1.5 [-4,2), 90 |
| Reference | Current model-LiDAR z=0, signed camera offset | Same explicit reference |
| Native framework | Own MMDetection3D rc4 fork | Vendored rc6 |

Four cameras, 1280x704 qualification input, shared five-phase 2 Hz anchor infos
from unchanged 10 Hz data, balanced Mixed 4 GT + 4 Virtual over eight ranks.
The chosen reference is not a fitted ground plane. This distinction and height
range coverage must be retained in future scientific experiment descriptions.

## Validation Record

Local geometry/encoding, shared-interface and source-export regression is covered
by `tests/test_bevheight_integration.py`, the common test suite and source tests.
Real GT/Virtual four-camera HCU projection round trips: maximum error below
2e-9 m using double-precision geometry. Camera offsets are approximately
-0.58 to -0.62 m, demonstrating why an absolute-value road-height assumption
would be incorrect here. Each camera produced nonempty paired depth/height
supervision. Very high points outside [-4,2) are not height targets.

An isolated container on a previously idle eight-HCU node uses read-only mounts
for existing code, data and dependencies. Only the new qualification directory
is writable; existing experiments are not restarted or modified.
BEVPoolv2 reuses a binary only after exact native source comparison; original
voxel pooling was independently built against Torch 2.7.1 / HIP 6.3.25405.

The measured environment is Python 3.10.12, Torch 2.7.1+das.opt1.dtk25042,
torchvision 0.22.0, NumPy 1.23.5, MMCV-full 1.7.2, MMDetection 2.28.2,
MMSegmentation 0.30.0 and nuScenes-devkit 1.1.10. Native framework forks are
model-local as shown above; they must not be loaded together in one interpreter.

The final `v4` source completed the following real-data qualification on
2026-10-21. All six start/resume launchers exited successfully.

| Path | Forward/backward | Eight-rank full-state restore | Sensor-only evaluation |
| --- | --- | --- | --- |
| BEVHeight++ depth | Four updates, finite loss/gradients | Save 2, independent process resumes 3-4 | 16 GT frames, no missing/duplicates |
| BEVHeight++ fusion | New branch gradients, transferred parameters frozen | Save 2, independent process resumes 3-4 | 16 GT frames, no missing/duplicates |
| BEVHeight | Native HeightNet gradients | Save 2, independent process resumes 3-4 | 16 GT frames, no missing/duplicates |

Both checkpoints contain optimizer and all eight rank states. Restore records
confirm strict model loading and RNG restoration; schedule positions and the
4 GT + 4 Virtual sampling coverage remain consistent. Fusion's depth parent
matches the completed depth checkpoint. Actual inputs are 1280x704, with nine
observations for ++ and one for the original model. The temporal branch responds
to history inputs; the single-frame branch does not invent a history path.

Local targeted regression: **122 passed**, with scoped Ruff and both source
manifest checks passing. This covers signed-height geometry, zero-height targets,
visibility pairing, empty targets, stage transfer, inference without LiDAR/labels,
public interfaces, source identity, sampling and original-resolution behavior.
The package input module is `inputs.py`, avoiding an import-order collision with
the public `adapter()` factory.

Local evidence is in `outputs/bevheight-integration/20261021/`:
`qualification_v4.json`, `operators.json` and `geometry/receipt.json`.
The visually inspected `geometry/gt_height_projection.jpg` and
`geometry/virtual_height_projection.jpg` show current-anchor point projections.
The isolated run retains full checkpoints, per-rank receipts and logs; prior
failed attempts are preserved separately rather than counted as completed runs.
The dedicated qualification container was stopped after completion.
These are bounded engineering checks, not a full validation-set mAP result.

## Deliberate Differences and Limits

- Keep both pinned native repositories and source manifests; changes live primarily
  in model-local adapters rather than edits to unrelated detector implementations.
- Signed reference-height lifting excludes horizon and behind-camera rays.
- ++ height supervision fixes upstream zero-as-missing and shifted height bins;
  depth and height correspond to the same nearest positive-depth point.
- The original native extension uses modern ATen headers instead of removed THC;
  kernel behavior is unchanged.
- The ++ legacy framework admits MMCV 1.7.2, which is tested in the isolated HCU
  environment; dependency version checks remain enabled.
- Qualification activates the declared history window. No claim is made that its
  four-step parent, absent EMA selection or bounded schedule reproduces the paper.
- The initial `v4` record predates the formal recipe. New formal entrypoints require
  `--height-recipe mixed100k_v1` and matching new qualification, not that old record.
- No formal mAP/convergence or NVIDIA CUDA qualification is claimed.

See model documentation: [BEVHeight++](../tasks/detection_3d/bevheight_plus/README.md),
[BEVHeight](../tasks/detection_3d/bevheight/README.md).

## Mixed-Only Formal Campaign

The approved 2026-10-21 recipe keeps balanced 4 GT + 4 Virtual per eight-rank
update, seed 0, FP32, four 1280x704 cameras and the existing five-phase 2 Hz infos.
Only the current anchor supplies labels; original datasets are unchanged.

| Model/stage | Updates | Initialization | Peak LR / weight decay | Temporal / EMA |
| --- | --- | --- | --- | --- |
| ++ depth | 50K | ImageNet R50 | 5e-5 / 0.01 | First 10K current-only, then 9 observations; EMA |
| ++ fusion | 50K | Final depth-50K EMA, allowlisted transfer/freeze; new branches and optimizer | 5e-5 / 0.01 | Same stage-local warmup; fresh EMA |
| Height | 100K | ImageNet R50 | 2.5e-5 / 1e-7 | Single-frame, no EMA |

Each stage has a fresh cosine schedule, 500-update warmup from 0.001 of peak,
0.001 floor and gradient clip 5. EMA decay is 0.9999 with a 2000-update ramp.
Full snapshots retain optimizer, update/schedule position, sampling coverage,
all rank RNG states and, for ++, EMA weights/counter/rank-local buffers.

Training runs validation every 2K updates. Depth Stage 1 supplies its final
50K EMA without test-based selection. Final detector stages choose validation
mAP from coverage-eligible checkpoints at 12K onward and test only the winner.
This is a new experiment, not continuation of legacy weights or a claim of
official nuScenes/roadside reproduction.

The new ++ qualification exposed skipped native task-head initialization under
MMCV's handling of ordinary `torch.nn.ModuleList`: heatmap biases were near zero
instead of the native -2.19 prior. Model-local initialization now explicitly
initializes these heads once. The initial attempt is retained; only the repaired
source is eligible for formal ++ training. Height already initializes its heads.

Current targeted local regression: **131 passed**. New eight-rank qualification
also checks the ++ 9999/10000 temporal boundary without advancing the optimizer,
EMA restoration and sensor-only inference. Formal launch requires a successful
new qualification for each model; those short-run metrics are not scientific
validation results.

### Launch Record

On 2026-10-21, the new recipe passed all six eight-rank start/resume commands:
Height `v1`, and corrected ++ depth/fusion `v2`. Every path restored step 2 to 4,
completed its real backward probes, and merged 16 sensor-only predictions with
no missing or duplicate samples. Both ++ paths verified the temporal boundary
and EMA restoration. The native heatmap prior was checked in the repaired
checkpoint. Local receipts are in `outputs/bevheight-formal/20261021/`.

The two fresh Mixed runs are concurrent on previously idle nodes:

| Model | Node | Source | Confirmed 2026-10-21 13:43 UTC+8 |
| --- | --- | --- | --- |
| BEVHeight++ | assigned-node, 8 HCU | `code_v2` | Depth 10/50K, then automatic fusion 50K |
| BEVHeight | assigned-node, 8 HCU | `code` | 1040/100K |

Remote root:
`/path/to/project/experiments/bevheight_family_mixed_100k_20261021`.
Stage logs/status/manifests live in `runs/bevheight_plus/` and `runs/bevheight/`;
`workflow.json` records orchestration and stage exit receipts are retained.
Each first update verified 4 GT + 4 Virtual across eight ranks. Actual image
shapes are `[1,9,4,3,704,1280]` for ++ (history disabled until its threshold) and
`[1,1,4,3,704,1280]` for Height. Both began from fresh ImageNet initialization,
not the four-update qualification weights. Stage 2 has not started yet.

Loss and gradients are finite, but initial heatmap losses are large; qualification
does not establish good optimization or final accuracy. No full validation mAP
was available at this startup snapshot. Check the 2K validation curve rather
than compare raw loss scales between the two architectures. Existing tasks,
datasets, environments and old results were not modified; no code was pushed.

### Execution Efficiency (2026-10-21)

The opt-in `--height-efficiency --workers 4` execution path preserves the model,
FP32, resolution, balanced anchors, losses, optimizer, LR schedule and EMA.
Before each ++ stage's 10K temporal boundary, it decodes/uploads only the four
current images instead of all 36 images. Historical calibration is retained;
the inactive native temporal layout is reconstructed on-device. At the boundary
all nine observations return automatically. Pinned-memory prefetch and grouped
logging reductions remove additional input/communication waits.

On an independent eight-HCU run on `.135`, with identical 24-update anchor
sequences and the first five timing samples excluded:

| BEVHeight++ current-only execution | Original | Optimized |
| --- | ---: | ---: |
| Median slowest-rank seconds/update | 2.9561 | 0.5016 |
| Mean input-wait seconds/update | 2.3918 | 0.0006 |
| Throughput relative to original | 1.00x | 5.89x |

This is a short current-only throughput measurement, not a 5.89x guarantee for
the full 100K workflow: active-history training, checkpoint writes and full
validation have different costs. The original production run's separate
20-sample device window averaged 23.22% compute utilization across eight HCUs;
this is not memory occupancy and is not a long-run utilization estimate.

The ++ probe passed loss/gradient checks against three unchanged-run repeats
on the same HCU environment. It is not bitwise equivalence. Both depth and
fusion then passed fresh eight-rank 2-to-4 full-state save/resume qualifications,
including EMA and the 10K temporal boundary. Evidence is under remote
`efficiency_v6/`; earlier test attempts remain available. An existing run must
use a qualified, explicit full-state continuation into a separate directory.

Height is **not qualified by the ++ result**. Its candidate failed the prescribed
per-parameter gradient comparison for one heatmap BN bias; it was not promoted.
Separately, the original Height 2K validation contains 2,221 boxes with exactly
zero dimensions among 239,873 predictions, plus unrealistic positive sizes.
Representing only zero dimensions by FP32's smallest normal positive number
retains all predictions and allows a separate validation check, but does not
repair poor localization or establish good training. Original predictions,
results and the complete 2K recovery state are preserved.

The separate Height full-validation computation produced 2.1483% mAP on 1,620
anchors, but its comparison against original predictions failed the specified
score tolerance (one checked score differed by 5.10e-6). Therefore the validation
command exited 1 and this candidate is not an accepted replacement result or
permission to resume Height. Its formal run remains stopped at 2K.

### Verified Production Continuation

At 15:42 UTC+8 on 2026-10-21, ++ was verified running at depth step 2,380/50,000
on `.162`. It had resumed the complete original checkpoint 2K into
`runs_efficient/bevheight_plus/`, without overwriting `runs/bevheight_plus/`.
The eight rank receipts confirmed optimizer step 2,000, strict model loading,
RNG restoration and EMA counter/buffer restoration. First update 2,001 retained
4 GT + 4 Virtual, 1280x704 images and the expected LR 4.980306466532909e-5.

The last ten logged windows reported a median 0.5002 seconds/update and mean
0.00067 seconds input wait. Latest loss was 22.8615 and the ten-row mean was
21.3145. A separate 20-sample window averaged 62.96% HCU compute use, versus
23.22% before transition. These are short windows, not continuous 100% use or
a whole-workflow speed guarantee. The original 2K depth EMA validation completed
at 11.9213% mAP on 1,620 anchors before switching; this is an early Stage-1
metric, not the final fusion model result.

Use the experiment root's `active_runs.json` for current paths. The original
workflow's pre-transition status is historical, not a second active training job.
Local evidence is `outputs/bevheight-formal/20261021/efficiency_v6/`, especially
`verified_transition.json`. Height was not resumed, other model jobs and original
data were not modified, and nothing was pushed to Git.

### BEVHeight Repair Qualification (2026-10-21)

The subsequent Height-only candidate `height_repair_v1/code` passed its own
qualification. It does not change the running ++ snapshot. The original 2K
checkpoint, optimizer, eight rank states and failed predictions remain intact.

The loss optimization combines the six heads' twelve count collectives into
one device-side reduction. The native normalization, loss weights, FP32,
optimizer, schedule and sampling are unchanged. Native and optimized losses
were evaluated on cloned copies of the same real 2K forward outputs: all eight
ranks passed, with maximum output-gradient difference **0**. This tests the
changed calculation directly instead of conflating independent HCU forward
noise with a code difference. It does not promise bitwise-equivalent training.
The normal/empty-target CPU checks, including simulated eight-rank reduction,
passed; 32 related tests and targeted Ruff checks passed.

Both timing branches restored the original 2K full state and consumed the same
40 anchors per rank, with identical image/target hashes. Excluding the first
eight timing samples, median slowest-rank time was **0.5285 -> 0.5053 s/update**
(4.38% less time; 4.58% greater throughput); mean input wait was
**0.005002 -> 0.000243 s**. All eight ranks produced finite positive-size
predictions after the optimized 40-update branch. Fresh eight-rank save at
step 2, resume to step 4 and inference qualification also exited successfully.
These are short measurements, not whole-run speed guarantees.

The original cached 2K predictions were repaired and evaluated separately on
all **1,620** validation anchors, with eight-rank coverage and no duplicate or
missing sample. All **239,873** candidates were retained. Only **2,221** exactly
zero dimensions were represented by FP32's smallest normal positive value;
positive sizes, scores and labels were checked for exact preservation. The
result is **2.1481808% mAP**. It is a recomputation of the preserved predictions,
not new inference or an accuracy improvement. In particular, **12,136** boxes
with a dimension above 100 m were retained, not hidden: early prediction quality
is still poor and must be judged using later validation results.

Acceptance is recorded in remote `height_repair_v1/acceptance_bevheight.json`.
The original `.135` node was subsequently occupied by another job, so the user
approved moving Height to another idle eight-card node. A first resumption
attempt was rejected before any update because its archive included two macOS
AppleDouble metadata files. That failed attempt remains preserved. The separate
`height_repair_v2` removes only those verified metadata copies, with all
functional source hashes unchanged; its fresh eight-rank save/resume
qualification passed again. The strict source-identity check was not weakened.

At **2026-10-21 16:34:58 UTC+8**, Height was verified running on **assigned-node**,
which had no device processes, training supervisors or running containers before
allocation. Its isolated container uses the same image and shared environment.
The new output is `runs_repaired/bevheight/height`, resumed from the original
`runs/bevheight/height/checkpoint_002000`, not the diagnostic 2,040-step branch.
All eight model/optimizer/RNG states restored at 2,000; the first update was
2,001 with LR **2.4975358771248042e-5** and **4 GT + 4 Virtual**. The 100K
schedule, four-camera 1280x704 input, five-phase 2Hz and every-2K validation
remain unchanged. Only Height's entry in `active_runs.json` was updated;
BEVHeight++ and other jobs were not modified or restarted.

The verified startup snapshot reached **2,190/100,000**, LOSS **507.7066**,
with recent ten-log mean **506.1366**. Median reported step time was
**0.4512 s**, mean input wait **0.000218 s**, and twenty utilization snapshots
averaged **68.18%** across eight HCU devices. This is a short new-node runtime
window, not a paired estimate of algorithmic acceleration; use the earlier
same-node 4.38% timing result for that claim. No post-resumption full validation
was available at this checkpoint, and numerical-validity repair does not imply
improved mAP. The next scheduled validation is at 4K.

Current transition evidence is in
`outputs/bevheight-formal/20261021/height_repair_v2/verified_transition.json`;
the remote copy is under `height_repair_v2/`. Original 2K full state, failed
attempts, validation results and the running ++ source remain intact. No push
was performed.

### Paired GT-only / Mixed Campaign (2026-10-21)

After pausing all Detection jobs, the user authorized only the Height family
to resume, with **four experiment chains and six training stages**:

| Chain | Node | Initialization | Budget |
| --- | --- | --- | --- |
| BEVHeight GT-only | `.163` | Fresh ImageNet R50 | 100K |
| BEVHeight Mixed | `.107` | Complete retained Height 8K state | Continue to 100K |
| BEVHeight++ GT-only | `.136` | Fresh ImageNet R50 | Depth 50K, then Fusion 50K |
| BEVHeight++ Mixed | `.162` | Complete retained Depth 10K state | Finish Depth 50K, then Fusion 50K |

Each chain owns one eight-HCU node. GT-only draws 8 GT anchors per update;
Mixed remains balanced at 4 GT + 4 Virtual. Seed 0, FP32, the four original
1280x704 cameras, frozen five-phase 2Hz infos, model-specific loss/optimizer,
cosine schedules, EMA and every-2K validation remain unchanged. In particular,
Mixed does not reset its learning rate or optimizer. Each ++ Fusion stage uses
its own arm's final Depth 50K EMA, not the other arm or a validation-selected
shorter checkpoint. Fusion has a new optimizer, schedule and EMA as before.

The operational root is
`/path/to/project/experiments/bevheight_family_paired_100k_20261021`.
Per-chain `config.json`, `status.json`, logs and exit receipts identify the
current controller. Mixed keeps its original frozen runtime/source and output
directory, with pre-resume JSON state backed up; new GT outputs live under
`height_gt/runs` and `plus_gt/runs`. GT-only clones the matching frozen source
and changes only arm admission and qualification metadata, with change hashes
recorded. It must pass its own eight-rank 2-to-4-update save/resume and inference
qualification before formal training starts afresh. Qualification weights never
seed formal training. The historical recipe identifier `mixed100k_v1` is kept
for compatibility; the explicit arm determines sampling.

The old global pause receipts remain historical. This new authorization covers
only these four chains; other Detection models stay paused. No old checkpoint,
result or raw dataset is deleted, and no Git push is performed. Startup checks
are not final mAP results or a guarantee of convergence. Source qualification
results and the final startup snapshot are recorded separately from formal
validation metrics.

At **18:27 UTC+8**, all four formal chains were verified updating: Height GT
380/100K (LOSS 1281.4174), Height Mixed 8600/100K (210.6111), ++ GT Depth
10/50K (41784.1523), and ++ Mixed Depth 10200/50K (14.1120). These are different
training ages, not an accuracy comparison. All losses and gradient norms were
finite. New GT Height/Depth/Fusion qualification each passed eight-rank 2-to-4
recovery and 16-sample inference with complete coverage; all six commands exited
zero. Fourteen targeted local tests and Ruff passed. Mixed restored all eight
rank states at 8K/10K; first formal inputs verified 4 GT + 4 Virtual, while GT
verified 8 GT. ++ Mixed's temporal history is active after 10K.

The startup receipt is
`outputs/bevheight-paired/20261021/startup_verified.json`, mirrored under the
remote paired root. Its `active_runs.json` is the four-chain index; the old
Mixed root's active map now points to the replacement controllers while
retaining original parent/transition provenance. Both formal Fusion stages
remain pending their own Depth 50K completion.

### Height Mixed Node Migration

Later on 2026-10-21, the user requested moving only
`bevheight-paired-height-mixed-20261021` from `.107` to **`.161`**. The complete
22K checkpoint and its 1,620-anchor validation (mAP **11.3002%**) were retained
before stopping the source container. The destination uses the same image,
frozen source and shared output path, restoring all eight model/optimizer/RNG
states at 22K. Unsaved tail updates are replayed from this checkpoint.

The first update was 22,001 with the unchanged LR and 4 GT + 4 Virtual inputs;
the verified destination snapshot reached **22,080/100K**, LOSS **35.1232**,
about **0.449 s/update**. This is migration verification, not an algorithmic
speedup or new accuracy result. The other three chains were not operated on.
Old containers, checkpoints, logs and results remain available.

Read `height_mixed/migration_to_161/status.json` under the paired campaign root
for the replacement controller; the chain's former status delegates there.
Both active maps now identify `.161`. The local migration receipt is
`outputs/bevheight-paired/20261021/migration_to_161/verified.json`.

### Best-Validation Depth Transfer (2026-10-22)

The user superseded the original final-50K handoff: stop both Depth trainers
early and initialize Fusion from each arm's best completed validation EMA.
GT-only selects **Depth 12K, mAP 18.7807%**; balanced Mixed selects
**Depth 14K, mAP 22.2673%**. Selection uses all completed 1,620-anchor validation
points, highest mAP with the earlier step as tie-breaker, never test results.
The old containers are stopped, and their frozen source, results, checkpoints,
optimizer/RNG/EMA states remain intact. Unsaved tail updates are not exported.

The independent transition root is
`/path/to/project/experiments/bevheight_family_paired_100k_20261021/best_depth_fusion_20261022`.
Each `plus_gt` / `plus_mixed` directory contains `selection.json`, the old
controller backups, its own source revision and qualification, and new
`runs/fusion` outputs. Nodes remain `.136` / `.162`; other models are untouched.

The explicit `--height-parent-selection <selection.json>` option validates the
winner, full-state hash, arm/data/seed/geometry and parent EMA. Reviewed source
changes are limited to the training entry and parent-selection validation;
model, loss, data and transfer implementations remain identical to each parent.
Without this option the original final-50K requirement remains enforced.
Both arms passed fresh eight-rank 2-to-4-update save/resume and 16-sample
inference before dispatching formal Fusion. These are qualification checks,
not formal validation metrics; 24 targeted local tests and Ruff passed.

Formal startup was verified at **10:50 UTC+8**: GT-only reached **140/50K**
(LOSS **971.2225**) and Mixed **90/50K** (**1304.3854**), each about **0.506 s/update**.
Both started at update 1, LR `5e-8`, with EMA counter 1 and the correct eight-rank
GT / balanced inputs. These early Fusion losses are not directly comparable to
Depth losses. The local receipt is
`outputs/bevheight-paired/20261022-best-depth-fusion/activated.json`.

Fusion still uses **50K new stage-local updates**, fresh optimizer/scheduler/EMA,
the existing parameter-transfer/freeze allowlist, 8 GT or balanced 4 GT + 4
Virtual, original 1280x704 and five-phase 2Hz, and validation every 2K. This is
an explicitly revised best-Depth-to-Fusion experiment, not an unchanged
50K+50K run or a claim of equal total training exposure across arms. The final
Fusion result must not be inferred from the parent Depth mAP.

The read-only `bevheight-fusion-2k` heartbeat checks both chains every 30 minutes,
notifies each first complete formal Fusion 2K validation or actionable failure,
and removes itself after both first validations are reported. It never restarts
training or modifies another experiment.

### Fusion Prediction Repair (2026-10-22)

Mixed Fusion stopped during its first 2K validation because three selected
boxes had a zero dimension after FP32 exponential decoding. The complete 2K
model/optimizer, rank RNG/coverage/EMA, original predictions and failure logs
remain intact. This is not evidence of an OOM or a corrupted checkpoint.

`--height-prediction-repair` enables the existing zero-only FP32-tiny correction
for BEVHeight++. Positive dimensions, box counts, scores and labels are retained;
negative/nonfinite predictions still fail. Training loss and optimization are
unchanged. `--height-prediction-continuation` requires a separate output,
unchanged training protocol/Depth parent selection, a qualified source snapshot,
eight-rank restoration and complete 1,620-frame validation with exact proof that
the zero-only transform preserves all other cached prediction values.

Independent evaluation compares detection sets after matching boxes within each
class instead of comparing list positions. The original `rtol=atol=1e-5` is
unchanged. Both 16-frame eight-rank consistency checks passed; six reordered GT
boxes explained the previous qualification failure.

Full independent replay produced valid predictions but did not meet that strict
numerical comparison on 159 frames. A bounded frozen-original-code replay also
failed the same comparison on six of sixteen selected frames, while a same-forward
check changed only the three zero dimensions. Raw dimension logits reached
-682.53, confirming exponential underflow. The failed comparison is retained,
not relabelled as passing and not addressed by increasing tolerances. Canonical
validation reuses the original cached predictions with the exact zero-only
transform; independent replay metrics and provenance remain separately available.

The isolated execution root is `best_depth_fusion_20261022/prediction_repair_20261022`.
Mixed validation and eight-rank qualification use its unused `.162` allocation.
After validation, Mixed resumes there from its complete 2K state in a separate
output. Both fixed-2K test evaluations run sequentially on independently idle
`.107`, outside the training nodes. The live GT process and unrelated reporting
worker on `.163` are untouched. Combined reporting recomputes metrics
from 1,620 validation plus 2,754 test predictions, not an average of APs; only
validation is used for checkpoint selection. Combined results are descriptive,
not an independent-test claim. See the local `outputs/bevheight-paired/20261022-fusion-repair/`
receipts for the final acceptance and resumption status.

At **2026-10-22 13:43 UTC+8**, final acceptance completed for both fixed Fusion
2K checkpoints. GT uses Depth12K EMA; Mixed uses Depth14K EMA.

| Arm | Val 1620 mAP | Test 2754 mAP | Combined 4374 mAP |
| --- | ---: | ---: | ---: |
| GT-only | 15.58986145% | 16.36864111% | 14.56618574% |
| GT+Virtual 1:1 | 17.59112421% | 17.03644631% | 16.06856971% |

The combined gain is +1.50238397 percentage points (+10.3142% relative).
Both exits are zero, checkpoint hashes match the original 2K states, and both
eight-rank reports cover 1620 Val plus 2754 Test frames. Mixed has reached
6000/50K with finite LOSS 20.2497 and is in periodic validation; GT was observed
at 11040/50K with LOSS 13.0852. These are timestamped progress snapshots, not
matched-step loss comparisons. Full states and original results remain intact.
The completion receipt is `outputs/bevheight-paired/20261022-fusion-repair/verified.json`.
This early seed0 descriptive union does not establish long-term convergence,
statistical significance, or an independent-test gain. The first-2K monitoring
target is fulfilled; training and scheduled validation continue.
