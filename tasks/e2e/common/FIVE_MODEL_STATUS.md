# Five-Model Integration Status

This is implementation/qualification status, not benchmark performance.
No formal training was started by the qualification reported below.
The separately authorized SSR single-stage runner is documented in
[the SSR README](../ssr/README.md). The 2026-11-09 native-image LAW sequential
100K pair is documented in [the LAW README](../law/README.md) and
`outputs/e2e/law-native-100k-20261109` (local-only artifact, not distributed).
At that historical checkpoint, both LAW arms passed native-image eight-rank
startup/recovery/full validation. This page is not a live job-status report.
For a clean checkout, follow the [reproduction guide](../../../docs/reproduction/e2e.md)
and create new qualification receipts; local-only historical artifacts are not prerequisites
that can be downloaded anonymously.

The opt-in [performance path](PERFORMANCE.md) has also been measured on eight
HCU devices. SSR/LAW passed the short numerical comparison with 2.11x/1.92x
throughput; the other three candidates are not automatically enabled because
their strict numerical comparisons did not pass. Full qualification results
below remain the preserved baseline results, not claims about a new formal run.

The 2026-10-21 report and small receipts are at
`outputs/e2e/five-model-qualification-20261021` (local-only artifact, not distributed).
They include actual HCU package versions, source identity, exits and rank coverage.

| Model | Implementation | Verified scope / remaining acceptance |
| --- | --- | --- |
| SSR | Native model/loss adapter, causal inference, selective registration | `ssr-v8`: both arms passed eight-rank training, new-process recovery and full validation |
| LAW | Native waypoint/world-model adapter and four-camera inputs | `law-v8`: both arms passed eight-rank training, new-process recovery and full validation |
| BEV-Planner | Native no-map/no-ego-status baseline adapter and compiled BEV pooling | `bev-planner-v8`: both arms passed eight-rank training, new-process recovery and full validation |
| GenAD map-free | Isolated map-free graph/loss, detection/motion/CVAE preserved | `genad-v8`: both arms passed eight-rank training, new-process recovery and full validation |
| GaussianAD map-free | Full native map-free graph with real Occupancy/Flow, detection and planning losses | `gaussianad-v18` plus import-only compatibility overlay: both arms passed eight-rank training, new-process recovery and full validation |

All source clones are isolated under their model directory. Runtime generation
records upstream commit and hashes, rejects an existing destination, and never
edits upstream. Model environment imports must be isolated processes.

`fourcam.py` reads the existing E2E infos, preserving physical camera order,
0.5s phase history and deterministic evaluation resize/bottom-crop geometry.
Future images are SSR training targets only. The qualification runner is
bounded to two updates, a separate-process restore to four, and full GT
validation (340 predictions, 220 eligible). It is not a formal campaign runner.
Its random initialization and deterministic qualification sampling are not
the pretrained initialization/augmentation policy of a paper experiment.

Targeted CPU tests cover geometry, six-step agent targets, empty targets,
scene-atomic sharding and source transformations. Passing them does not replace
native accelerator checks. Qualifying one model does not qualify another.

The corrected runtimes keep ego heading separate from canonical LiDAR heading:
CAN-bus yaw/translation use ego-to-global pose; projection uses the complete
LiDAR-to-global transform. Earlier preliminary SSR/LAW receipts predate that
correction and are superseded, not deleted. No existing formal configuration
or source snapshot was modified.

## Repeat Bounded Qualification

Build a fresh runtime using the model's README, install its compatible native
framework/operators in a separate environment, and expose exactly eight idle,
reserved devices. Reuse the immutable E2E infos, not detection infos. Then:

```bash
cd /absolute/new-runtime/ssr
python -m e2e_common.qualify --infos /absolute/frozen-e2e-infos \
  --output /absolute/new-results/ssr --master-port 29661
```

This entry supports all five adapters; GaussianAD requires its separate modern
environment and private native operators. The output path must not exist. It checks the split,
records the runtime/environment, trains 2 updates, starts a new process to
restore model/optimizer/scheduler/per-rank RNG and train to 4, then evaluates
the complete GT validation split. It repeats this for GT-only and Mixed.
Mixed qualification uses 4 GT + 4 Virtual per update, not a declaration of the
sampling policy for a future formal experiment. Failures stop without retry.

Successful receipts cover 340 unique predictions and 220 eligible trajectories,
8 ranks without missing/duplicated indices, finite nonzero training gradients,
and complete model plus eight rank-state files. They do not prove unchanged
numerical trajectories versus uninterrupted training, convergence, paper
accuracy, CUDA portability or closed-loop safety. Four updates are not a
benchmark. No test split is used. The registry still exposes only source
preparation for these five models. SSR and LAW also have separate opt-in formal
runners; the qualification command itself cannot launch a formal campaign.

The persistent controller mirrors the six-stage isolated qualification sequence
used on HCU. Source manifests and per-command receipts identify exactly which
runtime was executed; later documentation/controller-only additions do not
retroactively change those snapshots.

GaussianAD's completed continuation is documented in
`outputs/e2e/gaussianad-qualification-20261021` (local-only artifact, not distributed).
Accepted GT-only training/recovery were reused, not repeated. The continuation
adds real MMEngine logging compatibility and defers the unused legacy dataset
factory import; metric formulas, model/checkpoint contract and data are unchanged.
Overlay hashes are recorded separately from the preserved v18 runtime manifest.

## Metric Naming

The pinned legacy evaluator is retained without formula changes. Its field
`obj_box_col` counts predicted footprint collisions after excluding colliding
GT trajectories; **`obj_col` counts GT footprint collisions**, not predicted
center-point collisions. Do not label that field as a model center-point
collision rate. Older reports are not rewritten by this integration. A new
center-point metric would require an explicitly versioned protocol extension.
