# BEVDepth Depth-Objective Stability

## Scope

This diagnosis concerns GT-only in `detection_original_four_100k_20261020`,
not the earlier single-frame or 200K experiments. The original run was paused
on `.162` after its complete 90K checkpoint was saved and its checksum verified.
All original model/optimizer/rank RNG/coverage states, logs and completed
evaluations remain in place. The interrupted 90K validation is not complete.
GT+Virtual and other models were not modified.

Remote root:
`$EXPERIMENTS_ROOT/detection_original_four_100k_20261020/diagnosis_bevdepth_20261020`.

## Failure Mechanism

Validation mAP fell from 11.2878% at 62K to 9.3772% at 64K, 0.0057% at 66K,
and zero from 68K through 88K. Training loss rose to about 500 with billion-scale
pre-clipping gradients. Inspected checkpoint tensors were finite.

On one fixed real training sample, the 88K model had detection loss 27.7155
and detection gradient norm 201.24, versus depth loss 460.8668 and depth
gradient norm 3.79e9. Depth therefore dominated combined gradient clipping.
These are probe values, not dataset averages.

Probability-space BCE after softmax is numerically fragile when FP32 rounds a
confident probability to exactly one. The BCE derivative can amplify residual
gradients of other softmax classes. Forward log-loss clipping also obscures
the magnitude of severely wrong predictions.

The direct HCU comparison used the same logits, labels and weights, without
optimizer updates:

| Checkpoint | Original depth logit gradient max | Stable depth logit gradient max |
| --- | ---: | ---: |
| 62K | 0.000838896 | 0.000838894 |
| 66K | 23.944326 | 0.000843407 |
| 88K | 24.910320 | 0.000843407 |

The 62K loss also matched at 3.894778. In the saturated regime the stable
objective is larger because it no longer caps forward log losses; raw losses
are not directly comparable there. This identifies a numerical failure
mechanism, not the first triggering sample or a hardware defect.

## Isolated Repair

[`stable_depth.py`](../tasks/detection_3d/bevdepth/stable_depth.py) evaluates
one-hot binary depth loss directly from logits, keeping 112 bins, nearest-depth
targets, the valid mask, averaging and weight 3. The dominant-class negative
term uses `softplus`; other terms use `log1p`. Architecture, LR, BatchNorm,
data, history and resolution remain unchanged.

`CurrentDepthLogits` captures the gradient-enabled current sweep and ignores
no-grad history. It does not change the upstream forward API or activate
automatically in formal runners. Sixteen focused local tests passed, including
value/gradient equivalence, saturation, masking, hook lifetime and geometry;
the real HCU numerical probe also passed.

## Short-Experiment Plan

`temp/bevdepth-diagnosis-20261020/short_run.py` restores the same complete 64K
checkpoint into separate baseline/fix outputs. Each branch runs 400 updates
with eight ranks and full 1,620-anchor validation. Seed 0, 8GT/update,
1280 x 704, the original 100K scheduler position and optimizer/RNG are retained.
Inputs from the first two updates of every rank are compared. Test is not used.

The predeclared screening gate is at least +1 percentage point mAP versus
baseline and retention of the parent's 9.3772%. Finite gradients alone do not
establish recovery. The suite never automatically resumes formal training.

Read `status.json`, `numerics.json`, `runs/{baseline,fix}/status.json` and
full validation artifacts for current results. `pause.json` takes precedence
over the original run's stale `periodic_validation` status.
