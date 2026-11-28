# 3D Detection: Installation to Evaluation

Use a new [model environment](environments.md), authorized [data](assets.md),
and the [five-phase temporal infos](data.md). Set `MODEL` to a model key from
its README, `BACKBONE` to the catalog's `resnet50_v1` file, and `WORK`, `REPO`,
`TEMPORAL_INFOS` to absolute paths. Do not reuse an old experiment output.

## Source and Operators

All nine detector adaptations include their model source and provenance.
Install exactly the MMDetection3D fork in the environment table. Verify the
selected model only:

```bash
python -m tasks.detection_3d.common.models --model "$MODEL" --verify-source
python -m tasks.detection_3d.common.models --model "$MODEL" --check-environment
```

For BEVDepth, build in the isolated checkout:

```bash
cd "$REPO/tasks/detection_3d/bevdepth/upstream"
MAX_JOBS=2 python setup.py build_ext --inplace
cd "$REPO"
```

BEVDet4D needs its own fork's BEVPoolv2 build. BEVFormer v2 additionally builds
Detectron2 v0.6. The height models use the explicit build command below.
Missing native operators must fail, not silently change the architecture.

## Seven Common Detectors

BEVFormer, BEVDepth, BEVFormer v2, PolarFormer, SparseBEV, StreamPETR and
BEVDet4D share this runner. It supports explicit original 1280 x 704 input;
the legacy default is scaled, so keep `--image-input original` in every command.
Choose `balanced` for the historical 1:1 comparison or `dataset_proportional`
for pooled sampling, then freeze the choice for both arms.

```bash
export ARM=gt_only       # repeat qualification with gt_virtual in a new directory
export SAMPLING=balanced
export QUAL="$WORK/qualification-$MODEL-$ARM"
python -m torch.distributed.run --standalone --nproc_per_node=8 \
  -m tasks.detection_3d.common.benchmark --model "$MODEL" --arm "$ARM" \
  --infos "$TEMPORAL_INFOS" --pretrained "$BACKBONE" --output "$QUAL" \
  --budget 100000 --image-input original --sampling-policy "$SAMPLING" \
  --smoke --smoke-steps 4 --stop-after 2
python -m torch.distributed.run --standalone --nproc_per_node=8 \
  -m tasks.detection_3d.common.benchmark --model "$MODEL" --arm "$ARM" \
  --infos "$TEMPORAL_INFOS" --pretrained "$BACKBONE" --output "$QUAL" \
  --budget 100000 --image-input original --sampling-policy "$SAMPLING" \
  --smoke --smoke-steps 4 --resume "$QUAL/checkpoint_000002"
```

Only after successful recovery and bounded evaluation, formal training is:

```bash
python -m torch.distributed.run --standalone --nproc_per_node=8 \
  -m tasks.detection_3d.common.benchmark --model "$MODEL" --arm "$ARM" \
  --infos "$TEMPORAL_INFOS" --pretrained "$BACKBONE" \
  --output "$WORK/results-$MODEL-$ARM" --qualification "$QUAL" \
  --budget 100000 --image-input original --sampling-policy "$SAMPLING"
```

Use two reserved eight-device nodes for a parallel pair; do not overlap devices.
The qualification checkpoint is never the formal initializer. Keep all flags
identical on resume; supply the run's complete `checkpoint_NNNNNN` directory.
The runner refuses unqualified protocol changes and preserves the data cursor,
optimizer, scheduler and RNG. Do not resume from a lone model weight file.

## BEVHeight and BEVHeight++

```bash
python -m tasks.detection_3d.bevheight_plus.build_ops \
  --model "$MODEL" --build-dir "$WORK/ops-$MODEL"
```

Use the same bounded command above with `--height-recipe mixed100k_v1`.
For BEVHeight, set its output to `QUAL_ROOT/height`. BEVHeight++ requires two
separate qualification stages: first `--height-stage depth` in
`QUAL_ROOT/depth`, then `--height-stage fusion` in `QUAL_ROOT/fusion`, with
`--height-parent QUAL_ROOT/depth/checkpoint_000004/full_state.pth`. Each stage
uses two updates plus independent resume to four. Keep the same arm, original
image input and sampling policy. See the [height-specific example](../../tasks/detection_3d/bevheight_plus/README.md).

After that, launch the model workflow (not a manual 100K fusion loop):

```bash
python -m tasks.detection_3d.bevheight_plus.workflow --model "$MODEL" \
  --root "$WORK/results-$MODEL-$ARM" --arm "$ARM" \
  --qualification "$QUAL_ROOT" --infos "$TEMPORAL_INFOS" --pretrained "$BACKBONE"
```

BEVHeight is a single-stage 100K recipe. BEVHeight++ is 50K depth then 50K
fusion; fusion uses the qualified depth parent, not another arm's checkpoint.
Do not override the frozen workflow's sampling/image recipe by omission: read
its generated protocol before comparing against a differently sampled run.

## Validation and Final Test

Formal runners validate every 2K while training, rather than postponing all
evaluation to the end. Candidates must satisfy the runner's complete training
pool coverage rule; the common seven-model recipe selects the highest eligible
validation mAP from 12K onward, with its deterministic tie rule, then runs Test
once. Height stage selection follows its dedicated workflow.

Inspect `protocol.json`, checkpoint manifests, `validation/`, selection and final
test receipts in the selected run. The authoritative success signal is complete
prediction/label coverage and finite metrics, not a process merely exiting.
The full custom evaluation has val1620 and test2754 anchors, four cameras and
four detection classes. Report mAP, mATE, mASE, mAOE and mAVE with their units.
Attributes needed for mAAE/NDS are absent, so **do not report official NDS**.
See [coverage and evaluator rules](../../tasks/detection_3d/common/README.md).

No trained detection package is indexed for public distribution in this release.
ImageNet initialization plus these commands can train a new model, subject to
authorized data and a qualified accelerator environment. Exact historical
numbers additionally require their frozen source/configuration and random state.
