# Video Generation

This task produces synchronized multi-camera RGB from semantic OCC, Box Gaussian
conditions and scene prompts. Real GT RGB supplies training targets; Virtual RGB
is generated training data, not evaluation ground truth.

| Directory | Responsibility |
| --- | --- |
| [occ_render/](occ_render/README.md) | VideoGeneration / Occ2Video: Wan backbone, adapters, Stage 1/2 training, inference and data preparation |
| [occ_rasterizer/](occ_rasterizer/README.md) | Gaussian condition renderer, palette and native extension |

The `occ_render` name is retained as a real directory. The renderer is its sibling
within this task, not a separate learned model. `occ_render/occ_rasterizer` is a
compatibility link for historical commands executed from the model directory.

Native conditions use 1920 x 1080 calibration. The default model input path
resizes to 1280 x 720 and center-crops to 1280 x 704; the explicit historical
`training_1280` profile directly rasterizes at transformed intrinsics. These
paths must not be mixed or resized twice. See the
[data contract](../../docs/data-contract.md) and
[Virtual conditions guide](../../docs/virtual-conditions.md).

The root `scripts/` contains cross-task dataset orchestration/export. Export RGB,
annotations, poses and transformed calibration together for downstream training;
preview videos alone are not a training dataset. Keep the generator environment
separate from planning/detection and inspect visual quality as well as metadata.
See the [task index](../README.md) for other implementations.

For a new machine, follow the [environment, assets and accelerator smoke guide](../../docs/reproduction-quickstart.md).
It distinguishes public base weights from separately supplied trained adapters
and licensed datasets, and does not require any private cluster launcher.

For a one-directory checkpoint with its matching frozen runtime, see the
[standalone inference bundle](standalone/README.md). Its loader checks the bundled
Transformer, LoRA, VAE, T5 and tokenizer and does not require an external base-model
directory. This is an inference package, not a full-state training checkpoint.
