# Virtual RGB Dataset Build

This pipeline uses an unpacked, cleaned Virtual nuScenes-style source. It does
not modify source data, smooth poses, retrain the model or fabricate GT RGB.

## Frozen Contract

- Four cameras: `CAM_FRONT,CAM_RIGHT,CAM_BACK,CAM_LEFT`.
- 81 frames per scene, exact 100,000 microsecond intervals (10 Hz). All frames
  are keyframes; this organization does not reduce the cadence to 2 Hz.
- Primary input: `gts`, 0.1 m, XYZ, origin `[-64,-64,-6]`; auxiliary `gts_0.2`
  is retained but not used to render the Condition.
- `training_1280`: direct Gaussian rasterization at transformed intrinsics,
  equivalent geometry to 1920x1080 -> 1280x720 -> crop 8 pixels top and bottom.
  The model receives 1280x704 Conditions; generated RGB is already 1280x704.
- `checkpoint-12000`, transformer plus matching LoRA; Prompt-On, non-empty
  shared prompt, 50 denoise steps, seed 43, guidance 5, shift 5, BF16 CPU offload.
- JPGs are saved directly from model tensors, quality 95, chroma subsampling 0,
  before MP4 preview encoding. They are not decoded from previews or re-cropped.

## Configuration

Use Python 3.10 or later, the existing HCU inference environment, Gaussian
rasterizer, OpenCV, Pillow, NumPy and `nuscenes-devkit`. No CUDA rasterizer
approximation or alternate model path is introduced. Keep site files outside
version control. Required absolute-path keys:

```json
{
  "source_root": "/data/virtual_vehicle_nuscenes_clean_no_pose_jitter_20261005",
  "output_root": "/data/virtual_vehicle_nuscenes_rgb",
  "work_root": "/experiments/virtual_rgb_build/run",
  "python": "/deployment/venv/bin/python",
  "render_source": "/snapshots/training1280/occ_render",
  "rasterizer_path": "/snapshots/gaussian_hcu/occ_rasterizer",
  "model_source": "/snapshots/native_condition_contract_v2/occ_render",
  "deployment_entrypoint": "/snapshots/native_condition_contract_v2/deployment/run_stage2_from_snapshot.py",
  "checkpoint": "/checkpoints/checkpoint-12000",
  "base_model": "/models/Wan2.2-Fun-5B-Control",
  "model_config": "/snapshots/native_condition_contract_v2/occ_render/config/wan2.2/wan_civitai_5b.yaml",
  "devices": ["0", "1"],
  "max_attempts": 2
}
```

The checkpoint requires `SHA256SUMS.remote`, transformer weights/config and
`lora.safetensors`; inference does not require optimizer/scheduler files.
The default shared prompt is neutral and does not force motion in static scenes.
The source requires API JSON, `split.json`, `dataset_manifest.json`, `files.sha256`,
unpacked `gts` and `gts_0.2`, and referenced LiDAR files. Source PKLs are never
executed: new primitive-only indexes are rebuilt from final API JSON.

### Isolated Local Validation

For export tests without the HCU model environment, use a separate Python 3.12
virtual environment. This does not install PyTorch or change a running inference
environment:

```bash
python3.12 -m venv temp/virtual-rgb-dataset/validation-venv
temp/virtual-rgb-dataset/validation-venv/bin/python -m pip install \
  'nuscenes-devkit==1.2.0' 'opencv-python-headless<4.12'
temp/virtual-rgb-dataset/validation-venv/bin/python -m pip check
MPLCONFIGDIR=/tmp/geniedrive-mpl-cache \
XDG_CACHE_HOME=/tmp/geniedrive-validation-cache \
temp/virtual-rgb-dataset/validation-venv/bin/python -m unittest discover \
  -s occ_render/tests -p 'test_*rgb*.py' -v
```

The devkit requires NumPy below 2.0; the OpenCV bound keeps its NumPy requirement
compatible. Import `NuScenes` in the actual deployment environment before export;
an installation in the local validation environment does not make it available
on the server. Devkit import success is not dataset-load acceptance.

## Run And Recover

```bash
source /path/to/deployment/scripts/activate.sh
python scripts/build_virtual_rgb_dataset.py plan --config /path/to/site.json
python scripts/build_virtual_rgb_dataset.py pilot --config /path/to/site.json
python scripts/build_virtual_rgb_dataset.py status --config /path/to/site.json
```

The pilot selects one strictly constant pose and one changing pose scene per
split. Both available rigs must be covered or selection fails explicitly. One
scene runs alone before the remaining scenes use two configured workers.
Changing pose does not imply a guaranteed minimum driving speed.

Repeat the same `pilot` command to recover. An OS lock, inherited by active
workers, prevents duplicate coordinators. Never delete a live lock or claim a
worker on elapsed time alone. Input/configuration hashes must match. Each stage
has at most two total attempts, separate logs and immutable attempt directories.
Conditions and RGB are accepted only after receipts and file checks; failed
Condition attempts are not reused. Completed native RGB avoids another diffusion
run. Failed export preserves deterministic `.staging-resumable`; corrupted
copies are repaired by checksums. Published outputs cannot be overwritten.

After pilot structure validation, downstream-loader inspection and human visual
acceptance, explicitly start the full build:

```bash
python scripts/build_virtual_rgb_dataset.py full --accept-pilot --config /path/to/site.json
```

`--accept-pilot` records an operator decision, not an automatic quality score.
Do not increase concurrent devices without checking free accelerator memory,
CPU-offload RAM and storage/quota. A 1 MiB write probe confirms current writes,
not future quota headroom. Source data and unrelated remote tasks are untouched.

### Eight-Device Full Build

`scripts/run_virtual_rgb_fleet.py` reuses the same Condition, inference and export
helpers. It accepts one or two hosts, each with devices `0` through `7`. Use a new
isolated `work_root`, not the completed pilot run. Add these site configuration
keys and set `devices` to all eight identifiers:

```json
{
  "nodes": [{"host": "generation-node.example", "hostname": "generation-node"}],
  "reuse_conditions_from": "/experiments/validated_pilot/run",
  "validated_pilot_root": "/experiments/validated_pilot/run/pilot_rgb"
}
```

Run `prepare` once in the inference environment. This validates the six-scene
pilot and checkpoint, seals source/code/configuration hashes and assigns each of
the 840 scenes exactly once. One node has eight balanced 105-scene shards.
Completed pilot Conditions and native RGB are strictly checked and reused.
Full fleets use **two global stages**, not per-scene render/inference pipelines:
all 840 OCC/Box Conditions finish and pass verification before any diffusion
worker starts. The sealed plan records `execution_mode=condition_then_generation`.
The container hostname must match the declared physical hostname; device/RAM
availability must be checked before launch. Keep source mounts read-only.

```bash
python scripts/run_virtual_rgb_fleet.py prepare --accept-pilot --config /path/to/full.json
python scripts/run_virtual_rgb_fleet.py node --stage all --node-index 0 --config /path/to/full.json
# Run the following separately; it waits while device workers generate scenes.
python scripts/run_virtual_rgb_fleet.py supervise --config /path/to/full.json
python scripts/run_virtual_rgb_fleet.py status --config /path/to/full.json
```

For two hosts, start a second `node --node-index 1` on its assigned host. Use the
same sealed snapshot/configuration and shared work root. Start exactly one
supervisor. Both nodes must finish the Condition stage; a node finishing its own
shards does not permit inference. The default `node --stage all` verifies and
seals `condition_stage_completed.json` under a unique barrier lock, then starts
generation automatically. The barrier binds every scene's Condition pointer,
manifest, validation receipt and metadata hashes to the sealed input/scene plan.
Missing/corrupt Conditions or a receipt changed after sealing block inference.
Node and worker locks reject duplicates, including retained stage
children after a coordinator exits. A failed scene exhausts only its bounded
attempts; other scenes continue. Any failure or missing scene prevents publication.
Retry the same node command only after the old owned processes have exited;
never remove locks or force a running scene into another shard.

For a manual stop between the two stages, run the commands in this order:

```bash
python scripts/run_virtual_rgb_fleet.py node --stage conditions --node-index 0 --config /path/to/full.json
# For two nodes, finish the same conditions command on node 1 before sealing.
python scripts/run_virtual_rgb_fleet.py seal-conditions --config /path/to/full.json
python scripts/run_virtual_rgb_fleet.py node --stage generation --node-index 0 --config /path/to/full.json
```

`--stage generation` never renders a missing Condition and refuses to launch
without a valid global barrier. `condition_workerNN.json` records rendering;
`workerNN.json` records generation. Both update after each scene.
`status.json` reports `condition_complete_scenes` and RGB `complete_scenes`
separately, including rendering, Condition verification, ready-for-generation,
generation, frame checks,
export and final validation. Stage command receipts point to node-local logs;
shared log copies can lag five minutes. Final completion requires 840 scenes,
68,040 samples, 272,160 verified native RGBs and a real devkit load. This is
structural acceptance, not a photorealism or downstream planning-semantic claim.

### Migrating A Pipelined Run

Never patch a running sealed snapshot or upgrade its `plan.json` in place.
Use a fresh work/code root. List stopped predecessor runs in `reuse_work_roots`
while retaining `reuse_conditions_from` for the validated pilot. Completed
Condition pointers (including those referencing older pilot attempts) and
complete RGB receipts are checked and reused; source/model/prompt mismatches
or active predecessor coordinator/worker/export locks reject migration.
After predecessor locks are released, unfinished `preparing` / `rendering`
attempts are skipped, not waited on or modified. Their scenes are rendered
again in the new working root unless another complete attempt passes validation.
Do not delete predecessor runs: new working receipts can still reference them.
The final published dataset copies its dependencies independently.

The site-specific example configuration and launcher are
`temp/virtual-rgb-dataset/config.full-8card-two-stage.json` and
`temp/virtual-rgb-dataset/start-full-8card-two-stage.sh`. They use a separate
`virtual_rgb_dataset_20261006_full_8card_two_stage_v2` root on `.136`; the launcher
does not stop existing tasks. Deploy a new snapshot only after the old owned
coordinator, retained children and publication supervisor have exited.

## Output

Pilot publication: `<work_root>/pilot_rgb`; full publication: `output_root`.

```text
v1.0-trainval/*.json            # tokens, links, splits and 3D labels
samples/CAM_*/<sample_data_token>.jpg
samples/LIDAR_TOP/...           # independent physical copies
gts/<scene>/<sample>/labels.npz  # independent 0.1 m copies
gts_0.2/...                     # independent auxiliary copies
conditions/<scene>/...          # OCC/Box and labeled compatibility media
nuscenes_style_infos_{train,val,test}.pkl
virtual_nuscenes_meta.json
source_camera_calibrations.json
rgb_receipts/...
occ_payload_receipt.json
generated_images.sha256
files.sha256
generation_manifest.jsonl
provenance.json
dataset_manifest.json
validation_receipt.json
```

PKL camera intrinsics, dimensions and image paths agree with API JSON. Extrinsics,
ego poses, timestamps and LiDAR coordinates remain unchanged. Historical
platform point-count diagnostic fields are retained from auxiliary JSON when
available; absent fields are never fabricated. The auxiliary `annotations.json`
camera mirrors are rebuilt too, so they cannot retain 1920x1080 or blank paths.
Generation provenance retains
original work paths, but dataset images/OCC/LiDAR/indexes do not depend on them.
Condition compatibility RGB remains explicitly non-GT.

```bash
python occ_render/data_processing/validate_generated_rgb_nuscenes.py \
  --dataset-root /path/to/pilot_rgb --receipt /path/to/recheck.json
```

Validation checks 10 Hz chains, token/path mapping, frame counts, RGB decoding and
checksums, split coverage, source-to-target calibration, OCC copies, primitive
PKL indexes, full checksum manifest and a real `NuScenes(...)` load. It does not
prove photorealism. Four-camera consumers need explicit configuration; official
six-camera consumers and evaluation protocols are not silently emulated.

### DiffusionDrive Acceptance

The published `nuscenes_style_infos_*.pkl` are generic indexes, not model-ready
DiffusionDrive labels. Keep the published dataset unchanged and create separate
model indexes with the existing GT Vehicle four-camera conversion math:

```bash
python scripts/validate_virtual_rgb_training.py \
  --dataset-root /path/to/pilot_rgb --output-dir /audits/pilot_geometry
python scripts/prepare_virtual_rgb_diffusiondrive.py \
  --source /path/to/pilot_rgb --output /audits/pilot_model_infos \
  --expected-scenes 6
```

The first command verifies all RGB/LiDAR files, API relations, calibration,
devkit box transforms and hashes. It also decodes first/middle/last OCC at both
resolutions per scene and creates a local RGB/3D Box/LiDAR projection viewer.
Native 1280x704 intrinsics are used directly, without a second scale/crop.
Its temporal audit index is explicitly **not** a training infos file.

The adapter orders physical cameras `FRONT,RIGHT,LEFT,BACK`, converts every
training anchor into one of five interleaved 2 Hz streams, and derives ego/agent
future offsets in the current LiDAR frame with explicit missing-future masks.
Validation/test retain phase 0, matching the existing DiffusionDrive protocol.
The derivative `sweeps` marker references only a real prior phase keyframe for
sequence grouping; it does not create official non-keyframe LiDAR sweeps.
For this six-scene pilot the derivative counts are 162 train / 34 val / 34 test;
the source still retains all 486 samples at 10 Hz. It does not invent sweeps,
HD map supervision or measured CAN bus. The inherited zero `ego_status` fallback
is recorded as absent CAN bus, and the existing pretrained map branch receives
no map loss. Original annotation point counts are preserved.

`scripts/smoke_virtual_rgb_diffusiondrive.py` uses the existing model environment,
loads its Stage-1 initialization and checks every derivative anchor through the
real image/LiDAR pipeline, then executes one real model forward/backward pass.
It performs no optimizer step and saves no model weights. Its smoke config
changes source dimensions to 1280x704 and scales training resize limits to
0.57-0.63, preserving the model's four-view 256x704 input and projection updates.
Run it only on an admitted idle device with dataset/code/checkpoint mounts
read-only and a separate writable output directory. A passing
`training_smoke.json` is pipeline compatibility evidence, not convergence,
full formal training, a six-camera benchmark, or human visual-quality approval.

## Evidence

Local synthetic tests cover original JPG fidelity, source immutability, token
reordering rejection, locks, interrupted/corrupted staging repair, complete OCC
and indexes, legacy video/archive export and read-only Condition preparation.
Real HCU rendering, diffusion results, devkit reading and viewer playback are
separate acceptance stages. Report them separately; a running process is not a
completed dataset.

Inference stdout/stderr is written to node-local temporary files, with best-effort
five-minute shared copies. Failed log synchronization retains the local evidence
path in the command receipt and does not terminate inference. Condition renderer
logs remain in their per-scene render directory. A new code version can explicitly
reuse a previous work root using `reuse_conditions_from`: the old coordinator must
be stopped, inherited worker locks must be released, contracts must match, and
receipts must validate before reuse. Never modify a running code snapshot in place.

After all six generation receipts are available, materialize preview-only inputs
on the server (no OCC or model-weight download), transfer that bundle with
checksum verification, and run the existing viewer builder locally:

```bash
python scripts/export_virtual_rgb_pilot_viewer_inputs.py \
  --work-root /path/to/run --output /path/to/new-pilot-preview-inputs
python scripts/visualize_virtual_inference.py \
  --source /path/to/local-pilot-preview-inputs --output /path/to/new-local-viewer
```

The first command refuses incomplete receipts and existing destinations. The
viewer contains OCC, Box, their overlay and generated RGB, never placeholder
RGB as GT. Browser playback and frame 0/40/80 inspection remain required.
