# refine_occ005

Standalone OCC005 refinement pipeline snapshot.

This directory is a self-contained copy of the current OCC005 data-processing scripts used for:

1. Stage1 static OCC accumulation
2. Stage1 nuScenes keyframe track export
3. Stage1 dynamic OCC track-level fusion
4. Stage2 accumulated OCC semantic / box Gaussian rendering
5. Training condition visualization and audits

The production batch entry always executes the same ordered flow:

```text
static accumulate -> tracks export -> dynamic accumulate -> stage2 render
```

Existing stage outputs are reused when their config hash matches the current production config.

## OCC005 Full-Dataset Recovery

`refine_occ005` 的 full-dataset builder 将每个 scene 的 target frames 作为独立 dynamic snapshot 恢复单元。重跑同一配置时，已通过 tile schema 和 voxel-count 校验的 snapshot 会跳过；配置匹配但尚未完成的 dynamic 目录会保留，并由 `--resume` 只续跑未完成或损坏的 token。若 publish 被中断，resume 会恢复严格有效的同 token `.previous-*` backup，并清理该 token 遗留的 `.tmp-*` work directory。`--force_rebuild` 和配置不匹配仍会清理旧的 scene cache 后重新构建。

完整渲染由多个 worker 按 scene index 分片：worker `i` 处理满足 `scene_index % NUM_WORKERS == i` 的 scenes。已完成的 scene outputs 会按其 config 跳过，最后的 meta 由 launcher 在全部 worker 结束后汇总。

```bash
GENIEDRIVE_ROOT=/path/to/GenieDrive
EXO2WORLD_DATA_ROOT=/path/to/Exo2World

cd "$GENIEDRIVE_ROOT"
conda activate geniedrive

DATA_ROOT="$EXO2WORLD_DATA_ROOT" \
GPU_IDS=0,1,2,3,4,5,6,7 \
NUM_WORKERS=8 \
bash occ_render/data_processing/refine_occ005/launch_occ005_stage2_render.sh full
```

## Layout

```text
refine_occ005/
  build_videos_train_occ005.py          # Main batch entry for the production flow
  launch_occ005_stage2_render.sh        # Convenience launcher for smoke/full production runs
  static_occ_backward_fusion.py         # Stage1 static accumulation
  dynamic_occ_track_fusion.py           # Stage1 dynamic track-level fusion
  render_scene_occ_sequence_gaussian.py # Stage2 semantic/box Gaussian render
  *_utils.py                            # Core helpers used by the main pipeline
  tools/                                # Optional visualization, audit, and debug tools
```

## Main Entrypoints

```bash
occ_render/data_processing/refine_occ005/build_videos_train_occ005.py
occ_render/data_processing/refine_occ005/launch_occ005_stage2_render.sh
occ_render/data_processing/refine_occ005/dynamic_occ_track_fusion.py
occ_render/data_processing/refine_occ005/render_scene_occ_sequence_gaussian.py
occ_render/data_processing/refine_occ005/tools/visualize_training_occ005_conditions.py
```

## Core Files

Dynamic Stage1:

```text
build_videos_train_occ005.py
training_occ005_manifest.py
dynamic_occ_track_fusion.py
dynamic_occ_track_utils.py
nuscenes_track_utils.py
nuscenes_keyframe_tracks.py
occ_label_mapping.py
```

Static Stage1:

```text
static_occ_backward_fusion.py
static_occ_fusion_utils.py
static_occ_visualization.py
occ_label_mapping.py
```

Stage2 render:

```text
launch_occ005_stage2_render.sh
build_videos_train_occ005.py
render_scene_occ_sequence_gaussian.py
project_scene_occ_snapshot_to_rgb_gaussian.py
instance_gaussian_utils.py
instance_ellipsoid_renderer.py
static_occ_surround_view.py
occ_label_mapping.py
training_occ005_manifest.py
```

## Stage Cache Roots

```bash
DATA_ROOT=/path/to/nuScenes-compatible-dataset
STATIC_ROOT=$DATA_ROOT/refined_static_occ005_train
TRACKS_ROOT=$DATA_ROOT/nuscenes_keyframe_tracks_occ005_train
DYNAMIC_ROOT=$DATA_ROOT/refined_dynamic_occ005_train
```

## Launch Production Pipeline

Run from a compute node with CUDA:

```bash
cd /path/to/Exo2World
conda activate exo2world

DATA_ROOT=/path/to/nuScenes-compatible-dataset
LOGS_ROOT=$DATA_ROOT/videos_train_occ005_logs

mkdir -p "$LOGS_ROOT"

GPU_IDS=0,1,2,3,4,5,6,7 \
NUM_WORKERS=8 \
THREADS_PER_WORKER=2 \
DATA_ROOT="$DATA_ROOT" \
LOGS_ROOT="$LOGS_ROOT" \
nohup bash occ_render/data_processing/refine_occ005/launch_occ005_stage2_render.sh full \
  > "$LOGS_ROOT/full_launcher.nohup" 2>&1 < /dev/null &
```

Progress:

```bash
OUT=$DATA_ROOT/videos_train_occ005
pgrep -af "[b]uild_videos_train_occ005.py"
tail -30 "$LOGS_ROOT"/render_worker_*.out
find "$OUT" -name "SEMANTIC_OCC005_*.mp4" | wc -l
find "$OUT" -name "BOX_GAUSSIAN_OCC005_*.mp4" | wc -l
find "$OUT" -name "DEPTH_RAW_OCC005_*.npz" | wc -l
```

## Supplement Depth Only

When `SEMANTIC_OCC005_*` and `BOX_GAUSSIAN_OCC005_*`
already exist, raw depth can be appended without deleting or re-encoding the existing
videos:

```bash
cd /path/to/Exo2World
conda activate exo2world

DATA_ROOT=/path/to/nuScenes-compatible-dataset
LOGS_ROOT=$DATA_ROOT/videos_train_occ005_logs_depth_update_$(date +%Y%m%d_%H%M%S)
mkdir -p "$LOGS_ROOT"

DEPTH_ONLY_UPDATE=1 \
GPU_IDS=0,1,2,3,4,5,6,7 \
NUM_WORKERS=8 \
THREADS_PER_WORKER=2 \
DATA_ROOT="$DATA_ROOT" \
LOGS_ROOT="$LOGS_ROOT" \
nohup bash occ_render/data_processing/refine_occ005/launch_occ005_stage2_render.sh full \
  > "$LOGS_ROOT/depth_update_launcher.nohup" 2>&1 < /dev/null &
```

## Notes

- Dynamic Stage1 is ratio-only: `dynamic_min_valid_vote_ratio=0.40`, `dynamic_label_gate=any_dynamic`.
- Stage2 render exports `SEMANTIC_OCC005_*` and the configured `BOX_GAUSSIAN_*` condition videos. Raw depth export is optional and disabled for the current production path.
- Raw depth is exported from the same accumulated OCC Gaussian render pass as semantic, then repeated to the same 12Hz frame layout.
- The multi-worker launcher writes `meta.json` and `meta_occ005.json` after all workers finish.
