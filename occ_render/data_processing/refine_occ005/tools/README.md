# tools

Optional OCC005 audit, visualization, and one-off comparison scripts.

These scripts are not required for the main Stage1/Stage2 production flow, but they are useful for checking generated caches and creating visual previews.

## Contents

```text
audit_dynamic_occ_inputs.py              # Metadata/label/box-convention audit
compare_scene_occ_semantic_gaussian.py   # 0.4m semantic vs accumulated OCC comparison
project_raw_occ_to_rgb.py                # Raw OCC projection debug
project_scene_occ_snapshot_to_bev.py     # BEV visualization
project_static_occ_to_rgb.py             # Static OCC RGB projection debug
static_occ_palette.py                    # Visualization palette helper
static_occ_projection_utils.py           # Projection helper for debug tools
visualize_training_occ005_conditions.py  # Training condition preview/video composer
```

Run tools from the repository root, for example:

```bash
python occ_render/data_processing/refine_occ005/tools/visualize_training_occ005_conditions.py --help
```

