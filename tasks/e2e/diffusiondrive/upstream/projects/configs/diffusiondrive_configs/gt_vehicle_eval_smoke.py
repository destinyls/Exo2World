"""Four-sample inference admission including the natural final scene frame."""

_base_ = "gt_vehicle_stage2.py"

work_dir = "work_dirs/gt_vehicle_eval_smoke_seed0_attempt2"
data = dict(test=dict(load_interval=113))
