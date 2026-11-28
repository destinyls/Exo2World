"""Four-sample inference check for the 6000-step model."""

_base_ = "gt_vehicle_fourcam_6000_eval.py"

work_dir = "work_dirs/gt_vehicle_fourcam_phase5_6000_eval_smoke_seed0"
data = dict(test=dict(load_interval=113, work_dir=work_dir))
