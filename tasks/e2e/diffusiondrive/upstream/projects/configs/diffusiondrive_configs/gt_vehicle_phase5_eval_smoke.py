"""Four fixed-val inference samples including a scene's final frame."""

_base_ = "gt_vehicle_phase5_eval.py"

work_dir = "work_dirs/gt_vehicle_phase5_eval_smoke_seed0"
data = dict(test=dict(load_interval=113, work_dir=work_dir))

