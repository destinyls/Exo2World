"""Four fixed four-camera validation samples including a final scene frame."""

_base_ = "gt_vehicle_fourcam_eval.py"

work_dir = "work_dirs/gt_vehicle_fourcam_eval_smoke_seed0"
data = dict(test=dict(load_interval=113, work_dir=work_dir))

