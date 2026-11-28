"""Offline planning evaluation for the 6000-step true-four-camera model."""

_base_ = "gt_vehicle_fourcam_6000.py"

work_dir = "work_dirs/gt_vehicle_fourcam_phase5_6000_eval_seed0"
data = dict(test=dict(work_dir=work_dir))
