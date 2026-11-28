"""Offline planning evaluation of the true-four-camera phase-five model."""

_base_ = "gt_vehicle_fourcam_equal_compute.py"

work_dir = "work_dirs/gt_vehicle_fourcam_phase5_eval_seed0"
data = dict(test=dict(work_dir=work_dir))

