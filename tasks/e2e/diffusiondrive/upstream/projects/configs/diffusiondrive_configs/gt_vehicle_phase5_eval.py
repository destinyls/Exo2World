"""Offline planning evaluation of five-phase training on fixed phase-0 val."""

_base_ = "gt_vehicle_phase5_equal_compute.py"

work_dir = "work_dirs/gt_vehicle_phase5_eval_seed0"
data = dict(test=dict(work_dir=work_dir))

