"""One eight-rank, full-batch optimization step on phase-five infos."""

_base_ = "gt_vehicle_phase5_equal_compute.py"

work_dir = "work_dirs/gt_vehicle_phase5_8rank_smoke_seed0"
runner = dict(max_iters=1)
log_config = dict(interval=1)
lr_config = dict(warmup_iters=1)

data = dict(
    train=dict(work_dir=work_dir),
    val=dict(work_dir=work_dir),
    test=dict(work_dir=work_dir),
)
