"""One-rank, one-iteration real-model GT Vehicle training smoke."""

_base_ = "gt_vehicle_stage2.py"

work_dir = "work_dirs/gt_vehicle_smoke_seed0"
runner = dict(max_iters=1)
data = dict(samples_per_gpu=1)
checkpoint_config = None
log_config = dict(interval=1)
lr_config = dict(warmup_iters=1)
