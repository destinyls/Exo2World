"""Long-run true-four-camera training on all five interleaved 2 Hz phases."""

_base_ = "gt_vehicle_fourcam_equal_compute.py"

work_dir = "work_dirs/gt_vehicle_fourcam_phase5_6000_seed0"
runner = dict(max_iters=6000)
lr_config = dict(warmup_iters=500)
custom_hooks = [
    dict(
        type="FullStateCheckpointHook",
        priority="NORMAL",
        interval=500,
        stop_after=None,
        checkpoint_iters=(),
        audit_iters=(),
    )
]

data = dict(
    train=dict(work_dir=work_dir),
    val=dict(work_dir=work_dir),
    test=dict(work_dir=work_dir),
)
