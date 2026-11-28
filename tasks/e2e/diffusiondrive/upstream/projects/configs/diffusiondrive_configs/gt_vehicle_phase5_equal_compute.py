"""Five-phase 2 Hz GT Vehicle training with the phase-0 run's compute budget."""

_base_ = "gt_vehicle_stage2.py"

work_dir = "work_dirs/gt_vehicle_phase5_equal_compute_seed0"

# The runner, not these descriptive fields, controls the 510-step schedule.
# At 8 ranks x batch 6 this gives 24,480 anchor exposures, or 2.07 passes
# across the 11,826 distinct training anchors.
num_iters_per_epoch = 246
num_epochs = 2
runner = dict(max_iters=510)

data = dict(
    train=dict(
        ann_file="data/infos_phase5/gt_vehicle_infos_train.pkl",
        work_dir=work_dir,
    ),
    val=dict(work_dir=work_dir),
    test=dict(work_dir=work_dir),
)
