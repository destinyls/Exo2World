"""GT Vehicle 2 Hz planning-transfer variant of the frozen nusc Stage-2 config."""

_base_ = "_base_remote_train.py"

work_dir = "work_dirs/gt_vehicle_stage2_seed0"
num_iters_per_epoch = 51  # floor(2,482 train samples / (8 ranks * 6 samples))
num_epochs = 10
runner = dict(type="FullStateIterBasedRunner", max_iters=510)
checkpoint_config = None
custom_hooks = [
    dict(
        type="FullStateCheckpointHook",
        priority="NORMAL",
        interval=51,
        stop_after=None,
        checkpoint_iters=(),
        audit_iters=(),
    )
]
log_config = dict(interval=10)
lr_config = dict(warmup_iters=50)

# Keep the pretrained map branch as a planner input. This dataset has no HD
# vector-map annotation, so its map head is frozen and receives no map loss.
model = dict(head=dict(task_config=dict(train_map=False)))

source_root = "data/gt_vehicle"
info_root = "data/infos"
aug_train = dict(H=1080, W=1920, resize_lim=(0.38, 0.42))
aug_eval = dict(H=1080, W=1920, resize_lim=(0.40, 0.40))
data = dict(
    train=dict(
        data_root=source_root,
        ann_file=info_root + "/gt_vehicle_infos_train.pkl",
        use_valid_flag=True,
        work_dir=work_dir,
        data_aug_conf=aug_train,
    ),
    val=dict(
        data_root=source_root,
        ann_file=info_root + "/gt_vehicle_infos_val.pkl",
        use_valid_flag=True,
        work_dir=work_dir,
        data_aug_conf=aug_eval,
        eval_config=dict(
            data_root=source_root,
            ann_file=info_root + "/gt_vehicle_infos_val.pkl",
            use_valid_flag=True,
        ),
    ),
    test=dict(
        data_root=source_root,
        ann_file=info_root + "/gt_vehicle_infos_val.pkl",
        use_valid_flag=True,
        work_dir=work_dir,
        data_aug_conf=aug_eval,
        eval_config=dict(
            data_root=source_root,
            ann_file=info_root + "/gt_vehicle_infos_val.pkl",
            use_valid_flag=True,
        ),
    ),
)
eval_config = dict(
    data_root=source_root,
    ann_file=info_root + "/gt_vehicle_infos_val.pkl",
    use_valid_flag=True,
)
