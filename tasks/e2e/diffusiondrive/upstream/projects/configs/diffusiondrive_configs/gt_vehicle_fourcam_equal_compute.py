"""True four-camera, five-phase GT Vehicle training at equal compute."""

_base_ = "gt_vehicle_stage2.py"

work_dir = "work_dirs/gt_vehicle_fourcam_phase5_equal_compute_seed0"
num_iters_per_epoch = 246
num_epochs = 2
runner = dict(max_iters=510)

model = dict(
    head=dict(
        det_head=dict(deformable_model=dict(num_cams=4)),
        map_head=dict(deformable_model=dict(num_cams=4)),
        motion_plan_head=dict(traj_pooler_layer=dict(num_cams=4)),
    )
)

info_root = "data/infos_fourcam_phase5"
camera_names = ("CAM_FRONT", "CAM_RIGHT", "CAM_LEFT", "CAM_BACK")
data = dict(
    train=dict(
        ann_file=info_root + "/gt_vehicle_infos_train.pkl",
        work_dir=work_dir,
        expected_camera_names=camera_names,
    ),
    val=dict(
        ann_file=info_root + "/gt_vehicle_infos_val.pkl",
        work_dir=work_dir,
        expected_camera_names=camera_names,
        eval_config=dict(
            ann_file=info_root + "/gt_vehicle_infos_val.pkl",
            expected_camera_names=camera_names,
        ),
    ),
    test=dict(
        ann_file=info_root + "/gt_vehicle_infos_val.pkl",
        work_dir=work_dir,
        expected_camera_names=camera_names,
        eval_config=dict(
            ann_file=info_root + "/gt_vehicle_infos_val.pkl",
            expected_camera_names=camera_names,
        ),
    ),
)
eval_config = dict(
    ann_file=info_root + "/gt_vehicle_infos_val.pkl",
    expected_camera_names=camera_names,
)
