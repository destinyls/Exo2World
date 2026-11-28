"""New map-free two-stage campaign; historical recipes remain unchanged."""
import copy

try:
    from e2e_image_protocol import configure_images, runtime_protocol, validate_images
except ModuleNotFoundError:
    from tasks.e2e.common.image_protocol import configure_images, runtime_protocol, validate_images

CAMERAS = ["CAM_FRONT", "CAM_RIGHT", "CAM_LEFT", "CAM_BACK"]
BUDGETS = {1: 100000, 2: 40000}


def no_map_pipeline(pipeline):
    result = copy.deepcopy(pipeline)
    result = [item for item in result if item["type"] != "VectorizeMap"]
    for item in result:
        if item["type"] == "Collect":
            item["keys"] = [key for key in item["keys"]
                            if key not in ("gt_map_labels", "gt_map_pts", "vectors", "map_instance_id")]
            if "token" not in item["meta_keys"]:
                item["meta_keys"].append("token")
    return result


def validate(cfg, stage, expected_stage1=None):
    if "e2e_image_protocol" in cfg:
        validate_images(cfg)
    head = cfg.model.head
    if head.task_config.with_map or "map_head" in head:
        raise ValueError("Map-free campaign cannot instantiate a map head")
    if head.task_config.with_motion_plan != (stage == 2):
        raise ValueError("Incorrect training stage")
    if stage == 1 and cfg.load_from is not None:
        raise ValueError("Stage1 must not use task-pretrained weights")
    if stage == 2:
        if not expected_stage1 or cfg.load_from != str(expected_stage1):
            raise ValueError("Stage2 must use its own Stage1 checkpoint")
        planner = head.motion_plan_head
        if planner.type != "V13MotionPlanningHead" or not planner.map_free or planner.num_map != 0:
            raise ValueError("Expected the map-free DiffusionDrive planner")
        if any(op in ("cross_gnn", "map_cross_gnn") for op in
               (*planner.interact_operation_order, *planner.diff_operation_order)):
            raise ValueError("Unexpected map attention")
    if cfg.data.samples_per_gpu != (8 if stage == 1 else 6):
        raise ValueError("Per-rank batch changed")
    for split in ("train", "val", "test"):
        data = cfg.data[split]
        if data.expected_camera_names != CAMERAS:
            raise ValueError("Camera ordering changed")
        if any(item["type"] == "VectorizeMap" for item in data.pipeline):
            raise ValueError("Missing vector maps cannot be empty supervision")


def make_config(runtime, root, infos, datasets, arm, stage, iterations, backbone,
                stage1_checkpoint=None, seed=0, world_size=8, image_protocol=None):
    from mmcv import Config
    relative = ("sparsedrive_configs/sparsedrive_small_stage1.py" if stage == 1 else
                "diffusiondrive_configs/diffusiondrive_small_stage2.py")
    cfg = Config.fromfile(str(runtime / "projects/configs" / relative))
    work = root / "runs" / f"{arm}_stage{stage}_seed{seed}"
    cfg.work_dir, cfg.seed = str(work), seed
    cfg.load_from = None if stage == 1 else str(stage1_checkpoint)
    cfg.resume_from = None
    cfg.custom_imports = dict(imports=["projects.mmdet3d_plugin.apis.full_state_runner",
                                     "diffusiondrive_benchmark_plugin", "two_stage_plugin"],
                              allow_failed_imports=False)
    cfg.model.img_backbone.pretrained = str(backbone)
    cfg.model.img_backbone.with_cp = False
    head = cfg.model.head
    head.task_config.with_map = False
    cfg.task_config = copy.deepcopy(head.task_config)
    head.pop("map_head", None)
    head.det_head.deformable_model.num_cams = 4
    head.det_head.instance_bank.anchor = str(root / "anchors" / arm / "det.npy")
    if stage == 1:
        head.pop("motion_plan_head", None)
    else:
        planner = head.motion_plan_head
        planner.map_free, planner.num_map = True, 0
        # Keep anchor cross-attention and the diffusion decoder intact.
        for field in ("interact_operation_order", "diff_operation_order"):
            planner[field] = [op for op in planner[field] if op not in ("cross_gnn", "map_cross_gnn")]
        planner.motion_anchor = str(root / "anchors" / arm / "motion.npy")
        planner.plan_anchor = str(root / "anchors" / arm / "plan.npy")
        planner.traj_pooler_layer.num_cams = len(CAMERAS)
    cfg.runner = dict(type="FullStateIterBasedRunner", max_iters=iterations)
    cfg.find_unused_parameters = True
    cfg.checkpoint_config = None
    cfg.custom_hooks = [dict(type="DiffusionDriveTwoStageContractHook", priority="VERY_HIGH",
                             stage=stage, stage1_checkpoint=cfg.load_from),
                        dict(type="FullStateCheckpointHook", priority="NORMAL", interval=2000,
                             stop_after=None, checkpoint_iters=[iterations], audit_iters=())]
    cfg.log_config = dict(interval=10, hooks=[dict(type="TextLoggerHook", by_epoch=False)])
    cfg.evaluation = dict(interval=iterations + 1, eval_mode=dict(
        with_det=stage == 1, with_tracking=False, with_map=False,
        with_motion=False, with_planning=stage == 2))
    cfg.data.samples_per_gpu, cfg.data.workers_per_gpu = (8 if stage == 1 else 6), 0
    cfg.total_batch_size, cfg.num_gpus = cfg.data.samples_per_gpu * world_size, world_size
    cfg.train_pipeline = no_map_pipeline(cfg.train_pipeline)
    index = next(i for i, item in enumerate(cfg.train_pipeline) if item["type"] == "LoadPointsFromFile")
    cfg.train_pipeline.insert(index + 1, dict(type="CanonicalizeNativeLidarPoints"))
    cfg.test_pipeline, cfg.eval_pipeline = no_map_pipeline(cfg.test_pipeline), no_map_pipeline(cfg.eval_pipeline)
    for split in ("train", "val", "test"):
        data = cfg.data[split]
        filename = "mixed_train.pkl" if split == "train" and arm == "gt_virtual" else f"gt_{split}.pkl"
        data.ann_file, data.data_root = str(infos / filename), str(datasets / "gt_vehicle_nuscenes_1280x704")
        data.use_valid_flag, data.work_dir, data.expected_camera_names = True, str(work), list(CAMERAS)
        data.pipeline = copy.deepcopy(cfg.train_pipeline if split == "train" else cfg.test_pipeline)
        data.data_aug_conf.update(H=704, W=1280, final_dim=(256, 704),
                                  resize_lim=(0.57, 0.63) if split == "train" else (0.60, 0.60))
        if "eval_config" in data:
            data.eval_config.update(ann_file=data.ann_file, data_root=data.data_root,
                                    use_valid_flag=True, pipeline=copy.deepcopy(cfg.eval_pipeline))
    cfg.eval_config = copy.deepcopy(cfg.data.val.eval_config)
    configure_images(cfg, image_protocol or runtime_protocol())
    validate(cfg, stage, stage1_checkpoint)
    return cfg
