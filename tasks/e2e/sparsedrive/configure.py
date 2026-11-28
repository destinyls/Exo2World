"""Standalone configs for two freshly trained, map-free SparseDrive stages."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

try:
    from e2e_image_protocol import configure_images, image_spec, runtime_protocol, validate_images
except ModuleNotFoundError:
    from tasks.e2e.common.image_protocol import configure_images, image_spec, runtime_protocol, validate_images

CAMERAS = ["CAM_FRONT", "CAM_RIGHT", "CAM_LEFT", "CAM_BACK"]
COUNTS = {"gt_only": 10368, "gt_virtual": 53379}


def budgets(policy, stage1_epochs=120, stage2_epochs=20):
    result = {arm: {"stage1": math.ceil(n * stage1_epochs / 64),
                    "stage2": math.ceil(n * stage2_epochs / 48)} for arm, n in COUNTS.items()}
    if policy == "equal_steps":
        result["gt_only"] = dict(result["gt_virtual"])
    elif policy != "equal_pooled_epochs":
        raise ValueError(policy)
    return result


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
        raise ValueError("Map branch must not be instantiated")
    if head.task_config.with_motion_plan != (stage == 2):
        raise ValueError("Wrong stage task configuration")
    if stage == 1 and cfg.load_from is not None:
        raise ValueError("Stage1 cannot load task-pretrained weights")
    if stage == 2:
        if not expected_stage1 or cfg.load_from != str(expected_stage1):
            raise ValueError("Stage2 may load only its own newly trained Stage1")
        if "cross_gnn" in head.motion_plan_head.operation_order:
            raise ValueError("Map cross attention was not removed")
        if head.motion_plan_head.type != "MotionPlanningHead":
            raise ValueError("Not the native SparseDrive planner")
    if cfg.model.img_backbone.pretrained is not None and Path(cfg.model.img_backbone.pretrained).name != "resnet50-19c8e357.pth":
        raise ValueError("Only the explicitly documented ImageNet backbone is allowed")
    for split in ("train", "val", "test"):
        for item in cfg.data[split].pipeline:
            if item["type"] == "VectorizeMap":
                raise ValueError("Absent maps cannot be treated as empty supervision")
        if cfg.data[split].expected_camera_names != CAMERAS:
            raise ValueError("Physical camera contract changed")


def make_config(runtime, root, infos, datasets, arm, stage, iterations, backbone,
                stage1_checkpoint=None, seed=0, world_size=8, image_protocol=None):
    from mmcv import Config
    cfg = Config.fromfile(str(runtime / f"projects/configs/sparsedrive_small_stage{stage}.py"))
    name = f"{arm}_stage{stage}_seed{seed}"
    work = root / "runs" / name
    cfg.work_dir, cfg.seed = str(work), seed
    cfg.load_from = None if stage == 1 else str(stage1_checkpoint)
    cfg.resume_from = None
    cfg.custom_imports = dict(imports=["projects.mmdet3d_plugin.apis.full_state_runner",
                                     "diffusiondrive_benchmark_plugin", "runtime_plugin"],
                              allow_failed_imports=False)
    cfg.model.img_backbone.pretrained = str(backbone) if backbone else None
    # Legacy reentrant checkpointing conflicts with DDP unused-parameter detection.
    cfg.model.img_backbone.with_cp = False
    head = cfg.model.head
    head.task_config.with_map = False
    cfg.task_config = copy.deepcopy(head.task_config)
    head.pop("map_head")
    head.det_head.deformable_model.num_cams = 4
    head.det_head.instance_bank.anchor = str(root / "anchors" / arm / "det.npy")
    if stage == 1:
        head.pop("motion_plan_head", None)
    else:
        planner = head.motion_plan_head
        planner.num_map = 0
        planner.operation_order = ["temp_gnn", "gnn", "norm", "ffn", "norm"] * 3 + ["refine"]
        planner.cross_graph_model = None
        planner.motion_anchor = str(root / "anchors" / arm / "motion.npy")
        planner.plan_anchor = str(root / "anchors" / arm / "plan.npy")
    cfg.runner = dict(type="FullStateIterBasedRunner", max_iters=iterations)
    cfg.find_unused_parameters = True
    cfg.checkpoint_config = None
    candidates = sorted(set(math.ceil(iterations * i / 20) for i in range(1, 21)))
    cfg.custom_hooks = [dict(type="MapFreeContractHook", priority="VERY_HIGH", stage=stage),
                        dict(type="FullStateCheckpointHook", priority="NORMAL", interval=500,
                             stop_after=None, checkpoint_iters=candidates if stage == 2 else [], audit_iters=())]
    cfg.log_config = dict(interval=10, hooks=[dict(type="TextLoggerHook", by_epoch=False)])
    cfg.evaluation = dict(interval=iterations + 1,
                         eval_mode=dict(with_det=False, with_tracking=False, with_map=False,
                                        with_motion=False, with_planning=stage == 2))
    cfg.data.samples_per_gpu = 8 if stage == 1 else 6
    cfg.data.workers_per_gpu = 0
    cfg.total_batch_size = cfg.data.samples_per_gpu * world_size
    cfg.num_gpus = world_size
    cfg.train_pipeline = no_map_pipeline(cfg.train_pipeline)
    idx = next(i for i, item in enumerate(cfg.train_pipeline) if item["type"] == "LoadPointsFromFile")
    cfg.train_pipeline.insert(idx + 1, dict(type="CanonicalizeNativeLidarPoints"))
    cfg.test_pipeline = no_map_pipeline(cfg.test_pipeline)
    cfg.eval_pipeline = no_map_pipeline(cfg.eval_pipeline)
    for split in ("train", "val", "test"):
        data = cfg.data[split]
        filename = "mixed_train.pkl" if split == "train" and arm == "gt_virtual" else f"gt_{split}.pkl"
        data.ann_file = str(infos / filename)
        data.data_root = str(datasets / "gt_vehicle_nuscenes_1280x704")
        data.use_valid_flag = True
        data.work_dir = str(work)
        data.expected_camera_names = list(CAMERAS)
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--infos", type=Path, required=True)
    parser.add_argument("--datasets", type=Path, required=True)
    parser.add_argument("--backbone", type=Path)
    parser.add_argument("--policy", choices=("equal_pooled_epochs", "equal_steps"), required=True)
    args = parser.parse_args()
    if (args.root / "protocol.json").exists():
        raise FileExistsError("Frozen protocol already exists")
    directory = args.root / "configs"
    directory.mkdir(parents=True, exist_ok=False)
    runs = []
    for arm, steps in budgets(args.policy).items():
        for stage in (1, 2):
            stage1 = args.root / "runs" / f"{arm}_stage1_seed0" / f"full_iter_{steps['stage1']:06d}" / "model.pth"
            cfg = make_config(args.runtime, args.root, args.infos, args.datasets, arm, stage,
                              steps[f"stage{stage}"], args.backbone, stage1)
            path = directory / f"{arm}_stage{stage}_seed0.py"
            cfg.dump(str(path))
            runs.append(dict(arm=arm, stage=stage, seed=0, steps=steps[f"stage{stage}"],
                             config=str(path), work_dir=cfg.work_dir))
    receipt = dict(status="configured_not_launched", model="SparseDrive-S without map branch",
                   image_protocol=runtime_protocol(), image_geometry=image_spec(runtime_protocol()),
                   policy=args.policy, nominal_epochs=dict(stage1=120, stage2=20),
                   epoch_definition="pooled-count-equivalent draws, not uniform unique coverage",
                   sampler="exact 1:1 domain-balanced chronological slots for mixed arm",
                   seeds=[0], world_size=8, nuscenes_weights=False, nuscenes_anchors=False,
                   backbone="ImageNet-only ResNet50" if args.backbone else "random",
                   map_annotations="absent; branch and cross-map attention removed",
                   ego_status="zero fallback, not measured CAN; same as existing planning protocol",
                   selection="20 Stage2 validation candidates; minimum mean prefix-L2; ties earlier step; test once",
                   infos={name: hashlib.sha256((args.infos / name).read_bytes()).hexdigest()
                          for name in ("split_contract.json", "preparation_receipt.json")},
                   configs={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.glob("*.py")},
                   runs=runs)
    (args.root / "protocol.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
