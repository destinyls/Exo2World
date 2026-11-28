"""Native-image, proportional two-stage protocol for SparseDrive-S and MomAD."""
import json
from pathlib import Path

from _model_configure import make_config as model_config
from e2e_image_protocol import validate_images

BUDGETS = {1: 100000, 2: 40000}
MODEL = json.loads(Path(__file__).with_name("formal_model.json").read_text())["model"]
PLANNERS = {"sparsedrive": "MotionPlanningHead", "momad": "MotionPlanningHeadroboAD"}


def validate(cfg, stage, expected_stage1=None):
    validate_images(cfg)
    head = cfg.model.head
    if head.task_config.with_map or "map_head" in head:
        raise ValueError("Map supervision is unavailable")
    if head.task_config.with_motion_plan != (stage == 2):
        raise ValueError("Incorrect two-stage model")
    if stage == 1 and cfg.load_from is not None:
        raise ValueError("Stage1 must start without task-pretrained weights")
    if stage == 2:
        if not expected_stage1 or cfg.load_from != str(expected_stage1):
            raise ValueError("Stage2 must load its own selected Stage1")
        planner = head.motion_plan_head
        if planner.type != PLANNERS[MODEL] or "cross_gnn" in planner.operation_order:
            raise ValueError("Native map-free planner changed")
        if tuple(planner.instance_queue.feature_map_scale) != (22, 40):
            raise ValueError("Ego pooling must cover the native stride-32 feature map")
    if cfg.data.samples_per_gpu != (8 if stage == 1 else 6):
        raise ValueError("Per-rank batch changed")
    if cfg.e2e_image_protocol != "gt_virtual_fourcam_native_v2":
        raise ValueError("This new campaign requires native 1280x704 input")
    if cfg.custom_imports.imports[-1] != "sparse_formal_plugin":
        raise ValueError("Proportional sampler must override the historical balanced sampler")
    for split in ("train", "val", "test"):
        if cfg.data[split].expected_camera_names != ["CAM_FRONT", "CAM_RIGHT", "CAM_LEFT", "CAM_BACK"]:
            raise ValueError("Camera ordering changed")


def make_config(runtime, root, infos, datasets, arm, stage, iterations, backbone,
                stage1_checkpoint=None, seed=0, world_size=8, image_protocol=None):
    cfg = model_config(runtime, root, infos, datasets, arm, stage, iterations,
                       backbone, stage1_checkpoint, seed, world_size, image_protocol)
    cfg.custom_imports.imports.append("sparse_formal_plugin")
    cfg.custom_hooks.insert(1, dict(type="SparseFormalContractHook", priority="HIGH",
                                  stage=stage, stage1_checkpoint=cfg.load_from))
    cfg.custom_hooks[-1].update(interval=2000, checkpoint_iters=[iterations], audit_iters=[1, 3])
    if stage == 2:
        # The ego encoder globally pools after a stride-2 convolution. Its
        # constructor uses the pre-convolution (height, width), not image size.
        cfg.model.head.motion_plan_head.instance_queue.feature_map_scale = (22, 40)
    cfg.evaluation.eval_mode.with_det = stage == 1
    cfg.e2e_model = MODEL
    validate(cfg, stage, stage1_checkpoint)
    return cfg
