"""MomAD model with the existing frozen four-camera data recipe."""
import copy


def make_config(runtime, root, infos, datasets, arm, stage, iterations, backbone,
                stage1_checkpoint=None, seed=0, world_size=8, image_protocol=None):
    from _shared_configure import make_config as shared_config
    from common.protocol import validate_config
    from mmcv import Config

    cfg = shared_config(runtime, root, infos, datasets, arm, stage, iterations,
                        backbone, stage1_checkpoint, seed, world_size, image_protocol)
    native = Config.fromfile(str(runtime / f"projects/configs/MomAD_small_stage{stage}_roboAD.py"))
    cfg.model = copy.deepcopy(native.model)
    cfg.model.img_backbone.pretrained = str(backbone) if backbone else None
    cfg.model.img_backbone.with_cp = False
    # Preserve the HCU-tested fallback, not an unqualified aggregation substitution.
    cfg.model.use_deformable_func = False
    head = cfg.model.head
    head.task_config.with_map = False
    head.task_config.with_motion_plan = stage == 2
    head.pop("map_head", None)
    # Pinned checkpoint-metadata recipe, not the unfinished public Stage1 denoise experiment.
    head.det_head.type = "Sparse4DHead"
    head.det_head.operation_order = ["deformable", "ffn", "norm", "refine"] + [
        "temp_gnn", "gnn", "norm", "deformable", "ffn", "norm", "refine"] * 5
    head.det_head.deformable_model.num_cams = 4
    head.det_head.deformable_model.use_deformable_func = False
    head.det_head.instance_bank.anchor = str(root / "anchors" / arm / "det.npy")
    if stage == 1:
        head.pop("motion_plan_head", None)
    else:
        planner = head.motion_plan_head
        if planner.type != "MotionPlanningHeadroboAD":
            raise ValueError("Refuse to substitute another model for MomAD")
        planner.num_map = 0
        planner.operation_order = ["temp_gnn", "gnn", "norm", "ffn", "norm"] * 3 + ["refine"]
        planner.cross_graph_model = None
        planner.motion_anchor = str(root / "anchors" / arm / "motion.npy")
        planner.plan_anchor = str(root / "anchors" / arm / "plan.npy")
    cfg.custom_hooks[0]["type"] = "MomADContractHook"
    for split in ("train", "val", "test"):
        data = cfg.data[split]
        data.type = "MomADFourCameraDataset"
        for item in data.pipeline:
            if item["type"] == "Collect":
                item["meta_keys"] = list(dict.fromkeys([*item.get("meta_keys", []), "e2e_sequence", "token"]))
    validate_config(cfg)
    cfg.e2e_model = "momad"
    cfg.e2e_protocol = cfg.e2e_image_protocol
    return cfg


if __name__ == "__main__":
    raise SystemExit("Use qualify.py for bounded validation; formal training is intentionally not launched here.")
