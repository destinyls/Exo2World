"""Runtime assertions for the explicitly map-free two-stage experiment."""
import json
from pathlib import Path

import cv2
from mmcv.runner import HOOKS, Hook

cv2.setNumThreads(1)


@HOOKS.register_module()
class MapFreeContractHook(Hook):
    def __init__(self, stage):
        self.stage = stage

    def before_run(self, runner):
        model = runner.model.module
        if hasattr(model.head, "map_head") or any("map_head." in name for name, _ in model.named_parameters()):
            raise RuntimeError("Unexpected map parameters")
        if bool(hasattr(model.head, "motion_plan_head")) != (self.stage == 2):
            raise RuntimeError("Wrong two-stage model")
        if self.stage == 2:
            planner = model.head.motion_plan_head
            if type(planner).__name__ != "MotionPlanningHead" or "cross_gnn" in planner.operation_order:
                raise RuntimeError("Wrong planner or map interaction enabled")
        if runner.rank == 0:
            receipt = dict(status="passed", stage=self.stage, map_branch=False,
                           world_size=runner.world_size,
                           model=type(model).__name__,
                           trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
            Path(runner.work_dir).mkdir(parents=True, exist_ok=True)
            (Path(runner.work_dir) / "map_free_contract.json").write_text(json.dumps(receipt, indent=2))
            runner.logger.info("Map-free contract: %s", receipt)
