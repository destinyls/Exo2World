"""Only imported inside the isolated MomAD runtime."""
import json
from pathlib import Path

import cv2
from mmcv.runner import HOOKS, Hook
from mmdet.datasets import DATASETS
from momentum import install_temporal_state
from projects.mmdet3d_plugin.datasets.nuscenes_3d_dataset import NuScenes3DDataset

cv2.setNumThreads(1)
install_temporal_state()


@DATASETS.register_module()
class MomADFourCameraDataset(NuScenes3DDataset):
    def get_data_info(self, index):
        data = super().get_data_info(index)
        # The converter's scene_token is phase-specific; never merge five phases.
        data["e2e_sequence"] = self.data_infos[index]["scene_token"]
        return data


@HOOKS.register_module()
class MomADContractHook(Hook):
    def __init__(self, stage):
        self.stage = stage

    def before_run(self, runner):
        model = runner.model.module
        if hasattr(model.head, "map_head"):
            raise ValueError("MomAD four-camera runtime cannot use unavailable map labels")
        if type(model.head.det_head).__name__ != "Sparse4DHead" or "denoise" in model.head.det_head.operation_order:
            raise ValueError("Use the qualified metadata-guided MomAD detector, not the unfinished denoise branch")
        if hasattr(model.head, "motion_plan_head") != (self.stage == 2):
            raise ValueError("Incorrect MomAD stage")
        if self.stage == 2:
            planner = model.head.motion_plan_head
            if type(planner).__name__ != "MotionPlanningHeadroboAD":
                raise ValueError("Not the native MomAD planner")
            if "next_token_predictor.lstm.lstm.weight_ih_l0" not in planner.state_dict():
                raise ValueError("Unregistered momentum predictor")
        if runner.rank == 0:
            Path(runner.work_dir).mkdir(parents=True, exist_ok=True)
            (Path(runner.work_dir) / "momad_contract.json").write_text(json.dumps(dict(
                model="MomAD", stage=self.stage, world_size=runner.world_size,
                map_branch=False, momentum_full_state=self.stage == 2,
                formal_training_started=False), indent=2))
