"""Deterministic per-update loading; prefetched observations are not consumed counts."""

import random
from contextlib import contextmanager

import numpy as np
import torch
from torch.utils.data import Dataset

from .model_profiles import PROFILES, profile
from .sampling import CycleSampler
from .schema import HistoryPolicy
from .temporal import TemporalIndex


@contextmanager
def augmentation_seed(seed, rank, update):
    python, numpy, cpu = random.getstate(), np.random.get_state(), torch.get_rng_state()
    value = int(np.random.SeedSequence([seed, rank, update, 317]).generate_state(1)[0])
    random.seed(value)
    np.random.seed(value)
    # CPU generator only: never alter the model's CUDA RNG in the zero-worker path.
    torch.random.default_generator.manual_seed(value)
    try:
        yield
    finally:
        random.setstate(python)
        np.random.set_state(numpy)
        torch.set_rng_state(cpu)


def adapter_for(name, policy, training=True, geometry=None):
    if name in ("bevheight_plus", "bevheight"):
        from ..bevheight_plus.inputs import HeightAdapter

        return HeightAdapter(name, policy, training=training, geometry=geometry)
    if name in PROFILES:
        from .multiview_inputs import MultiViewAdapter

        return MultiViewAdapter(name, policy, training=training, geometry=geometry)
    if name == "bevdepth":
        from tasks.detection_3d.bevdepth.temporal_adapter import BEVDepthAdapter

        return BEVDepthAdapter(len(policy.offsets_us), missing_velocity="zero", geometry=geometry)
    if name == "bevformer":
        from tasks.detection_3d.bevformer.bootstrap import model_config, register
        from tasks.detection_3d.bevformer.temporal_adapter import BEVFormerAdapter

        register()
        cfg = model_config(image_scale=float(geometry.affine[0, 0]) if geometry else .625)
        cfg.queue_length = len(policy.offsets_us)
        return BEVFormerAdapter(cfg, training=training, missing_velocity="zero")
    raise ValueError("Unknown model")


class TemporalUpdates(Dataset):
    def __init__(self, infos, model, mixed, seed, rank, world, start, end, policy=None, geometry=None,
                 sampling_policy="balanced", current_only_until=None):
        self.infos, self.model, self.mixed = str(infos), model, mixed
        self.seed, self.rank, self.world = seed, rank, world
        self.start, self.end = start, end
        self.policy = policy or (profile(model).policy() if model in PROFILES else HistoryPolicy())
        self.geometry = geometry
        self.sampling_policy = sampling_policy
        if current_only_until is not None and (model != "bevheight_plus" or current_only_until != 10000):
            raise ValueError("Compact image loading requires the approved ++ temporal boundary")
        self.current_only_until = current_only_until
        self.datasets = self.adapter = self.sampler = None

    def __len__(self):
        return self.end - self.start

    def __getitem__(self, offset):
        if not 0 <= offset < len(self):
            raise IndexError(offset)
        if self.datasets is None:
            self.datasets = {domain: TemporalIndex(self.infos, domain, "train", policy=self.policy, allow_targets=True)
                             for domain in (("gt", "virtual") if self.mixed else ("gt",))}
            self.adapter = adapter_for(self.model, self.policy, geometry=self.geometry)
            self.sampler = CycleSampler({d: len(v) for d, v in self.datasets.items()}, self.seed, self.world,
                                        1, self.mixed, self.sampling_policy)
        update = self.start + offset
        domain, index = self.sampler.sample(update, self.rank)
        sample = self.datasets[domain][index]
        with augmentation_seed(self.seed, self.rank, update):
            options = {"current_only": True} if self.current_only_until is not None and update < self.current_only_until else {}
            batch = self.adapter.encode(sample, self.datasets[domain].targets(sample), **options)
        if self.model == "bevdepth":
            # The existing qualified CPU target builder uses the upstream equations.
            from tasks.detection_3d.bevdepth.targets import prepare_targets

            batch["targets"] = prepare_targets([batch["boxes"]], [batch["labels"]])
        return dict(batch=batch, domain=domain, index=index, step=update + 1,
                    frame_id=sample.current.frame_id, history_ids=[f.frame_id for f in sample.frames],
                    timestamps_us=[f.timestamp_us for f in sample.frames], history_valid=sample.valid_history)


def to_device(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=True)
    if isinstance(value, dict):
        return {k: to_device(v, device) for k, v in value.items()}
    if isinstance(value, list):
        return [to_device(v, device) for v in value]
    if isinstance(value, tuple):
        return tuple(to_device(v, device) for v in value)
    if type(value).__module__.startswith("mmdet3d") and hasattr(value, "to"):
        return value.to(device)
    return value


def worker_init(_):
    import cv2

    torch.set_num_threads(1)
    cv2.setNumThreads(1)


def identity(item):
    # Keep NumPy can_bus/lidar2img metadata intact for the upstream BEVFormer.
    return item


def evaluation_infos(index):
    """Ground truth enters only the metric evaluator, after predictions are complete."""
    from pyquaternion import Quaternion

    from .geometry import transform

    result = []
    for i in range(len(index)):
        sample = index[i]
        frame, targets = sample.current, index.targets(sample)
        ego = transform(dict(rotation=frame.ego_rotation, translation=frame.ego_translation))
        lidar_to_ego = np.linalg.solve(ego, np.asarray(frame.model_to_global))
        result.append(dict(token=frame.frame_id, gt_boxes=targets.boxes, gt_names=targets.names,
                           gt_velocity=targets.velocities, valid_flag=[True] * len(targets.boxes),
                           lidar2ego_rotation=Quaternion(matrix=lidar_to_ego[:3, :3]).elements.tolist(),
                           lidar2ego_translation=lidar_to_ego[:3, 3].tolist(),
                           ego2global_rotation=frame.ego_rotation, ego2global_translation=frame.ego_translation))
    return result
