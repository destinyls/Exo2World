"""Bounded CPU prefetch with step-addressed, reproducible augmentations."""

import copy
import hashlib
import pickle
import random

import numpy as np


def sample_plan(sampler_state, lengths, rank, source_step, steps, seed):
    rng = np.random.default_rng()
    rng.bit_generator.state = copy.deepcopy(sampler_state)
    plan = []
    for step in range(steps):
        domain = "virtual" if (rank + source_step + step) % 2 else "gt"
        index = int(rng.integers(lengths[domain]))
        augmentation_seed = int(np.random.SeedSequence(
            [seed, rank, source_step, step, 16102026]).generate_state(1)[0])
        plan.append((domain, index, augmentation_seed))
    return plan


def input_fingerprint(batch):
    h = hashlib.sha256()
    for tensor in (batch["img"], batch["gt_labels_3d"][0],
                   batch["gt_bboxes_3d"][0].tensor):
        h.update(tensor.numpy().tobytes())
    h.update(pickle.dumps(batch["img_metas"]))
    return h.hexdigest()


class PlannedBatches:
    """Load data lazily in spawned workers; never initialize CUDA there.

    Prefetched but unconsumed items are reproducible from the plan, so a resume
    needs only the consumed cursor and the model RNG, not worker queue contents.
    """

    def __init__(self, infos, cfg, plan, start=0, fingerprint_steps=0):
        self.infos, self.cfg, self.plan = infos, cfg, plan
        self.start, self.fingerprint_steps = start, fingerprint_steps
        self.datasets = None

    def __len__(self):
        return len(self.plan) - self.start

    def __getitem__(self, item):
        import torch
        from bootstrap import register
        from data import FrozenFourCameraData

        if self.datasets is None:
            register()
            self.datasets = {d: FrozenFourCameraData(self.infos / f"{d}_train.pkl", self.cfg)
                             for d in ("gt", "virtual")}
        step = self.start + item
        domain, index, seed = self.plan[step]
        before = (random.getstate(), np.random.get_state(), torch.get_rng_state())
        try:
            random.seed(seed)
            np.random.seed(seed)
            torch.random.default_generator.manual_seed(seed)
            batch = self.datasets[domain].train_batch(index, "cpu")
        finally:
            random.setstate(before[0])
            np.random.set_state(before[1])
            torch.set_rng_state(before[2])
        return dict(step=step + 1, domain=domain, index=index, batch=batch,
                    fingerprint=input_fingerprint(batch) if step < self.fingerprint_steps else None)


def worker_init(_worker_id):
    import cv2
    import torch

    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def identity(value):
    return value


def make_loader(dataset, workers):
    import torch

    options = dict(batch_size=None, num_workers=workers, collate_fn=identity,
                   generator=torch.Generator().manual_seed(0), pin_memory=False)
    if workers:
        options.update(multiprocessing_context="spawn", worker_init_fn=worker_init,
                       prefetch_factor=2, persistent_workers=True, timeout=300)
    return torch.utils.data.DataLoader(dataset, **options)


def to_device(batch, device):
    return dict(img=batch["img"].to(device), img_metas=batch["img_metas"],
                gt_bboxes_3d=[batch["gt_bboxes_3d"][0].to(device)],
                gt_labels_3d=[batch["gt_labels_3d"][0].to(device)])
