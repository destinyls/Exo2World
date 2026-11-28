"""JSONL data, bounded CPU prefetch and explicit native LiDAR depth supervision."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from geometry import CAMERAS, CLASSES, camera_matrices, project_depth
from sampling import CycleSampler
from torch.utils.data import Dataset


class FourCameraData:
    def __init__(self, path):
        self.path = Path(path)
        with self.path.open() as f:
            self.infos = [json.loads(line) for line in f]
        for row in self.infos:
            for key, shape in (("gt_boxes", (-1, 7)), ("gt_velocity", (-1, 2))):
                row[key] = np.asarray(row[key], dtype=np.float32).reshape(shape)

    def frame(self, index, training=True):
        row = self.infos[index]
        images, sensors, intrins, idas, depths = [], [], [], [], []
        points = None
        if training:
            points = np.fromfile(row["lidar_path"], dtype=np.float32).reshape(-1, 5)
            if not len(points) or not np.isfinite(points[:, :3]).all():
                raise ValueError(f"Invalid LiDAR: {row['token']}")
        for name in CAMERAS:
            camera = row["cams"][name]
            image = cv2.imread(camera["data_path"])
            if image is None or image.shape != (704, 1280, 3):
                raise ValueError(f"Invalid image: {camera['data_path']}")
            image = cv2.resize(image, (800, 440), interpolation=cv2.INTER_LINEAR)
            image = image[:, :, ::-1].astype(np.float32)
            image = (image - np.array([123.675, 116.28, 103.53], np.float32)) / np.array(
                [58.395, 57.12, 57.375], np.float32
            )
            image = np.pad(image, ((0, 8), (0, 0), (0, 0)))
            images.append(image.transpose(2, 0, 1))
            sensor, intrinsic, ida = camera_matrices(camera)
            sensors.append(sensor)
            intrins.append(intrinsic)
            idas.append(ida)
            if training:
                depths.append(project_depth(points, camera, row["native_lidar_to_model"]))
        valid = np.asarray(row["valid_flag"], dtype=bool) & np.isin(row["gt_names"], CLASSES)
        boxes = np.concatenate((row["gt_boxes"], row["gt_velocity"]), axis=1)[valid]
        labels = np.array([CLASSES.index(n) for n, v in zip(row["gt_names"], valid) if v], np.int64)
        mats = dict(
            sensor2ego_mats=torch.from_numpy(np.stack(sensors)[None, None]),
            intrin_mats=torch.from_numpy(np.stack(intrins)[None, None]),
            ida_mats=torch.from_numpy(np.stack(idas)[None, None]),
            bda_mat=torch.eye(4)[None],
        )
        return dict(
            images=torch.from_numpy(np.stack(images)[None, None]),
            mats=mats,
            boxes=torch.from_numpy(boxes),
            labels=torch.from_numpy(labels),
            depth=torch.from_numpy(np.stack(depths)[None]) if training else None,
            token=row["token"],
            index=index,
        )


def worker_init(_):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


class PlannedBatches(Dataset):
    def __init__(
        self, infos, mixed, rank, seed, total, start=0, batch_size=1, cpu_targets=False, sampling="iid", world_size=8
    ):
        self.paths = {d: str(Path(infos) / f"{d}_train.jsonl") for d in (("gt", "virtual") if mixed else ("gt",))}
        self.mixed, self.rank, self.seed = mixed, rank, seed
        self.total, self.start, self.datasets = total, start, None
        self.batch_size = batch_size
        self.cpu_targets = cpu_targets
        if sampling not in ("iid", "cycle"):
            raise ValueError("Unknown sampling policy")
        self.sampling, self.world_size, self.cycle_sampler = sampling, world_size, None

    def __len__(self):
        return self.total - self.start

    def __getitem__(self, offset):
        if self.datasets is None:
            self.datasets = {d: FourCameraData(p) for d, p in self.paths.items()}
        if self.sampling == "cycle" and self.cycle_sampler is None:
            self.cycle_sampler = CycleSampler(
                {d: len(v.infos) for d, v in self.datasets.items()},
                self.seed,
                self.world_size,
                self.batch_size,
                self.mixed,
            )
        step = self.start + offset
        rng = np.random.default_rng([self.seed, self.rank, step, 731])
        items, domains = [], []
        for j in range(self.batch_size):
            domain = "virtual" if self.mixed and (step + self.rank + j) % 2 else "gt"
            if self.cycle_sampler is not None:
                domain, index = self.cycle_sampler.sample(step, self.rank, j)
            else:
                index = int(rng.integers(len(self.datasets[domain].infos)))
            items.append(self.datasets[domain].frame(index))
            domains.append(domain)
        batch = dict(
            images=torch.cat([x["images"] for x in items]),
            mats={key: torch.cat([x["mats"][key] for x in items]) for key in items[0]["mats"]},
            boxes=[x["boxes"] for x in items],
            labels=[x["labels"] for x in items],
            depth=torch.cat([x["depth"] for x in items]),
            token=[x["token"] for x in items],
            index=[x["index"] for x in items],
            domain=domains,
            step=step + 1,
        )
        if self.cpu_targets:
            from targets import prepare_targets

            batch["targets"] = prepare_targets(batch["boxes"], batch["labels"])
        return batch


def to_device(item, device):
    item = dict(item)
    item["images"] = item["images"].to(device, non_blocking=True)
    item["mats"] = {k: v.to(device, non_blocking=True) for k, v in item["mats"].items()}
    for key in ("boxes", "labels"):
        values = item[key]
        item[key] = (
            [v.to(device, non_blocking=True) for v in values]
            if isinstance(values, list)
            else values.to(device, non_blocking=True)
        )
    if item["depth"] is not None:
        item["depth"] = item["depth"].to(device, non_blocking=True)
    if "targets" in item:
        item["targets"] = tuple([value.to(device, non_blocking=True) for value in group] for group in item["targets"])
    return item
