"""Fit SparseDrive priors only from the arm's training infos, with provenance."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np

CLASSES = ("car", "truck", "construction_vehicle", "bus", "trailer", "barrier",
           "motorcycle", "bicycle", "pedestrian", "traffic_cone")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cluster(values, k, shape):
    from sklearn.cluster import MiniBatchKMeans
    data = np.asarray(values, dtype=np.float32).reshape(-1, int(np.prod(shape)))
    if not len(data) or not np.isfinite(data).all():
        raise ValueError("Missing or non-finite train-only anchor observations")
    unique = np.unique(data, axis=0)
    count = min(k, len(unique))
    if count == len(unique):
        centers = unique
    else:
        centers = MiniBatchKMeans(n_clusters=count, random_state=0, n_init=3,
                                 batch_size=max(4096, count * 4)).fit(data).cluster_centers_
    return centers[np.arange(k) % count].reshape(k, *shape), len(data), count


def fit(info_path, output):
    if info_path.name not in ("gt_train.pkl", "mixed_train.pkl"):
        raise ValueError("Only the frozen GT or mixed training split may fit anchors")
    if output.exists():
        raise FileExistsError(output)
    with info_path.open("rb") as stream:
        rows = pickle.load(stream)["infos"]
    centers, motion, plan = [], [[] for _ in CLASSES], [[], [], []]
    domains = Counter()
    for row in rows:
        domains[row["benchmark_domain"]] += 1
        boxes = np.asarray(row["gt_boxes"])
        valid = np.asarray(row["valid_flag"], dtype=bool)
        valid &= np.linalg.norm(boxes[:, :2], axis=1) < 55
        centers.extend(boxes[valid, :3])
        future = np.asarray(row["gt_agent_fut_trajs"]).reshape(-1, 12, 2)
        masks = np.asarray(row["gt_agent_fut_masks"]).reshape(-1, 12)
        for i in np.flatnonzero(valid & (masks.sum(axis=1) == 12)):
            name = row["gt_names"][i]
            if name not in CLASSES:
                continue
            yaw = boxes[i, 6]
            c, s = np.cos(yaw), np.sin(yaw)
            rotation = np.array([[c, -s], [s, c]])
            motion[CLASSES.index(name)].append(future[i].cumsum(axis=0) @ rotation)
        if np.asarray(row["gt_ego_fut_masks"]).sum() == 6:
            command = int(np.asarray(row["gt_ego_fut_cmd"]).argmax())
            plan[command].append(np.asarray(row["gt_ego_fut_trajs"]).reshape(6, 2).cumsum(axis=0))
    det, observations, distinct = cluster(centers, 900, (3,))
    extras = np.tile(np.array([1, 1, 1, 1, 0, 0, 0, 0]), (900, 1))
    output.mkdir(parents=True)
    receipt = dict(status="complete", input=str(info_path), input_sha256=digest(info_path),
                   domains=dict(domains), seed=0, method="MiniBatchKMeans; no external priors",
                   det=dict(observations=observations, clusters=distinct), motion={}, plan={})
    motion_anchors = []
    for name, values in zip(CLASSES, motion):
        if values:
            array, n, k = cluster(values, 6, (12, 2))
            rule = "class-specific training futures"
        else:
            array, n, k = np.zeros((6, 12, 2), np.float32), 0, 0
            rule = "unobserved class: explicit stationary prior, not fitted supervision"
        motion_anchors.append(array)
        receipt["motion"][name] = dict(observations=n, clusters=k, rule=rule)
    pooled = [value for group in plan for value in group]
    plan_anchors = []
    for command, values in enumerate(plan):
        array, n, k = cluster(values or pooled, 6, (6, 2))
        plan_anchors.append(array)
        receipt["plan"][command] = dict(observations=len(values), clusters=k,
            rule="command-specific train futures" if values else "missing command: pooled train-only futures")
    np.save(output / "det.npy", np.concatenate([det, extras], axis=1).astype(np.float32))
    np.save(output / "motion.npy", np.stack(motion_anchors).astype(np.float32))
    np.save(output / "plan.npy", np.stack(plan_anchors).astype(np.float32))
    receipt["files"] = {p.name: digest(p) for p in output.glob("*.npy")}
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--infos", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(fit(args.infos, args.output)))
