"""Build separate five-phase infos from dense nuScenes-style sources, never raw data."""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .geometry import MODEL_FROM_NATIVE, rotation, transform
from .schema import CAMERAS, FORMAT, Anchor, DetectionTargets, SensorFrame

NAME_MAPPING = {
    "movable_object.barrier": "barrier", "vehicle.bicycle": "bicycle",
    "vehicle.bus.rigid": "bus", "vehicle.bus.bendy": "bus", "vehicle.car": "car",
    "vehicle.construction": "construction_vehicle", "vehicle.motorcycle": "motorcycle",
    "human.pedestrian.adult": "pedestrian", "human.pedestrian.child": "pedestrian",
    "human.pedestrian.construction_worker": "pedestrian", "human.pedestrian.police_officer": "pedestrian",
    "movable_object.trafficcone": "traffic_cone", "vehicle.trailer": "trailer", "vehicle.truck": "truck",
}
TABLES = ("scene", "sample", "sample_data", "calibrated_sensor", "ego_pose",
          "sample_annotation", "instance", "category")


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def dump(path, obj):
    with Path(path).open("x") as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)
        stream.write("\n")


def source_path(root, relative):
    path = (root / relative).resolve()
    if root not in path.parents or not path.is_file() or not path.stat().st_size:
        raise ValueError(f"Missing/empty/out-of-root sensor file: {relative}")
    return str(path)


def read_tables(root):
    result = {}
    for table in TABLES:
        rows = json.loads((root / "v1.0-trainval" / f"{table}.json").read_text())
        result[table] = {row["token"]: row for row in rows}
        if len(result[table]) != len(rows):
            raise ValueError(f"Duplicate tokens in {table}")
    return result


def build_domain(root, domain, frozen, output, contract):
    prior = json.loads((frozen / f"{domain}_native/conversion_receipt.json").read_text())
    if Path(prior["source"]).resolve() != root:
        raise ValueError("Source root differs from frozen experiment")
    hashes = {name: digest(root / "v1.0-trainval" / f"{name}.json")
              for name in set(TABLES) | set(prior["source_json_sha256"])}
    if any(hashes[k] != v for k, v in prior["source_json_sha256"].items()):
        raise ValueError("Source tables differ from frozen experiment")
    if hashes["scene"] != contract["source_scene_table_sha256"][domain]:
        raise ValueError("Scene table differs from frozen split")
    tables = read_tables(root)
    grouped = defaultdict(list)
    for sample in tables["sample"].values():
        grouped[sample["scene_token"]].append(sample)
    eligible = set(contract[f"{domain}_train_scene_tokens"])
    if not eligible <= set(tables["scene"]):
        raise ValueError("Frozen training scenes missing from source")
    counts, phase_zero, scene_counts = Counter(), Counter(), Counter()
    splits = ("train", "val", "test") if domain == "gt" else ("train",)
    target_offsets = {split: {} for split in splits}
    ignored = Counter()

    def sensor_pose(sd):
        return transform(tables["ego_pose"][sd["ego_pose_token"]]) @ transform(
            tables["calibrated_sensor"][sd["calibrated_sensor_token"]])

    def annotation_name(ann):
        instance = tables["instance"][ann["instance_token"]]
        return tables["category"][instance["category_token"]]["name"]

    with ExitStack() as stack:
        streams = {(split, kind): stack.enter_context((output / f"{domain}_{split}.{kind}.jsonl").open("xb"))
                   for split in splits for kind in ("frames", "anchors", "targets")}

        def write(split, kind, record):
            stream = streams[split, kind]
            offset = stream.tell()
            stream.write((json.dumps(asdict(record), allow_nan=False) + "\n").encode())
            return offset

        for scene in sorted(tables["scene"].values(), key=lambda row: row["token"]):
            split = scene["split_name"]
            if split not in splits or (split == "train" and scene["token"] not in eligible):
                continue
            frames = sorted(grouped[scene["token"]], key=lambda row: row["timestamp"])
            if not frames or any(b["timestamp"] - a["timestamp"] != 100_000 for a, b in zip(frames, frames[1:])):
                raise ValueError(f"Source is not a contiguous 10 Hz scene: {scene['token']}")
            scene_counts[split] += 1
            # Dense labels are indexed only to find exactly +/-5 same-phase instances.
            instances = []
            for sample in frames:
                anns = [tables["sample_annotation"][token] for token in sample["anns"]]
                if any(a["sample_token"] != sample["token"] for a in anns):
                    raise ValueError("Annotation/sample mismatch")
                by_instance = {a["instance_token"]: a for a in anns}
                if len(by_instance) != len(anns):
                    raise ValueError("Duplicate instance within a frame")
                instances.append(by_instance)
            for index, sample in enumerate(frames):
                lidar = tables["sample_data"][sample["data"]["LIDAR_TOP"]]
                if lidar["timestamp"] != sample["timestamp"] or lidar["sample_token"] != sample["token"]:
                    raise ValueError("LiDAR/anchor timestamp mismatch")
                world = sensor_pose(lidar)
                world[:3, :3] = world[:3, :3] @ MODEL_FROM_NATIVE.T
                pose = tables["ego_pose"][lidar["ego_pose_token"]]
                cameras = {}
                for name in CAMERAS:
                    sd = tables["sample_data"][sample["data"][name]]
                    if sd["timestamp"] != sample["timestamp"] or sd["sample_token"] != sample["token"]:
                        raise ValueError("This source profile requires synchronous camera timestamps")
                    if (sd["width"], sd["height"]) != (1280, 704):
                        raise ValueError("Expected source metadata resolution 1280x704")
                    intrinsic = np.asarray(tables["calibrated_sensor"][sd["calibrated_sensor_token"]]["camera_intrinsic"])
                    if intrinsic.shape != (3, 3) or not np.isfinite(intrinsic).all():
                        raise ValueError("Invalid camera intrinsic")
                    cameras[name] = dict(path=source_path(root, sd["filename"]),
                                         intrinsic=intrinsic.tolist(), camera_to_global=sensor_pose(sd).tolist(),
                                         timestamp_us=sd["timestamp"], width=sd["width"], height=sd["height"])
                frame_id = f"{domain}:{sample['token']}"
                frame = SensorFrame(frame_id, sample["token"], domain, scene["token"], split, index,
                                    sample["timestamp"], source_path(root, lidar["filename"]), world.tolist(),
                                    pose["rotation"], pose["translation"], cameras)
                anchor = Anchor(frame_id, index % 5, f"{domain}:{scene['token']}:phase{index % 5}")
                boxes, names, velocities, velocity_valid = [], [], [], []
                for instance, ann in instances[index].items():
                    category = annotation_name(ann)
                    if category not in NAME_MAPPING:
                        ignored[category] += 1
                        continue
                    center = world[:3, :3].T @ (np.asarray(ann["translation"]) - world[:3, 3])
                    rot = world[:3, :3].T @ rotation(ann["rotation"])
                    width, length, height = ann["size"]
                    if min(width, length, height) <= 0:
                        raise ValueError("Non-positive box dimension")
                    boxes.append([*center.tolist(), length, width, height, math.atan2(rot[1, 0], rot[0, 0])])
                    names.append(NAME_MAPPING[category])
                    previous = index - 5 if index >= 5 and instance in instances[index - 5] else index
                    following = index + 5 if index + 5 < len(frames) and instance in instances[index + 5] else index
                    valid = previous != following
                    velocity = np.zeros(3)
                    if valid:
                        delta = (np.asarray(instances[following][instance]["translation"])
                                 - np.asarray(instances[previous][instance]["translation"]))
                        dt = (frames[following]["timestamp"] - frames[previous]["timestamp"]) / 1e6
                        velocity = world[:3, :3].T @ (delta / dt)
                    velocities.append(velocity[:2].tolist())
                    velocity_valid.append(valid)
                target = DetectionTargets(frame_id, boxes, names, velocities, velocity_valid)
                write(split, "frames", frame)
                write(split, "anchors", anchor)
                target_offsets[split][frame_id] = write(split, "targets", target)
                counts[split] += 1
                phase_zero[split] += index % 5 == 0
    expected = json.loads((frozen / "preparation_receipt.json").read_text())["counts"]
    for split in splits:
        comparable = counts[split] if split == "train" else phase_zero[split]
        if comparable != expected[f"{domain}_{split}"]:
            raise ValueError(f"Frozen source coverage changed: {domain}/{split}")
        dump(output / f"{domain}_{split}.target_offsets.json", target_offsets[split])
    # Detect concurrent source metadata edits before issuing the completion manifest.
    if any(digest(root / "v1.0-trainval" / f"{k}.json") != v for k, v in hashes.items()):
        raise ValueError("Source metadata changed during conversion")
    return dict(source=str(root), counts=dict(counts), scenes=dict(scene_counts),
                source_json_sha256=hashes, ignored_categories=dict(ignored))


def prepare(gt, virtual, frozen, output):
    roots = [Path(p).resolve() for p in (gt, virtual, frozen)]
    output = Path(output).resolve()
    if any(output == p or p in output.parents or output in p.parents for p in roots):
        raise ValueError("Output must be outside source datasets and frozen infos")
    contract_path = roots[2] / "split_contract.json"
    contract = json.loads(contract_path.read_text())
    output.mkdir(parents=True, exist_ok=False)
    receipts = {domain: build_domain(root, domain, roots[2], output, contract)
                for domain, root in zip(("gt", "virtual"), roots[:2])}
    dump(output / "split_contract.json", contract)
    receipt = dict(format=FORMAT, status="complete", domains=receipts,
                   source_hz=10, anchor_hz=2, phases=list(range(5)),
                   coordinates="model_lidar: right X, forward Y, up Z; boxes geometric center/lwh/yaw-rad",
                   velocity="same-phase +/-5 instance positions; world derivative rotated to current model LiDAR",
                   unavailable_velocity="zero with velocity_valid=false; adapter must declare handling",
                   frozen_split_sha256=digest(contract_path),
                   files={p.name: dict(sha256=digest(p), bytes=p.stat().st_size) for p in sorted(output.iterdir())})
    dump(output / "manifest.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("gt", "virtual", "frozen-infos", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.gt, args.virtual, args.frozen_infos, args.output)
    print(json.dumps({domain: value["counts"] for domain, value in result["domains"].items()}))


if __name__ == "__main__":
    main()
