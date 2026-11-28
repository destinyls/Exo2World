"""Rebuild detection-only JSONL indexes from source tables and a frozen split.

No pickle is loaded. Source tables and original experiment indexes stay read-only.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from sampling import phase_indices

SCRIPTS = Path(__file__).resolve().parents[3] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from prepare_virtual_rgb_diffusiondrive import (  # noqa: E402
    CAMERA_SLOTS,
    NAME_MAPPING,
    agent_velocity,
    frame_lookup,
    global_sensor_pose,
    load_table,
    rotation_matrix,
    sha256,
    source_file,
)

MODEL_FROM_NATIVE = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def prepare_domain(source: Path, domain: str, frozen: Path, output: Path, all_eval_phases: bool = False) -> dict:
    contract = json.loads((frozen / "split_contract.json").read_text())
    prior = json.loads((frozen / f"{domain}_native/conversion_receipt.json").read_text())
    if prior["source"] != str(source):
        raise ValueError("Source root differs from the frozen conversion")
    hashes = {name: sha256(source / "v1.0-trainval" / f"{name}.json") for name in prior["source_json_sha256"]}
    if hashes != prior["source_json_sha256"]:
        raise ValueError("Source JSON changed since the accepted benchmark")
    scenes = load_table(source, "scene")
    samples = load_table(source, "sample")
    sd = {x["token"]: x for x in load_table(source, "sample_data")}
    cs = {x["token"]: x for x in load_table(source, "calibrated_sensor")}
    poses = {x["token"]: x for x in load_table(source, "ego_pose")}
    anns = {x["token"]: x for x in load_table(source, "sample_annotation")}
    cats = {x["token"]: x["name"] for x in load_table(source, "category")}
    names = {x["token"]: NAME_MAPPING[cats[x["category_token"]]] for x in load_table(source, "instance")}
    grouped, locations = frame_lookup(samples)
    eligible = set(contract[f"{domain}_train_scene_tokens"])
    splits = ("train", "val", "test") if domain == "gt" else ("train",)
    handles = {s: (output / f"{domain}_{s}.jsonl").open("x") for s in splits}
    counts = dict.fromkeys(splits, 0)
    phase_zero_counts = dict.fromkeys(splits, 0)
    source_counts = dict.fromkeys(splits, 0)
    tokens = set()
    try:
        for ordinal, scene in enumerate(sorted(scenes, key=lambda x: x["name"])):
            split = scene["split_name"]
            if split not in splits or (split == "train" and scene["token"] not in eligible):
                continue
            frames = grouped[scene["token"]]
            source_counts[split] += len(frames)
            for phase, index in phase_indices(len(frames), split, all_eval_phases):
                sample = frames[index]
                if sample["token"] in tokens:
                    raise ValueError("Duplicate sample token")
                tokens.add(sample["token"])
                lidar = sd[sample["data"]["LIDAR_TOP"]]
                native_r, native_t = global_sensor_pose(lidar, cs, poses)
                model_r = native_r @ MODEL_FROM_NATIVE.T
                calib, pose = cs[lidar["calibrated_sensor_token"]], poses[lidar["ego_pose_token"]]
                w, x, y, z = calib["rotation"]
                c = math.sqrt(0.5)
                row = dict(
                    token=sample["token"],
                    scene_token=f"{scene['token']}:phase{phase}",
                    source_scene_token=scene["token"],
                    benchmark_domain=domain,
                    source_timestamp=sample["timestamp"],
                    timestamp=(ordinal * 5 + phase) * 20_000_000
                    + (index - phase) * 100_000
                    + (10**12 if domain == "virtual" else 0),
                    lidar_path=source_file(source, lidar["filename"]),
                    native_lidar_to_model=MODEL_FROM_NATIVE,
                    lidar2ego_rotation=[c * (w + z), c * (x - y), c * (x + y), c * (z - w)],
                    lidar2ego_translation=calib["translation"],
                    ego2global_rotation=pose["rotation"],
                    ego2global_translation=pose["translation"],
                    cams={},
                    gt_boxes=[],
                    gt_names=[],
                    gt_velocity=[],
                    valid_flag=[],
                )
                for camera in CAMERA_SLOTS:
                    cam = sd[sample["data"][camera]]
                    cr, ct = global_sensor_pose(cam, cs, poses)
                    row["cams"][camera] = dict(
                        data_path=source_file(source, cam["filename"]),
                        sensor2lidar_rotation=model_r.T @ cr,
                        sensor2lidar_translation=model_r.T @ (ct - native_t),
                        cam_intrinsic=cs[cam["calibrated_sensor_token"]]["camera_intrinsic"],
                    )
                for token in sample["anns"]:
                    ann = anns[token]
                    center = model_r.T @ (np.array(ann["translation"]) - native_t)
                    rotation = model_r.T @ rotation_matrix(ann["rotation"])
                    width, length, height = ann["size"]
                    row["gt_boxes"].append([*center, length, width, height, math.atan2(rotation[1, 0], rotation[0, 0])])
                    v = agent_velocity(ann, anns, locations, native_r)
                    row["gt_velocity"].append(MODEL_FROM_NATIVE[:2, :2] @ v)
                    row["gt_names"].append(names[ann["instance_token"]])
                    row["valid_flag"].append(True)
                handles[split].write(json.dumps(row, default=json_default, allow_nan=False) + "\n")
                counts[split] += 1
                phase_zero_counts[split] += phase == 0
    finally:
        for handle in handles.values():
            handle.close()
    expected = json.loads((frozen / "preparation_receipt.json").read_text())["counts"]
    for split, count in counts.items():
        reference_count = phase_zero_counts[split] if split != "train" and all_eval_phases else count
        if reference_count != expected[f"{domain}_{split}"]:
            raise ValueError(f"Frozen sample count mismatch: {domain}/{split}: {count}")
        if (split == "train" or all_eval_phases) and count != source_counts[split]:
            raise ValueError(f"Incomplete source-frame coverage: {domain}/{split}")
    return dict(
        source=str(source),
        counts=counts,
        source_json_sha256=hashes,
        source_frame_counts=source_counts,
        phase_zero_counts=phase_zero_counts,
    )


def main():
    parser = argparse.ArgumentParser()
    for name in ("gt", "virtual", "frozen-infos", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--all-eval-phases", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    for source in (args.gt.resolve(), args.virtual.resolve(), args.frozen_infos.resolve()):
        if output == source or source in output.parents or output in source.parents:
            raise ValueError("Output must be separate from all inputs")
    output.mkdir(parents=True, exist_ok=False)
    receipts = {
        d: prepare_domain(root, d, args.frozen_infos, output, args.all_eval_phases)
        for d, root in (("gt", args.gt), ("virtual", args.virtual))
    }
    (output / "split_contract.json").write_bytes((args.frozen_infos / "split_contract.json").read_bytes())
    receipt = dict(
        status="complete",
        format="detection-only-jsonl",
        domains=receipts,
        split_contract_sha256=sha256(output / "split_contract.json"),
        files={p.name: dict(sha256=sha256(p), bytes=p.stat().st_size) for p in output.glob("*.jsonl")},
        source_hz=10,
        temporal_hz=2,
        train_phases=list(range(5)),
        evaluation_phases=list(range(5)) if args.all_eval_phases else [0],
        metric_aggregation="merge all anchor predictions before computing metrics",
    )
    (output / "preparation_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({d: r["counts"] for d, r in receipts.items()}), flush=True)


if __name__ == "__main__":
    main()
