"""Read-only dataset adapters for the GT / GT+Virtual controlled benchmark."""
from __future__ import annotations

import argparse
import copy
import json
import math
import pickle
import re
import shutil
from pathlib import Path

import numpy as np

from prepare_virtual_rgb_diffusiondrive import build_infos, load_table, rotation_matrix, sha256


# Native: forward +X, left +Y. Model: right +X, forward +Y.
MODEL_FROM_NATIVE = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])


def source_recording(name: str) -> str:
    match = re.fullmatch(r"(.+)_vehicle_[12]_seg\d+", name)
    if match is None:
        match = re.fullmatch(r"(.+)_\d+_virtual_\d+", name)
    if match is None:
        raise ValueError(f"Unknown source lineage: {name}")
    return match.group(1)


def split_contract(gt: Path, virtual: Path) -> dict:
    tables = {"gt": load_table(gt, "scene"), "virtual": load_table(virtual, "scene")}
    groups = {}
    for domain, root in (("gt", gt), ("virtual", virtual)):
        splits = load_table(root, "split")
        names = [name for split in splits.values() for name in split]
        if len(names) != len(set(names)) or set(names) != {s["name"] for s in tables[domain]}:
            raise ValueError(f"Incomplete or overlapping {domain} scene splits")
        groups[domain] = {k: set(map(source_recording, v)) for k, v in splits.items()}
    recording_groups = {d: {k: {name[:19] for name in names} for k, names in v.items()}
                        for d, v in groups.items()}
    if recording_groups["gt"]["val"] & recording_groups["gt"]["test"]:
        raise ValueError("GT validation and test share recording timestamps; explicit resplit required")
    held_out = recording_groups["gt"]["val"] | recording_groups["gt"]["test"]
    safe_gt = [s for s in tables["gt"] if s["split_name"] == "train" and s["name"][:19] not in held_out]
    safe_sources = {source_recording(s["name"]) for s in safe_gt}
    if not safe_gt:
        raise ValueError("No GT training scenes survive recording-level exclusion")
    eligible = [s["token"] for s in tables["virtual"]
                if s["split_name"] == "train"
                and source_recording(s["name"]) in safe_sources and s["name"][:19] not in held_out]
    if not eligible:
        raise ValueError("No source-matched Virtual training scenes")
    return {
        "grouping": "recording timestamp YYYY-MM-DD-HH-MM-SS across subclips, vehicles and virtual variants",
        "source_clip_groups": {d: {s: sorted(g) for s, g in v.items()} for d, v in groups.items()},
        "recording_groups": {d: {s: sorted(g) for s, g in v.items()} for d, v in recording_groups.items()},
        "gt_train_scene_tokens": sorted(s["token"] for s in safe_gt),
        "purged_gt_train_scenes": [s["name"] for s in tables["gt"]
                                  if s["split_name"] == "train" and s["name"][:19] in held_out],
        "purged_training_recordings": sorted(recording_groups["gt"]["train"] & held_out),
        "virtual_train_scene_tokens": sorted(eligible),
        "excluded_virtual_scenes": len(tables["virtual"]) - len(eligible),
        "gt_scene_counts": {k: len(v) for k, v in load_table(gt, "split").items()},
        "source_scene_table_sha256": {d: sha256(root / "v1.0-trainval/scene.json")
                                      for d, root in (("gt", gt), ("virtual", virtual))},
    }


def canonical_info(original: dict, domain: str) -> dict:
    """Rotate every geometric quantity, including extrinsics, not just futures."""
    info = copy.deepcopy(original)
    transform = MODEL_FROM_NATIVE
    boxes = info["gt_boxes"]
    boxes[:, :3] = boxes[:, :3] @ transform.T
    boxes[:, 6] = (boxes[:, 6] + math.pi / 2 + math.pi) % (2 * math.pi) - math.pi
    for key in ("gt_velocity", "gt_agent_fut_trajs", "gt_ego_fut_trajs"):
        values = np.asarray(info[key])
        shape = values.shape
        info[key] = (values.reshape(-1, 2) @ transform[:2, :2].T).reshape(shape).astype(values.dtype)
    endpoint = (info["gt_ego_fut_trajs"] * info["gt_ego_fut_masks"][:, None]).sum(axis=0)
    info["gt_ego_fut_cmd"] = np.eye(3, dtype=np.float32)[
        0 if endpoint[0] >= 2 else 1 if endpoint[0] <= -2 else 2]
    for camera in info["cams"].values():
        camera["sensor2lidar_rotation"] = transform @ camera["sensor2lidar_rotation"]
        camera["sensor2lidar_translation"] = transform @ camera["sensor2lidar_translation"]
    # q(native->ego) * q(model->native), with model->native = Rz(-pi/2).
    w, x, y, z = info["lidar2ego_rotation"]
    c = math.sqrt(0.5)
    info["lidar2ego_rotation"] = [c * (w + z), c * (x - y), c * (x + y), c * (z - w)]
    info["benchmark_domain"] = domain
    info["native_lidar_to_model"] = transform.tolist()
    if domain == "virtual":
        # Both independently exported data sets start their synthetic clocks at zero.
        info["timestamp"] += 10**12
        info["instance_inds"] = info["instance_inds"] + 10**8
    return info


def geometry_checks(native: dict, model: dict) -> dict:
    points = np.array([[2., 1., 10.], [20., -4., 3.], [-6., 3., 1.]])
    rotated = points @ MODEL_FROM_NATIVE.T
    errors = []
    for name, camera in native["cams"].items():
        other = model["cams"][name]
        before = (points - camera["sensor2lidar_translation"]) @ camera["sensor2lidar_rotation"]
        after = (rotated - other["sensor2lidar_translation"]) @ other["sensor2lidar_rotation"]
        errors.append(float(np.max(np.abs(before - after))))
        np.testing.assert_allclose(camera["cam_intrinsic"], other["cam_intrinsic"], atol=0, rtol=0)
    before = points @ rotation_matrix(native["lidar2ego_rotation"]).T
    after = rotated @ rotation_matrix(model["lidar2ego_rotation"]).T
    errors.append(float(np.max(np.abs(before - after))))
    if max(errors) > 1e-8:
        raise ValueError("Coordinate transform changed camera/world geometry")
    return {"max_camera_ego_coordinate_error_m": max(errors)}


def prepare(gt: Path, virtual: Path, output: Path, native_cache: Path | None = None) -> dict:
    if any(output == root or root in output.parents or output in root.parents for root in (gt, virtual)):
        raise ValueError("Benchmark output must be outside source datasets")
    if output.exists():
        raise FileExistsError(f"Benchmark preparation never overwrites: {output}")
    contract = split_contract(gt, virtual)
    output.mkdir(parents=True)
    (output / "split_contract.json").write_text(json.dumps(contract, indent=2) + "\n")
    all_infos = {}
    receipts = {}
    eligible = set(contract["virtual_train_scene_tokens"])
    gt_eligible = set(contract["gt_train_scene_tokens"])
    for domain, root in (("gt", gt), ("virtual", virtual)):
        raw = output / (domain + "_native")
        cached = native_cache / (domain + "_native") if native_cache else None
        if cached and (cached / "conversion_receipt.json").exists():
            receipt = json.loads((cached / "conversion_receipt.json").read_text())
            assert receipt["status"] == "complete" and receipt["source"] == str(root)
            for table, expected in receipt["source_json_sha256"].items():
                assert sha256(root / "v1.0-trainval" / f"{table}.json") == expected
            for entry in receipt["derived_infos"].values():
                assert sha256(cached / Path(entry["path"]).name) == entry["sha256"]
            shutil.copytree(cached, raw)
        else:
            build_infos(root, raw)
        receipts[domain] = json.loads((raw / "conversion_receipt.json").read_text())
        for split in ("train", "val", "test"):
            if domain == "virtual" and split != "train":
                continue
            with (raw / f"gt_vehicle_infos_{split}.pkl").open("rb") as handle:
                source = pickle.load(handle)
            native = source["infos"]
            if domain == "virtual":
                native = [row for row in native if row["source_scene_token"] in eligible]
            elif split == "train":
                native = [row for row in native if row["source_scene_token"] in gt_eligible]
            rows = [canonical_info(row, domain) for row in native]
            checks = [geometry_checks(native[i], rows[i]) for i in sorted({0, len(rows)//2, len(rows)-1})]
            metadata = dict(source["metadata"], benchmark_domain=domain,
                            evaluation_scope="GT Vehicle four-camera offline planning benchmark",
                            coordinate_system="model_x=-native_y; model_y=native_x; z unchanged",
                            lidar_points_on_disk="native; CanonicalizeNativeLidarPoints rotates before depth supervision",
                            geometry_checks=checks)
            path = output / f"{domain}_{split}.pkl"
            with path.open("xb") as handle:
                pickle.dump({"infos": rows, "metadata": metadata}, handle, protocol=4)
            all_infos[domain + "_" + split] = rows
    mixed = sorted(all_infos["gt_train"] + all_infos["virtual_train"], key=lambda row: row["timestamp"])
    tokens = [row["token"] for row in mixed]
    if len(set(tokens)) != len(tokens):
        raise ValueError("GT and Virtual sample tokens collide")
    with (output / "mixed_train.pkl").open("xb") as handle:
        pickle.dump({"infos": mixed, "metadata": dict(metadata, benchmark_domain="mixed",
                    source_dataset=[gt.name, virtual.name])}, handle, protocol=4)
    result = {
        "status": "complete", "counts": {key: len(rows) for key, rows in all_infos.items()},
        "eligible_virtual_scenes": len(eligible), "source_recording_split": contract,
        "files": {p.name: {"sha256": sha256(p), "bytes": p.stat().st_size} for p in output.glob("*.pkl")},
        "source_receipts": receipts,
        "raw_info_warning": "*_native indexes are conversion intermediates, NOT valid planning input",
    }
    (output / "preparation_receipt.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--virtual", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--native-cache", type=Path)
    args = parser.parse_args()
    result = prepare(args.gt.resolve(), args.virtual.resolve(), args.output.resolve(), args.native_cache)
    print(json.dumps({k: result[k] for k in ("status", "counts", "eligible_virtual_scenes")}))
