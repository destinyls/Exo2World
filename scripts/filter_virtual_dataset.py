#!/usr/bin/env python3
"""Publish an independent Virtual nuScenes subset from a frozen pose audit."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import pickle
import shutil
import stat
import sys
import zipfile

from prepare_virtual_conditions import VirtualSource, contained_file, digest, indexed, safe_relative

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "occ_render/data_processing"))
from generated_rgb_nuscenes import GenerationEntry, _filter_subset_tables

VERSION = "v1.0-trainval"
VOCABULARIES = ("category", "attribute", "visibility")


def write_json(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def event(stage: str, **values: object) -> None:
    print(json.dumps({"stage": stage, **values}), flush=True)


def select_rows(tables: dict, audit: dict, hashes: dict, expected_excluded: int) -> tuple[list, list]:
    if audit.get("schema_version") != 2 or audit["counts"]["invalid"]:
        raise ValueError("Require a valid strict schema-2 pose audit")
    for name, expected in audit["metadata_sha256"].items():
        if hashes.get(name) != expected:
            raise ValueError(f"Source metadata changed since audit: {name}")
    rows = {r["scene_token"]: r for r in audit["rows"]}
    scenes = indexed(tables["scene"], "scene")
    if len(rows) != len(audit["rows"]) or set(rows) != set(scenes):
        raise ValueError("Audit must cover every source scene exactly once")
    retained, excluded = [], []
    for scene in tables["scene"]:
        row = rows[scene["token"]]
        if row["scene_name"] != scene["name"] or scene["name"] not in tables["split"][row["split"]]:
            raise ValueError("Audit identity/split mismatch")
        if row["classification"] == "correction_candidate":
            if row["exact_pose_constant"] is not False:
                raise ValueError("Contradictory exclusion evidence")
            excluded.append(row)
        elif row["classification"] in ("constant_pose", "outside_bounds"):
            retained.append(row)
        else:
            raise ValueError("Unexpected audit classification")
    if len(excluded) != expected_excluded or len(excluded) != audit["counts"]["correction_candidate"]:
        raise ValueError("Exclusion count differs from the approved inventory")
    return retained, excluded


def filter_tables(tables: dict, retained: list) -> dict:
    entries = [GenerationEntry(r["scene_token"], r["scene_name"], {}, {}) for r in retained]
    subset, _ = _filter_subset_tables(tables, entries)
    # Preserve semantic vocabularies; category order must not become a new label mapping.
    for name in VOCABULARIES:
        subset[name] = tables[name]
    allowed_names = {r["scene_name"] for r in retained}
    if "annotations" in tables:
        original = tables["annotations"]
        if set(original) != {"train_split", "val_split", "test_split", "scene_infos"}:
            raise ValueError("Unknown annotations.json schema")
        subset["annotations"] = {
            **{f"{split}_split": [n for n in original[f"{split}_split"] if n in allowed_names]
               for split in ("train", "val", "test")},
            "scene_infos": {n: v for n, v in original["scene_infos"].items() if n in allowed_names},
        }
    unknown = set(tables) - set(subset)
    if unknown:
        raise ValueError(f"Unfiltered source tables: {sorted(unknown)}")
    return subset


def validate_tables(tables: dict) -> dict:
    indexes = {name: indexed(rows, name) for name, rows in tables.items() if isinstance(rows, list)}
    relations = {
        "scene": {"log_token": "log", "first_sample_token": "sample", "last_sample_token": "sample"},
        "sample": {"scene_token": "scene"},
        "sample_data": {"sample_token": "sample", "ego_pose_token": "ego_pose", "calibrated_sensor_token": "calibrated_sensor"},
        "calibrated_sensor": {"sensor_token": "sensor"},
        "sample_annotation": {"sample_token": "sample", "instance_token": "instance", "visibility_token": "visibility"},
        "instance": {"category_token": "category", "first_annotation_token": "sample_annotation", "last_annotation_token": "sample_annotation"},
    }
    for name, fields in relations.items():
        for row in tables[name]:
            for field, target in fields.items():
                if row.get(field) and row[field] not in indexes[target]:
                    raise ValueError(f"Dangling {name}.{field}: {row['token']}")
    for name in ("sample", "sample_data", "sample_annotation"):
        for row in tables[name]:
            for field, reverse in (("prev", "next"), ("next", "prev")):
                token = row.get(field)
                if token and (token not in indexes[name] or indexes[name][token].get(reverse) != row["token"]):
                    raise ValueError(f"Broken {name}.{field} chain")
    for row in tables["sample"]:
        for token in row.get("data", {}).values():
            if indexes["sample_data"][token]["sample_token"] != row["token"]:
                raise ValueError("Wrong sample.data owner")
        for token in row.get("anns", []):
            if indexes["sample_annotation"][token]["sample_token"] != row["token"]:
                raise ValueError("Wrong sample.anns owner")
    for row in tables["sample_annotation"]:
        if any(t not in indexes["attribute"] for t in row["attribute_tokens"]):
            raise ValueError("Missing annotation attribute")
    for row in tables["map"]:
        if not set(row["log_tokens"]) <= set(indexes["log"]):
            raise ValueError("Missing map log")
    samples_by_scene: dict[str, set] = {}
    for row in tables["sample"]:
        samples_by_scene.setdefault(row["scene_token"], set()).add(row["token"])
    for scene in tables["scene"]:
        tokens, previous, token = [], "", scene["first_sample_token"]
        while token:
            if token in tokens:
                raise ValueError("Sample chain cycle")
            sample = indexes["sample"][token]
            if sample["scene_token"] != scene["token"] or sample["prev"] != previous:
                raise ValueError("Scene/sample chain mismatch")
            if tokens and sample["timestamp"] - indexes["sample"][tokens[-1]]["timestamp"] != 100000:
                raise ValueError("Non-10Hz sample chain")
            tokens.append(token)
            previous, token = token, sample["next"]
        if len(tokens) != 81 or scene["nbr_samples"] != 81 or previous != scene["last_sample_token"]:
            raise ValueError("Incomplete 81-frame scene")
        if set(tokens) != samples_by_scene[scene["token"]]:
            raise ValueError("Orphan scene samples")
    membership = Counter(n for names in tables["split"].values() for n in names)
    if set(membership) != {s["name"] for s in tables["scene"]} or any(v != 1 for v in membership.values()):
        raise ValueError("Split overlap or incomplete coverage")
    if "annotations" in tables:
        aux = tables["annotations"]
        if set(aux["scene_infos"]) != set(membership):
            raise ValueError("Auxiliary scene index differs")
        for split, names in tables["split"].items():
            if aux[f"{split}_split"] != names:
                raise ValueError("Auxiliary split differs")
        for scene in tables["scene"]:
            frames = aux["scene_infos"][scene["name"]]
            if set(frames) != samples_by_scene[scene["token"]]:
                raise ValueError("Auxiliary frame index differs")
    return {"table_counts": {name: len(rows) for name, rows in tables.items()},
            "split_counts": {name: len(rows) for name, rows in tables["split"].items()},
            "referential_integrity": "passed", "sample_chains_81_frames_10hz": "passed"}


def write_inventory(root: Path, name: str, rows: list) -> None:
    fields = ("scene_name", "scene_token", "split", "classification", "exact_pose_constant",
              "max_translation_from_anchor_m", "max_rotation_from_anchor_deg", "motion_review_required")
    with (root / f"{name}.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    write_json(root / f"{name}.json", rows)


def filtered_infos(path: Path, samples: dict, expected_tokens: set) -> dict:
    # Only load the user-owned source export; never use untrusted downloaded pickles.
    with path.open("rb") as stream:
        value = pickle.load(stream)
    if not isinstance(value, dict) or "infos" not in value:
        raise ValueError(f"Unknown training index schema: {path.name}")
    def token(row: dict) -> str:
        identity = row.get("sample_token", row.get("token"))
        if not identity or (row.get("token") and row["token"] != identity):
            raise ValueError("Missing or conflicting PKL sample identity")
        return identity

    infos = [row for row in value["infos"] if token(row) in expected_tokens]
    if {token(row) for row in infos} != expected_tokens or len(infos) != len(expected_tokens):
        raise ValueError(f"Incomplete/duplicate PKL tokens: {path.name}")
    for row in infos:
        sample = samples[token(row)]
        if row.get("scene_token", sample["scene_token"]) != sample["scene_token"]:
            raise ValueError("PKL scene association differs")
    return {**value, "infos": infos}


def copy_verified(stream: object, target: Path, expected_size: int) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    checksum, size = hashlib.sha256(), 0
    with target.open("xb") as output:
        while chunk := stream.read(1024 * 1024):
            output.write(chunk)
            checksum.update(chunk)
            size += len(chunk)
    value = checksum.hexdigest()
    if size != expected_size or digest(target) != value:
        raise ValueError(f"Copy/readback mismatch: {target}")
    return value


def build(dataset: Path, output: Path, audit_path: Path, *, expected_excluded: int = 168,
          devkit_check: bool = True) -> dict:
    source_root, output = dataset.resolve(), output.absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if source_root == output.resolve() or source_root in output.resolve().parents or output.resolve() in source_root.parents:
        raise ValueError("Source and destination must be independent sibling datasets")
    staging = output.with_name(output.name + ".partial")
    if staging.exists() or staging.is_symlink():
        raise FileExistsError(staging)
    audit = json.loads(audit_path.read_text())
    if devkit_check:
        from nuscenes.nuscenes import NuScenes
    with ExitStack() as stack:
        source = stack.enter_context(VirtualSource(source_root))
        event("load_metadata")
        tables = {Path(name).stem: source.read(Path(name).stem) for name in source.tables}
        retained, excluded = select_rows(tables, audit, source.read_sha256, expected_excluded)
        subset = filter_tables(tables, retained)
        validation = validate_tables(subset)
        samples = indexed(subset["sample"], "sample")
        names = {r["scene_name"] for r in retained}
        scene_names = {r["token"]: r["name"] for r in subset["scene"]}
        # Every plan entry is a concrete independent file, never a directory link.
        files: dict[str, tuple[Path | zipfile.ZipFile, zipfile.ZipInfo | None, int]] = {}
        relatives = {r["filename"] for r in subset["sample_data"]}
        relatives.update(r["filename"] for r in subset["map"] if r.get("filename"))
        lidar_archive_path = source_root / "samples/LIDAR_TOP.zip"
        lidar_members = {}
        if lidar_archive_path.is_file():
            lidar_archive = stack.enter_context(zipfile.ZipFile(lidar_archive_path))
            for member in lidar_archive.infolist():
                relative = "samples/" + safe_relative(member.filename).as_posix()
                if relative in lidar_members:
                    raise ValueError("Duplicate LiDAR archive entries")
                lidar_members[relative] = member
        for relative in sorted(relatives):
            relative = safe_relative(relative).as_posix()
            candidate = source_root / relative
            if not candidate.exists() and not candidate.is_symlink() and relative in lidar_members:
                member = lidar_members[relative]
                if member.is_dir() or member.file_size <= 0 or stat.S_ISLNK(member.external_attr >> 16):
                    raise ValueError("Invalid selected LiDAR archive entry")
                files[relative] = (lidar_archive, member, member.file_size)
                continue
            path = contained_file(source_root, relative)
            files[relative] = (path, None, path.stat().st_size)
        variants = [name for name in ("gts", "gts_0.2")
                    if (source_root / name).is_dir() or (source_root / (name + ".zip")).is_file()]
        if "gts" not in variants:
            raise FileNotFoundError("Native gts OCC is required")
        for variant in variants:
            required = {f"{variant}/{scene_names[r['scene_token']]}/{r['token']}/labels.npz" for r in subset["sample"]}
            metadata = f"{variant}/occ_meta.json"
            if (source_root / variant).is_dir():
                if (source_root / metadata).is_file():
                    required.add(metadata)
                for relative in sorted(required):
                    path = contained_file(source_root, relative)
                    files[relative] = (path, None, path.stat().st_size)
            else:
                archive = stack.enter_context(zipfile.ZipFile(source_root / (variant + ".zip")))
                entries = archive.infolist()
                if len({r.filename for r in entries}) != len(entries):
                    raise ValueError("Duplicate OCC archive entries")
                if metadata in archive.namelist():
                    required.add(metadata)
                for entry in entries:
                    if entry.filename not in required:
                        continue
                    safe_relative(entry.filename)
                    if entry.is_dir() or entry.file_size <= 0 or stat.S_ISLNK(entry.external_attr >> 16):
                        raise ValueError("Invalid selected OCC archive entry")
                    files[entry.filename] = (archive, entry, entry.file_size)
                if not required <= set(files):
                    raise ValueError("Selected OCC files missing from archive")
        required_bytes = sum(value[2] for value in files.values())
        free_bytes = shutil.disk_usage(output.parent).free
        if free_bytes < required_bytes * 1.1 + 4 * 1024**3:
            raise OSError("Insufficient free space for independent copy plus reserve")
        event("plan", retained=len(retained), excluded=len(excluded), files=len(files), bytes=required_bytes,
              splits=validation["split_counts"], variants=variants)
        staging.mkdir()
        (staging / VERSION).mkdir()
        write_inventory(staging, "excluded_sequences", excluded)
        write_inventory(staging, "retained_sequences", retained)
        metadata_hashes = {}
        for name, rows in subset.items():
            path = staging / VERSION / (name + ".json")
            write_json(path, rows)
            metadata_hashes[name + ".json"] = digest(path)
        info_counts = {}
        for split, split_names in subset["split"].items():
            path = source_root / f"nuscenes_style_infos_{split}.pkl"
            if path.exists():
                split_tokens = {r["token"] for r in subset["sample"] if scene_names[r["scene_token"]] in split_names}
                infos = filtered_infos(path, samples, split_tokens)
                with (staging / path.name).open("xb") as stream:
                    pickle.dump(infos, stream, protocol=4)
                info_counts[split] = len(infos["infos"])
        if devkit_check:
            sdk = NuScenes(version=VERSION, dataroot=str(staging), verbose=False)
            if len(sdk.scene) != len(retained) or len(sdk.sample) != len(samples):
                raise ValueError("nuScenes SDK scene/sample counts differ")
            validation["nuscenes_devkit"] = "passed"
            del sdk
        else:
            validation["nuscenes_devkit"] = "not_run"
        del tables
        event("copy_start", files=len(files), bytes=required_bytes)
        copied = 0
        with (staging / "files.sha256").open("x") as checksums:
            for index, (relative, (entry, member, size)) in enumerate(files.items(), 1):
                with (entry.open(member) if isinstance(entry, zipfile.ZipFile) else entry.open("rb")) as stream:
                    value = copy_verified(stream, staging / safe_relative(relative), size)
                checksums.write(f"{value}  {relative}\n")
                copied += size
                if index % 2000 == 0 or index == len(files):
                    event("copy", files=index, total_files=len(files), bytes=copied, total_bytes=required_bytes)
        event("validate")
        for path in staging.rglob("*"):
            if path.is_symlink() or (path.is_file() and path.stat().st_nlink != 1):
                raise ValueError(f"Output is not physically independent: {path}")
        for name, expected in source.read_sha256.copy().items():
            source.read(Path(name).stem)
            if source.read_sha256[name] != expected:
                raise ValueError("Source metadata changed during export")
        summary = {"status": "complete", "schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
                   "source_dataset": str(source_root), "output_dataset": str(output),
                   "source_modified": False, "storage_mode": "independent_copies_no_links",
                   "selection": "exclude all strict-audit correction_candidate scenes; retain constant_pose and outside_bounds",
                   "excluded_count": len(excluded), "retained_count": len(retained), "sample_count": len(samples),
                   "retained_classifications": dict(Counter(r["classification"] for r in retained)),
                   "excluded_split_counts": dict(Counter(r["split"] for r in excluded)),
                   "audit_sha256": digest(audit_path), "source_metadata_sha256": source.read_sha256,
                   "output_metadata_sha256": metadata_hashes, "copied_files": len(files), "copied_bytes": copied,
                   "occ_variants": variants, "training_info_counts": info_counts,
                   "camera_photometric_valid": False, "camera_mode": "blank",
                   "validation": {**validation, "copied_files_sha256_readback": "passed", "source_zip_crc_on_read": "passed",
                                  "symlinks": 0, "hardlinked_files": 0},
                   "code_sha256": {"filter_virtual_dataset.py": digest(Path(__file__)),
                                   "generated_rgb_nuscenes.py": digest(Path(__file__).resolve().parents[1] / "occ_render/data_processing/generated_rgb_nuscenes.py")}}
        for name in ("export_summary.json", "virtual_nuscenes_meta.json"):
            original = source_root / name
            value = json.loads(original.read_text()) if original.exists() else {}
            for key in ("validation", "intermediate_cleanup_requested", "intermediate_cleanup_removed", "occ_link_modes"):
                value.pop(key, None)
            value.update(scene_count=len(retained), sample_count=len(samples),
                         sample_data_count=len(subset["sample_data"]), annotation_count=len(subset["sample_annotation"]),
                         occ_link_modes={"copy": len(samples) * len(variants)}, filtering_manifest="dataset_manifest.json")
            write_json(staging / name, value)
        write_json(staging / "dataset_manifest.json", summary)
        (staging / "README.md").write_text(
            "# Filtered Virtual nuScenes Dataset\n\n"
            f"Source: `{source_root}`. Source is unchanged.\n\n"
            f"Excluded {len(excluded)} strict-audit pose-variation candidates; retained {len(retained)} scenes and {len(samples)} samples. "
            "These are excluded pending correction/review, not certified erroneous stationary trajectories.\n\n"
            "All scenes retain their original tokens, poses, calibration, timestamps, OCC labels and dynamic annotations. "
            "The export filters every scene/frame/annotation/split/training index and copies only retained assets. "
            "There are no symlinks or hardlinks to the source.\n\n"
            "`gts/` is native 0.1 m OCC; `gts_0.2/`, when present, is the original secondary resolution. "
            "Camera images remain 1920x1080 compatibility blanks, not GT RGB or generated videos. "
            "This selection does not certify background stability or video quality.\n\n"
            "See `excluded_sequences.csv`, `retained_sequences.csv`, `files.sha256`, and `dataset_manifest.json`.\n",
            encoding="utf-8")
        if output.exists():
            raise FileExistsError(output)
        staging.rename(output)
        event("complete", output=str(output), retained=len(retained), excluded=len(excluded))
        return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--audit-report", required=True, type=Path)
    parser.add_argument("--expected-excluded", type=int, default=168)
    args = parser.parse_args()
    build(args.dataset_path, args.output_dir, args.audit_report, expected_excluded=args.expected_excluded)


if __name__ == "__main__":
    main()
