#!/usr/bin/env python3
"""Prepare portable dataset inventories and bounded tar shards; upload only on explicit request."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import tarfile
import tempfile
import time
import zipfile
from collections import Counter
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

CAMERAS = ("CAM_FRONT", "CAM_RIGHT", "CAM_BACK", "CAM_LEFT")
REQUIRED = ("v1.0-trainval", "samples", "gts", "gts_0.2")
OPTIONAL = ("conditions", "maps")
SIDECARS = ("virtual_nuscenes_meta.json", "gt_nuscenes_meta.json",
            "source_camera_calibrations.json", "excluded_sequences.csv", "retained_sequences.csv")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def safe_relative(value: str) -> str:
    p = PurePosixPath(value)
    if not value or p.is_absolute() or ".." in p.parts or "\\" in value or "\x00" in value:
        raise ValueError(f"Unsafe relative path: {value!r}")
    if p.as_posix() != value or value == ".":
        raise ValueError(f"Noncanonical relative path: {value!r}")
    return value


def local_file(root: Path, relative: str) -> Path:
    path = root / safe_relative(relative)
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Path leaves source root: {relative}")
    for part in (path, *path.parents):
        if part == root:
            break
        if part.is_symlink():
            raise ValueError(f"Symlink is not a portable dataset payload: {relative}")
    return path


def file_identity(path: Path) -> dict:
    s = path.stat()
    if not stat.S_ISREG(s.st_mode):
        raise ValueError(f"Not a regular file: {path}")
    return {"bytes": s.st_size, "mtime_ns": s.st_mtime_ns}


class Source:
    """Read unpacked components or their existing ZIP without extracting large archives."""

    def __init__(self, root: Path):
        self.root = root
        self.stack = ExitStack()
        self.zips: dict[str, zipfile.ZipFile] = {}

    def __enter__(self) -> Source:
        return self

    def __exit__(self, *args) -> None:
        self.stack.close()

    def archive(self, component: str) -> zipfile.ZipFile:
        if component not in self.zips:
            self.zips[component] = self.stack.enter_context(
                zipfile.ZipFile(local_file(self.root, component + ".zip")))
        return self.zips[component]

    def table(self, name: str):
        relative = "v1.0-trainval/" + name + ".json"
        if (self.root / "v1.0-trainval").is_dir():
            return json.loads(local_file(self.root, relative).read_text())
        return json.loads(self.archive("v1.0-trainval").read(relative))

    def records(self, component: str):
        directory = self.root / component
        if directory.is_symlink():
            raise ValueError(f"Linked component: {directory}")
        if directory.is_dir():
            def walk(base: Path):
                with os.scandir(base) as entries:
                    ordered = sorted(entries, key=lambda entry: entry.name)
                for entry in ordered:
                    if entry.is_symlink():
                        raise ValueError(f"Symlink is not a portable dataset payload: {entry.path}")
                    if entry.is_dir(follow_symlinks=False):
                        yield from walk(Path(entry.path))
                    else:
                        s = entry.stat(follow_symlinks=False)
                        if not stat.S_ISREG(s.st_mode):
                            raise ValueError(f"Not a regular payload: {entry.path}")
                        relative = Path(entry.path).relative_to(self.root).as_posix()
                        yield {"path": relative, "source": "file", "bytes": s.st_size, "mtime_ns": s.st_mtime_ns}
            yield from walk(directory)
        else:
            yield from self.zip_records(component)

    def zip_records(self, component: str, prefix: str = ""):
        z = self.archive(component)
        identity = file_identity(local_file(self.root, component + ".zip"))
        seen = set()
        for info in sorted(z.infolist(), key=lambda x: x.filename):
            if info.is_dir():
                continue
            member = safe_relative(info.filename)
            relative = safe_relative(prefix + member)
            mode = info.external_attr >> 16
            if (not relative.startswith(component + "/") or relative in seen
                    or stat.S_ISLNK(mode) or (stat.S_IFMT(mode) and not stat.S_ISREG(mode))):
                raise ValueError(f"Invalid/duplicate ZIP member: {relative}")
            seen.add(relative)
            yield {"path": relative, "member": member, "source": "zip", "archive": component + ".zip",
                   "archive_identity": identity, "bytes": info.file_size, "crc32": info.CRC}

    @contextmanager
    def open_record(self, record: dict):
        if record["source"] == "file":
            path = local_file(self.root, record["path"])
            expected = {k: record[k] for k in ("bytes", "mtime_ns")}
            if file_identity(path) != expected:
                raise ValueError(f"Source changed: {record['path']}")
            with path.open("rb") as stream:
                yield stream
            if file_identity(path) != expected:
                raise ValueError(f"Source changed during packing: {record['path']}")
        else:
            archive = local_file(self.root, record["archive"])
            if file_identity(archive) != record["archive_identity"]:
                raise ValueError(f"ZIP changed: {archive.name}")
            z = self.archive(record["archive"][:-4])
            info = z.getinfo(record.get("member", record["path"]))
            if (info.file_size, info.CRC) != (record["bytes"], record["crc32"]):
                raise ValueError(f"ZIP member changed: {record['path']}")
            with z.open(info) as stream:
                yield stream
            if file_identity(archive) != record["archive_identity"]:
                raise ValueError(f"ZIP changed during packing: {archive.name}")


def inspect_tables(source: Source, spec: dict) -> tuple[dict, set[str]]:
    scenes, samples, data = (source.table(k) for k in ("scene", "sample", "sample_data"))
    split = source.table("split")
    by_scene = {r["token"]: r for r in scenes}
    if len(by_scene) != len(scenes) or len({r["token"] for r in samples}) != len(samples):
        raise ValueError("Duplicate scene/sample tokens")
    if (len(scenes), len(samples)) != (spec["scenes"], spec["samples"]):
        raise ValueError("Unexpected scene/sample counts")
    split_names = [name for group in split.values() for name in group]
    if len(split_names) != len(set(split_names)) or set(split_names) != {s["name"] for s in scenes}:
        raise ValueError("Split does not partition the scenes")
    sensors = {r["token"]: r for r in source.table("sensor")}
    calibrations = {r["token"]: r for r in source.table("calibrated_sensor")}
    per_sample: dict[str, set] = {r["token"]: set() for r in samples}
    needed, counts, dimensions = set(), Counter(), Counter()
    for row in data:
        if not row["is_key_frame"]:
            raise ValueError("Unexpected non-keyframe record")
        channel = sensors[calibrations[row["calibrated_sensor_token"]]["sensor_token"]]["channel"]
        if channel in per_sample[row["sample_token"]]:
            raise ValueError("Duplicate camera/LiDAR sample_data")
        per_sample[row["sample_token"]].add(channel)
        counts[channel] += 1
        needed.add(safe_relative(row["filename"]))
        if channel in CAMERAS:
            dimensions[f"{row['width']}x{row['height']}"] += 1
    if any(channels != set(CAMERAS) | {"LIDAR_TOP"} for channels in per_sample.values()):
        raise ValueError("Four-camera plus LiDAR contract violated")
    if set(dimensions) != {f"{spec['size'][0]}x{spec['size'][1]}"}:
        raise ValueError("Unexpected camera dimensions")
    for row in samples:
        for component in ("gts", "gts_0.2"):
            needed.add(safe_relative(f"{component}/{by_scene[row['scene_token']]['name']}/{row['token']}/labels.npz"))
    for row in source.table("map"):
        if row.get("filename"):
            needed.add(safe_relative(row["filename"]))
    return {"scenes": len(scenes), "samples": len(samples), "sample_data": len(data),
            "camera_records": sum(dimensions.values()), "channels": dict(counts),
            "dimensions": dict(dimensions), "source_split_scenes": {k: len(v) for k, v in split.items()},
            "all_sample_data_keyframes": True}, needed


def tar_info(record: dict) -> tarfile.TarInfo:
    info = tarfile.TarInfo(safe_relative(record["path"]))
    info.size = record["bytes"]
    info.mode, info.mtime, info.uid, info.gid = 0o644, 0, 0, 0
    return info


def archive_size(body_bytes: int) -> int:
    return ((body_bytes + 1024 + 10239) // 10240) * 10240


def dataset_card(spec: dict, summary: dict) -> str:
    lineage = spec.get("parent") or "source version"
    return f"""# {spec['name']}

Private preparation for `xiaoyan/Exo2World/Dataset`. Redistribution license is not
confirmed; the repository's code license does not grant a dataset license.

| Property | Value |
| --- | --- |
| Sequences / time samples | {summary['scenes']} / {summary['samples']} |
| Camera records | {summary['camera_records']} (four views per time sample) |
| Camera resolution | {spec['size'][0]} x {spec['size'][1]} |
| RGB provenance | {spec['rgb']} |
| Parent dataset | {lineage} |
| Source split (scenes) | {json.dumps(summary['source_split_scenes'])} |
| OCC | `gts` 0.1 m; `gts_0.2` 0.2 m |

This is a custom four-camera, keyframe-only, 10 Hz nuScenes-style dataset, not
the official nuScenes benchmark. Camera order: FRONT, RIGHT, BACK, LEFT.
The source split is preserved, not replaced by a downstream experiment's
paired/frozen split or temporal-anchor filtering.

Placeholder camera records in the raw and clean Virtual versions are NOT real
RGB and must not be used as photometric supervision. The RGB version contains
label-conditioned synthetic images, not real observations; evaluate downstream
gains on held-out real GT. Cleaning removes 168 flagged stationary sequences;
it does not mean every retained trajectory is stationary.

For the 1280x704 versions, intrinsics already include cover resize to 1280x720
and an 8-pixel top/bottom crop. Do not apply that transform again.

## Contents

Independent tar shards restore `v1.0-trainval/`, `samples/`, `gts/`, `gts_0.2/`
and available `conditions/`, `maps/` and explicitly listed sidecars. Do not flatten
directories or rename tokens. ZIP and unpacked duplicates are not both included.
Legacy model-specific PKLs, logs, transient receipts, private packing plans and
model weights are excluded. Rebuild model-specific infos after extraction.
Original source files are unchanged.

Each tar shard must pass SHA-256 verification before extraction into an empty
dataset directory. Preserve the per-version manifests and all shards. A prepared
inventory is NOT an uploaded dataset; only a verified completion manifest can
indicate transfer completion. Existing devkit receipts are historical evidence,
not a fresh end-to-end verification of a downloaded release.
"""


def prepare(config: dict, source_parent: Path, output: Path, names: list[str] | None = None) -> dict:
    if config.get("required_visibility") != "private" or config.get("repo_type") != "dataset":
        raise ValueError("This release workflow requires a private dataset repository")
    if names and set(names) - {s["name"] for s in config["datasets"]}:
        raise ValueError("Unknown dataset selection")
    if output.resolve().is_relative_to(source_parent.resolve()):
        raise ValueError("Release output must be outside the dataset source tree")
    output.mkdir(parents=True, exist_ok=False)
    summaries = []
    for spec in config["datasets"]:
        if names and spec["name"] not in names:
            continue
        name = safe_relative(spec["name"])
        if "/" in name:
            raise ValueError("Dataset name must be a single directory name")
        source_root, target = source_parent / name, output / name
        target.mkdir()
        public = target / "public"
        public.mkdir()
        print(f"Inspecting {name}", flush=True)
        with Source(source_root) as source:
            summary, missing = inspect_tables(source, spec)
            referenced_files = frozenset(missing)
            shard, body, shard_files, shard_payload = 1, 0, 0, 0
            plans, components, seen = [], {}, set()
            with (target / "files.jsonl").open("x") as index:
                def add(record: dict) -> None:
                    nonlocal shard, body, shard_files, shard_payload
                    relative = safe_relative(record["path"])
                    if relative in seen:
                        raise ValueError(f"Duplicate payload: {relative}")
                    seen.add(relative)
                    missing.discard(relative)
                    size = len(tar_info(record).tobuf(format=tarfile.PAX_FORMAT)) + ((record["bytes"] + 511) // 512) * 512
                    if archive_size(size) > config["shard_bytes"]:
                        raise ValueError(f"Single file exceeds shard size: {relative}")
                    if body and archive_size(body + size) > config["shard_bytes"]:
                        plans.append({"shard": shard, "tar_bytes": archive_size(body),
                                      "files": shard_files, "payload_bytes": shard_payload})
                        shard, body, shard_files, shard_payload = shard + 1, 0, 0, 0
                    record["shard"] = shard
                    index.write(json.dumps(record, separators=(",", ":")) + "\n")
                    body, shard_files, shard_payload = body + size, shard_files + 1, shard_payload + record["bytes"]
                    component = relative.split("/")[0]
                    count = components.setdefault(component, {"files": 0, "bytes": 0})
                    count["files"] += 1
                    count["bytes"] += record["bytes"]
                for component in REQUIRED + OPTIONAL:
                    if component in OPTIONAL and not (source_root / component).exists():
                        continue
                    for record in source.records(component):
                        if component in ("samples", "maps") and record["path"] not in referenced_files:
                            continue
                        add(record)
                # Raw Virtual stores LiDAR in samples/LIDAR_TOP.zip with LIDAR_TOP/... members.
                nested_archives = {"/".join(path.split("/")[:2]) for path in missing
                                   if path.startswith("samples/") and len(path.split("/")) > 2}
                for component in sorted(nested_archives):
                    if (source_root / (component + ".zip")).is_file():
                        for record in source.zip_records(component, "samples/"):
                            if record["path"] in missing:
                                add(record)
                for name in SIDECARS:
                    path = source_root / name
                    if path.exists():
                        add({"path": name, "source": "file", **file_identity(local_file(source_root, name))})
                if missing:
                    raise ValueError(f"{len(missing)} referenced payloads absent; first: {sorted(missing)[:3]}")
                if shard_files:
                    plans.append({"shard": shard, "tar_bytes": archive_size(body),
                                  "files": shard_files, "payload_bytes": shard_payload})
        inventory_hash = digest(target / "files.jsonl")
        release = {"schema": "exo2world_dataset_release_v1", "status": "prepared_not_uploaded",
                   "dataset": spec["name"], "parent": spec.get("parent"), "rgb": spec["rgb"],
                   "summary": summary, "components": components, "shards": plans,
                   "inventory_sha256": inventory_hash, "license_status": config["license_status"],
                   "payload_bytes": sum(p["payload_bytes"] for p in plans),
                   "tar_bytes": sum(p["tar_bytes"] for p in plans),
                   "excluded": ["legacy infos PKLs", "logs", "temporary receipts", "duplicate ZIPs", "weights"]}
        write_json(public / "release.json", release)
        (public / "README.md").write_text(dataset_card(spec, summary))
        write_json(target / "private_plan.json", {"source_root": str(source_root.resolve()),
                   "repo_id": config["repo_id"], "revision": config["revision"],
                   "remote_prefix": safe_relative(config["remote_prefix"] + "/" + spec["name"]),
                   "required_visibility": "private", "inventory_sha256": inventory_hash})
        summaries.append({"dataset": spec["name"], **summary, "payload_bytes": release["payload_bytes"],
                          "tar_bytes": release["tar_bytes"], "shards": len(plans)})
        print(json.dumps(summaries[-1]), flush=True)
    result = {"status": "prepared_not_uploaded", "observed_at": datetime.now(timezone.utc).isoformat(),
              "repo_id": config["repo_id"], "remote_prefix": config["remote_prefix"],
              "required_visibility": "private", "datasets": summaries, "source_modified": False,
              "verification": "table counts, split partition, payload references, sizes; not full payload hashes"}
    write_json(output / "summary.json", result)
    return result


def load_plan(directory: Path) -> tuple[dict, dict]:
    plan, release = read_json(directory / "private_plan.json"), read_json(directory / "public/release.json")
    if digest(directory / "files.jsonl") != plan["inventory_sha256"]:
        raise ValueError("Inventory changed")
    if release["inventory_sha256"] != plan["inventory_sha256"]:
        raise ValueError("Release and private plan disagree")
    safe_relative(plan["remote_prefix"])
    return plan, release


def pack(directory: Path, shard: int, cache: Path) -> dict:
    plan, release = load_plan(directory)
    expected = next((s for s in release["shards"] if s["shard"] == shard), None)
    if expected is None:
        raise ValueError(f"Unknown shard {shard}")
    if cache.resolve().is_relative_to(Path(plan["source_root"]).resolve()):
        raise ValueError("Archive cache cannot be inside the source dataset")
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"part-{shard:06d}.tar"
    receipt = path.with_suffix(".tar.json")
    if path.exists():
        existing = read_json(receipt)
        if (existing["inventory_sha256"] != plan["inventory_sha256"]
                or digest(path) != existing["sha256"]):
            raise ValueError("Existing archive does not match this release; refusing overwrite")
        return existing
    if shutil.disk_usage(cache).free < expected["tar_bytes"] + 512 * 1024**2:
        raise ValueError("Insufficient free space for one shard plus 512 MiB safety margin")
    temporary = path.with_suffix(".tar.partial")
    count = 0
    with temporary.open("xb") as raw, Source(Path(plan["source_root"])) as source:
        with tarfile.open(fileobj=raw, mode="w|", format=tarfile.PAX_FORMAT) as archive:
            with (directory / "files.jsonl").open() as stream:
                for line in stream:
                    record = json.loads(line)
                    if record["shard"] != shard:
                        continue
                    with source.open_record(record) as payload:
                        archive.addfile(tar_info(record), payload)
                    count += 1
        raw.flush()
        os.fsync(raw.fileno())
    if count != expected["files"] or temporary.stat().st_size != expected["tar_bytes"]:
        raise ValueError("Packed file count/size differs from plan; partial archive retained")
    result = {"shard": shard, "file": path.name, "bytes": temporary.stat().st_size,
              "files": count, "sha256": digest(temporary), "inventory_sha256": plan["inventory_sha256"]}
    # Link publication refuses a destination created concurrently; never replace an existing archive.
    os.link(temporary, path)
    temporary.unlink()
    write_json(receipt, result)
    return result


def upload_shard(directory: Path, archive: Path, execute: bool, api=None) -> dict:
    plan, release = load_plan(directory)
    receipt = read_json(archive.with_suffix(".tar.json"))
    expected = next((s for s in release["shards"] if s["shard"] == receipt["shard"]), None)
    if (expected is None or receipt["inventory_sha256"] != plan["inventory_sha256"]
            or receipt["bytes"] != expected["tar_bytes"] or archive.name != receipt["file"]
            or archive.stat().st_size != receipt["bytes"] or digest(archive) != receipt["sha256"]):
        raise ValueError("Archive/receipt/plan mismatch")
    remote = safe_relative(plan["remote_prefix"] + "/archives/" + archive.name)
    result = {"repo_id": plan["repo_id"], "remote_path": remote, "sha256": receipt["sha256"],
              "status": "dry_run_no_upload"}
    if not execute:
        return result
    if api is None:
        from modelscope_hub import HubApi
        api = HubApi()
    require_private(api, plan)
    kwargs = {"repo_id": plan["repo_id"], "repo_type": "dataset", "revision": plan["revision"]}
    files = {f.path: f for f in api.list_repo_files(**kwargs)}
    current = files.get(remote)
    if current and (current.sha256 != receipt["sha256"] or current.size != receipt["bytes"]):
        raise ValueError("Destination exists with different or unavailable checksum; refusing overwrite")
    if not current:
        api.upload_file(**kwargs, path_or_fileobj=str(archive), path_in_repo=remote,
                        commit_message=f"Add {release['dataset']} shard {receipt['shard']}", disable_tqdm=True)
    current = next((f for f in api.list_repo_files(**kwargs) if f.path == remote), None)
    if current is None or (current.sha256, current.size) != (receipt["sha256"], receipt["bytes"]):
        raise ValueError("Upload not verified by remote size and SHA-256; retain local shard")
    result["status"] = "shard_upload_verified_not_dataset_complete"
    write_json(directory / f"upload-{receipt['shard']:06d}.json", {**result, **receipt})
    return result


def require_private(api, plan: dict) -> None:
    if plan.get("required_visibility") != "private":
        raise ValueError("Private-only upload policy missing from plan")
    repo = api.get_repo(plan["repo_id"], repo_type="dataset")
    visibility = repo.visibility
    # ModelScope Hub 0.5.1 returns Visibility.PRIVATE (integer 1), not the label in older examples.
    private = visibility == "private" or (
        isinstance(visibility, int) and not isinstance(visibility, bool) and visibility == 1)
    if not private or getattr(repo, "private", None) is False:
        raise ValueError("Repository is not confirmed private; no upload and no automatic visibility change")


def metadata_matches(api, kwargs: dict, path: str, local: Path) -> bool:
    expected, size = digest(local), local.stat().st_size
    delays = (0, 2, 5, 15, 30)
    for attempt, delay in enumerate(delays):
        if delay:
            time.sleep(delay)
        try:
            with tempfile.TemporaryDirectory() as cache:
                downloaded = Path(api.download_file(**kwargs, file_path=path, cache_dir=cache, force=True))
                return downloaded.stat().st_size == size and digest(downloaded) == expected
        except Exception as exc:
            # A committed file can briefly be unavailable on the download route. Retry reads only.
            if type(exc).__name__ != "NotExistError" or attempt == len(delays) - 1:
                raise
            print(json.dumps({"event": "metadata_readback_retry", "path": path,
                              "attempt": attempt + 1, "next_delay_seconds": delays[attempt + 1],
                              "error_type": type(exc).__name__}), flush=True)
    raise AssertionError("Unreachable metadata readback state")


def finalize(directory: Path, execute: bool, api=None) -> dict:
    plan, release = load_plan(directory)
    records = []
    for shard in release["shards"]:
        receipt = read_json(directory / f"upload-{shard['shard']:06d}.json")
        if (receipt.get("status") != "shard_upload_verified_not_dataset_complete"
                or receipt["inventory_sha256"] != plan["inventory_sha256"]
                or receipt["repo_id"] != plan["repo_id"] or receipt["bytes"] != shard["tar_bytes"]
                or receipt["shard"] != shard["shard"] or receipt["files"] != shard["files"]
                or receipt["file"] != f"part-{shard['shard']:06d}.tar"
                or receipt["remote_path"] != plan["remote_prefix"] + "/archives/" + receipt["file"]):
            raise ValueError("Missing or inconsistent verified shard receipts")
        records.append({k: receipt[k] for k in ("file", "bytes", "files", "sha256", "shard")})
    result = {"status": "complete", "dataset": release["dataset"],
              "inventory_sha256": plan["inventory_sha256"], "archives": records,
              "summary": release["summary"], "verification": "remote archive size and SHA-256"}
    if not execute:
        return {**result, "status": "dry_run_no_upload"}
    if api is None:
        from modelscope_hub import HubApi
        api = HubApi()
    require_private(api, plan)
    kwargs = {"repo_id": plan["repo_id"], "repo_type": "dataset", "revision": plan["revision"]}
    current = {f.path: f for f in api.list_repo_files(**kwargs)}
    for record in records:
        path = plan["remote_prefix"] + "/archives/" + record["file"]
        remote = current.get(path)
        if remote is None or (remote.size, remote.sha256) != (record["bytes"], record["sha256"]):
            raise ValueError(f"Remote archive not verified: {path}")
    public = directory / "public"
    write_json(public / "completion.json", result)
    # Publish the completion marker last. Never replace unrelated existing repository content.
    for name in ("README.md", "release.json", "completion.json"):
        local, path = public / name, plan["remote_prefix"] + "/" + name
        expected = digest(local)
        remote = current.get(path)
        if remote:
            if remote.size != local.stat().st_size:
                raise ValueError(f"Metadata conflict; refusing overwrite: {path}")
            if remote.sha256:
                if remote.sha256 != expected:
                    raise ValueError(f"Metadata conflict; refusing overwrite: {path}")
            else:
                if not metadata_matches(api, kwargs, path, local):
                    raise ValueError(f"Metadata conflict; refusing overwrite: {path}")
        else:
            api.upload_file(**kwargs, path_or_fileobj=str(local), path_in_repo=path,
                            commit_message=f"Add {release['dataset']} {name}")
        if not metadata_matches(api, kwargs, path, local):
            raise ValueError(f"Metadata readback mismatch: {path}")
    write_json(directory / "upload_complete.json", result)
    return result


def restore(package: Path, output: Path) -> dict:
    manifest = read_json(package / "completion.json")
    if manifest.get("status") != "complete" or not manifest.get("archives"):
        raise ValueError("Package has no complete archive manifest")
    output.mkdir(parents=True, exist_ok=False)
    count, seen = 0, set()
    for record in manifest["archives"]:
        name = safe_relative(record["file"])
        if "/" in name:
            raise ValueError("Archive name must be a basename")
        path = local_file(package, "archives/" + name)
        if path.stat().st_size != record["bytes"] or digest(path) != record["sha256"]:
            raise ValueError(f"Corrupted archive: {name}")
        shard_count = 0
        # Large reads avoid one shared-filesystem request per 10 KiB tar block.
        with tarfile.open(path, "r|", bufsize=8 * 1024 * 1024) as archive:
            for member in archive:
                relative = safe_relative(member.name)
                if not member.isfile() or relative in seen:
                    raise ValueError(f"Nonregular or duplicate archive entry: {relative}")
                target = local_file(output, relative)
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as dst, archive.extractfile(member) as src:
                    shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
                if target.stat().st_size != member.size:
                    raise ValueError(f"Truncated archive member: {relative}")
                seen.add(relative)
                count, shard_count = count + 1, shard_count + 1
        if shard_count != record["files"]:
            raise ValueError(f"Archive member count differs: {name}")
    return {"status": "restored", "files": count, "dataset": manifest["dataset"],
            "validation": "archive hashes, member counts, regular safe paths; run task-specific validation separately"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--config", type=Path, required=True)
    prep.add_argument("--source-parent", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--dataset", action="append")
    packing = commands.add_parser("pack")
    packing.add_argument("--dataset-dir", type=Path, required=True)
    packing.add_argument("--shard", type=int, required=True)
    packing.add_argument("--cache", type=Path, required=True)
    uploading = commands.add_parser("upload")
    uploading.add_argument("--dataset-dir", type=Path, required=True)
    uploading.add_argument("--archive", type=Path, required=True)
    uploading.add_argument("--execute", action="store_true")
    finishing = commands.add_parser("finalize")
    finishing.add_argument("--dataset-dir", type=Path, required=True)
    finishing.add_argument("--execute", action="store_true")
    restoring = commands.add_parser("restore")
    restoring.add_argument("--package", type=Path, required=True)
    restoring.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare(read_json(args.config), args.source_parent, args.output, args.dataset)
    elif args.command == "pack":
        result = pack(args.dataset_dir, args.shard, args.cache)
    elif args.command == "upload":
        result = upload_shard(args.dataset_dir, args.archive, args.execute)
    elif args.command == "finalize":
        result = finalize(args.dataset_dir, args.execute)
    else:
        result = restore(args.package, args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
