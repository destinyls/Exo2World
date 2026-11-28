#!/usr/bin/env python3
"""Prepare reproducible Virtual OCC/Box conditions using the production renderers."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import stat
import subprocess
import sys
import zipfile
from contextlib import ExitStack
from datetime import datetime, timezone
from importlib import metadata as package_metadata
from pathlib import Path, PurePosixPath

from select_virtual_ego_motion import trajectory_metrics

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "occ_render/data_processing"))
from nuscenes_api_index import DEFAULT_CAMERAS, TRAIN_EVAL_MODES  # noqa: E402

PROFILES = {"native": (1920, 1080), "training_1280": (1280, 704)}
META_NAME = "meta_single_frame_occ_box_prompt.json"
FRAMES, FPS = 81, 10
DEFAULT_PROMPT = (
    "A vehicle drives through a simulated urban road scene, synchronized front, "
    "right, rear, and left surround views, realistic road texture, stable ego motion, "
    "photorealistic video."
)


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def safe_relative(value: str) -> Path:
    path = PurePosixPath(value)
    if not value or "\\" in value or path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"Unsafe dataset path: {value!r}")
    return Path(*path.parts)


def contained_file(root: Path, relative: str) -> Path:
    path = root / safe_relative(relative)
    path.resolve().relative_to(root.resolve())
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty source file: {path}")
    return path


def write_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def package_versions() -> dict[str, str | None]:
    versions = {}
    for name in ("torch", "numpy", "opencv-python", "opencv-python-headless", "nuscenes-devkit",
                 "diff-gaussian-rasterization"):
        try:
            versions[name] = package_metadata.version(name)
        except package_metadata.PackageNotFoundError:
            versions[name] = None
    return versions


class VirtualSource:
    """Read an unpacked or archived export without extracting the full OCC dataset."""

    def __init__(self, root: Path, version: str = "v1.0-trainval") -> None:
        if safe_relative(version).parts != (version,):
            raise ValueError("Version must be one directory name")
        self.root, self.version = root.resolve(), version
        self.stack = ExitStack()
        self.metadata_zip: zipfile.ZipFile | None = None
        self.occ_zip: zipfile.ZipFile | None = None
        self.tables: dict[str, Path | zipfile.ZipInfo] = {}
        self.read_sha256: dict[str, str] = {}

    def __enter__(self) -> VirtualSource:
        try:
            directory = self.root / self.version
            if directory.is_dir():
                self.tables = {path.name: path for path in sorted(directory.glob("*.json"))}
            else:
                self.metadata_zip = self.stack.enter_context(zipfile.ZipFile(self.root / f"{self.version}.zip"))
                for member in self.metadata_zip.infolist():
                    relative = safe_relative(member.filename)
                    if stat.S_ISLNK(member.external_attr >> 16):
                        raise ValueError("Metadata archive contains a symlink")
                    if member.is_dir():
                        continue
                    if relative.suffix != ".json" or relative.parent not in (Path("."), Path(self.version)):
                        raise ValueError(f"Unexpected metadata archive member: {member.filename}")
                    if relative.name in self.tables:
                        raise ValueError(f"Duplicate metadata table: {relative.name}")
                    self.tables[relative.name] = member
            for name in ("scene", "sample", "sample_data", "ego_pose", "split"):
                if f"{name}.json" not in self.tables:
                    raise FileNotFoundError(f"Missing metadata table: {name}.json")
            return self
        except BaseException:
            self.stack.close()
            raise

    def __exit__(self, *exc: object) -> None:
        self.stack.close()

    def read(self, name: str) -> object:
        entry = self.tables[f"{name}.json"]
        if isinstance(entry, Path):
            payload = contained_file(self.root, f"{self.version}/{entry.name}").read_bytes()
        else:
            if self.metadata_zip is None:
                raise RuntimeError("Metadata archive is not open")
            payload = self.metadata_zip.read(entry)
        self.read_sha256[f"{name}.json"] = hashlib.sha256(payload).hexdigest()
        return json.loads(payload)

    def occ_entry(self, relative: str) -> Path | zipfile.ZipInfo:
        relative = safe_relative(relative).as_posix()
        if (self.root / relative).exists():
            return contained_file(self.root, relative)
        if self.occ_zip is None:
            self.occ_zip = self.stack.enter_context(zipfile.ZipFile(self.root / "gts.zip"))
        member = self.occ_zip.getinfo(relative)
        if member.file_size == 0 or stat.S_ISLNK(member.external_attr >> 16):
            raise ValueError(f"Empty or symlink OCC archive member: {relative}")
        return member

    def materialize(self, destination: Path, scenes: list[dict]) -> list[dict]:
        destination.mkdir(parents=True, exist_ok=False)
        records = []
        for name, entry in sorted(self.tables.items()):
            relative = f"{self.version}/{name}"
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(entry, Path):
                shutil.copyfile(contained_file(self.root, relative), target)
            else:
                if self.metadata_zip is None:
                    raise RuntimeError("Metadata archive is not open")
                with self.metadata_zip.open(entry) as stream, target.open("xb") as handle:
                    shutil.copyfileobj(stream, handle)
            checksum = digest(target)
            if name in self.read_sha256 and checksum != self.read_sha256[name]:
                raise ValueError(f"Source metadata changed after selection: {name}")
            records.append({"path": relative, "bytes": target.stat().st_size, "sha256": checksum})
        files = sorted({value for scene in scenes for value in scene["camera_files"]})
        for relative in files:
            target = destination / safe_relative(relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(contained_file(self.root, relative), target)
            records.append({"path": relative, "bytes": target.stat().st_size, "sha256": digest(target)})
        for scene in scenes:
            for token in scene["sample_tokens"]:
                relative = f"gts/{scene['scene_name']}/{token}/labels.npz"
                entry = self.occ_entry(relative)
                target = destination / safe_relative(relative)
                target.parent.mkdir(parents=True, exist_ok=True)
                if isinstance(entry, Path):
                    shutil.copyfile(entry, target)
                else:
                    if self.occ_zip is None:
                        raise RuntimeError("OCC archive is not open")
                    with self.occ_zip.open(entry) as stream, target.open("xb") as handle:
                        shutil.copyfileobj(stream, handle)
                records.append({"path": relative, "bytes": target.stat().st_size, "sha256": digest(target)})
        return records

    def describe_unpacked(self, scenes: list[dict]) -> list[dict]:
        if self.metadata_zip is not None:
            raise ValueError("read-only source access requires unpacked API tables")
        paths = {f"{self.version}/{name}" for name in self.tables}
        paths.update(path for scene in scenes for path in scene["camera_files"])
        paths.update(f"gts/{scene['scene_name']}/{token}/labels.npz"
                     for scene in scenes for token in scene["sample_tokens"])
        records = []
        for relative in sorted(paths):
            path = contained_file(self.root, relative)
            checksum = digest(path)
            if relative.startswith(f"{self.version}/"):
                expected = self.read_sha256.get(Path(relative).name)
                if expected is not None and checksum != expected:
                    raise ValueError("Source metadata changed after selection")
            records.append({"path": relative, "bytes": path.stat().st_size, "sha256": checksum})
        return records


def indexed(rows: object, name: str) -> dict[str, dict]:
    if not isinstance(rows, list):
        raise ValueError(f"Expected a list in {name}.json")
    result = {}
    for row in rows:
        token = str(row["token"])
        safe_relative(token)
        if not token or token in result:
            raise ValueError(f"Duplicate or empty token in {name}.json")
        result[token] = row
    return result


def select_scenes(source: VirtualSource, args: argparse.Namespace) -> list[dict]:
    split = source.read("split")
    if not isinstance(split, dict) or not all(isinstance(names, list) for names in split.values()):
        raise ValueError("Expected lists of scene names in split.json")
    memberships = {}
    for name, values in split.items():
        for value in values:
            if value in memberships:
                raise ValueError(f"Duplicate/overlapping split membership: {value}")
            memberships[value] = name
    keys = ("train", "val") if args.eval_mode in TRAIN_EVAL_MODES else (args.eval_mode,)
    if any(key not in split for key in keys):
        raise ValueError(f"Unknown eval mode: {args.eval_mode}")
    allowed = {name for key in keys for name in split[key]}
    all_scenes = indexed(source.read("scene"), "scene")
    ordered = sorted((scene for scene in all_scenes.values() if scene["name"] in allowed
                      and scene.get("first_sample_token")), key=lambda row: row["name"])
    by_name = {scene["name"]: (index, scene) for index, scene in enumerate(ordered)}
    if len(by_name) != len(ordered):
        raise ValueError("Duplicate scene names")
    if args.scene_names:
        if len(args.scene_names) != len(set(args.scene_names)):
            raise ValueError("Duplicate requested scene names")
        if set(args.scene_names) - set(by_name):
            raise ValueError("Requested scene is missing or outside the chosen split")
        selected = [by_name[name] for name in args.scene_names]
    else:
        selected = list(enumerate(ordered))[args.scene_start:args.scene_start + args.num_scenes]
        if len(selected) != args.num_scenes:
            raise ValueError("Requested scene range is outside the chosen split")
    samples = indexed(source.read("sample"), "sample")
    data = indexed(source.read("sample_data"), "sample_data")
    poses = indexed(source.read("ego_pose"), "ego_pose")
    result = []
    for index, scene in selected:
        if safe_relative(scene["name"]).parts != (scene["name"],):
            raise ValueError("Scene name must be one path component")
        frames, camera_files, seen = [], set(), set()
        token = scene["first_sample_token"]
        previous = ""
        while token:
            if token in seen:
                raise ValueError("Repeated sample token in scene chain")
            if safe_relative(token).parts != (token,):
                raise ValueError("Sample token must be one path component")
            seen.add(token)
            sample = samples[token]
            if sample["scene_token"] != scene["token"] or (sample.get("prev") or "") != previous:
                raise ValueError("Invalid scene membership or sample prev/next chain")
            lidar = data[sample["data"]["LIDAR_TOP"]]
            pose = poses[lidar["ego_pose_token"]]
            if (lidar["sample_token"] != token or lidar["timestamp"] != sample["timestamp"]
                    or pose["timestamp"] != sample["timestamp"]):
                raise ValueError("Unsynchronized LIDAR/ego pose timestamps")
            for camera in DEFAULT_CAMERAS:
                row = data[sample["data"][camera]]
                if (row["sample_token"] != token or row["ego_pose_token"] != pose["token"]
                        or row["timestamp"] != sample["timestamp"]):
                    raise ValueError("Unsynchronized camera ego pose or timestamp")
                if (row.get("width"), row.get("height")) != PROFILES["native"]:
                    raise ValueError("Source cameras must declare 1920x1080")
                relative = safe_relative(row["filename"]).as_posix()
                if not relative.startswith("samples/"):
                    raise ValueError("Camera filename must be inside samples/")
                contained_file(source.root, relative)
                camera_files.add(relative)
            source.occ_entry(f"gts/{scene['name']}/{token}/labels.npz")
            frames.append(dict(pose, sample_token=token, ego_pose_token=pose["token"]))
            previous, token = token, sample.get("next") or ""
        if len(frames) != FRAMES or scene.get("nbr_samples") != FRAMES or previous != scene["last_sample_token"]:
            raise ValueError("Expected a complete 81-frame scene")
        if any(b["timestamp"] - a["timestamp"] != 100000 for a, b in zip(frames, frames[1:])):
            raise ValueError("Expected exact 10 Hz source timestamps")
        result.append({"scene_name": scene["name"], "scene_token": scene["token"],
                       "source_split": memberships[scene["name"]], "renderer_scene_index": index,
                       "sample_tokens": [frame["sample_token"] for frame in frames],
                       "camera_files": sorted(camera_files), "ego_motion": trajectory_metrics(frames)})
    return result


def render_command(args: argparse.Namespace, scene: dict, output: Path, condition_dir: Path) -> list[str]:
    width, height = PROFILES[args.condition_profile]
    source_root = args.dataset_path.resolve() if args.source_access == "read-only" else output / "source_subset"
    return [sys.executable, str(args.render_source / "data_processing/prepare_condition_dataset.py"),
            "--mode", "single_frame", "--condition_profile", args.condition_profile,
            "--dataset_path", str(source_root), "--eval_mode", args.eval_mode,
            "--nuscenes_version", args.version, "--occ_base_path", str(source_root / "gts"),
            "--final_output_name", str(condition_dir), "--final_meta_name", META_NAME,
            "--scene_start", str(scene["renderer_scene_index"]), "--num_scenes", "1",
            "--width", str(width), "--height", str(height), "--fps", str(FPS), "--semantic_repeat", "1",
            "--camera_names", ",".join(DEFAULT_CAMERAS), "--ego_pose_channel", "LIDAR_TOP",
            "--prompt_mode", "empty", "--prompt_prefix", args.prompt,
            "--occ_frame", "ego", "--coarse_origin", "-64", "-64", "-6",
            "--coarse_res", "0.1", "0.1", "0.1", "--ignore_classes", "0,17,255",
            "--semantic_render_backend", "gaussian", "--gaussian_scale", "0.08",
            "--gaussian_opacity", "0.90", "--alpha_threshold", "0.15", "--max_points", "0",
            "--num_classes", "20", "--semantic_condition_color_order", "rgb",
            "--rasterizer_path", str(args.rasterizer_path), "--workers", "1"]


def inspect_video(path: Path, size: tuple[int, int]) -> dict:
    import cv2

    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(path)
    cap = cv2.VideoCapture(str(path))
    count = 0
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if (frame.shape[1], frame.shape[0]) != size:
                raise ValueError(f"Wrong video dimensions: {path}")
            count += 1
    finally:
        cap.release()
    if count != FRAMES or not math.isclose(fps, FPS, abs_tol=0.05):
        raise ValueError(f"Wrong decoded length/fps: {path}: {count}/{fps}")
    return {"path": path.name, "frames": count, "width": size[0], "height": size[1],
            "fps": fps, "bytes": path.stat().st_size, "sha256": digest(path)}


def validate_conditions(condition_dir: Path, scene: dict, profile: str, prompt: str) -> dict:
    metadata = condition_dir / META_NAME
    rows = json.loads(metadata.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or len(rows) != 1:
        raise ValueError("Expected one metadata row per selected scene")
    row = rows[0]
    if len(scene["sample_tokens"]) != FRAMES or len(set(scene["sample_tokens"])) != FRAMES:
        raise ValueError("Expected 81 unique ordered frame tokens")
    expected = {"scene_name": scene["scene_name"], "scene_token": scene["scene_token"],
                "frame_tokens": scene["sample_tokens"], "camera_names": list(DEFAULT_CAMERAS),
                "condition_profile": profile, "width": PROFILES[profile][0], "height": PROFILES[profile][1],
                "condition_rendering": "target_intrinsics_direct" if profile == "training_1280" else "native",
                "text": prompt}
    for key, value in expected.items():
        if row.get(key) != value:
            raise ValueError(f"Condition metadata mismatch: {key}")
    if profile == "training_1280":
        geometry = row.get("image_preprocess", {})
        for key, value in {"source_width": 1920, "source_height": 1080, "resize_width": 1280,
                           "resize_height": 720, "target_width": 1280, "target_height": 704,
                           "crop_left": 0, "crop_top": 8}.items():
            if geometry.get(key) != value:
                raise ValueError(f"Training-profile crop geometry mismatch: {key}")
    videos = []
    paths = set()
    for camera in DEFAULT_CAMERAS:
        for modality, prefix in (("occ", "control_file_path_"), ("box", "box_control_file_path_"), ("rgb", "file_path_")):
            relative = row[prefix + camera]
            if safe_relative(relative).parts != (relative,):
                raise ValueError("Condition video must be directly inside its condition directory")
            if relative in paths:
                raise ValueError("Condition modalities/cameras must reference distinct videos")
            paths.add(relative)
            record = inspect_video(contained_file(condition_dir, relative), PROFILES[profile])
            videos.append(dict(record, modality=modality, camera=camera,
                               role="api_compatibility_not_gt" if modality == "rgb" else "model_condition"))
    return {"scene_name": scene["scene_name"], "metadata_sha256": digest(metadata), "videos": videos}


def verify_run(output: Path) -> dict:
    manifest = json.loads((output / "condition_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1 or manifest.get("status") != "complete" or not manifest.get("scenes"):
        raise ValueError("Run has no complete condition manifest")
    for scene in manifest["scenes"]:
        directory = output / safe_relative(scene["condition_dir"])
        directory.resolve().relative_to(output.resolve())
        receipt = json.loads((directory.parent / "condition_receipt.json").read_text(encoding="utf-8"))
        actual = validate_conditions(directory, scene, manifest["condition_profile"], manifest["prompt"])
        if actual != receipt:
            raise ValueError(f"Condition receipt/hash mismatch: {scene['scene_name']}")
        row = json.loads((directory / META_NAME).read_text(encoding="utf-8"))[0]
        if row.get("gt_rgb_available") is not False or row.get("rgb_role") != "api_compatibility_not_gt":
            raise ValueError("Virtual RGB must not be represented as GT")
    return {"status": "complete", "scene_count": len(manifest["scenes"]),
            "condition_profile": manifest["condition_profile"], "frames_per_video": FRAMES}


def prepare(args: argparse.Namespace) -> dict:
    output = args.output_dir.resolve()
    if output == args.dataset_path.resolve() or args.dataset_path.resolve() in output.parents:
        raise ValueError("Condition output must be outside the read-only source dataset")
    if args.output_dir.exists() or args.output_dir.is_symlink():
        raise FileExistsError(f"Refusing to overwrite an existing run: {args.output_dir}")
    with VirtualSource(args.dataset_path, args.version) as source:
        if args.source_access == "read-only" and (source.metadata_zip is not None or not (source.root / "gts").is_dir()):
            raise ValueError("read-only source access requires unpacked API JSON and gts")
        scenes = select_scenes(source, args)
        for index, scene in enumerate(scenes):
            scene["condition_dir"] = f"scene{index:03d}/conditions"
            scene["command"] = render_command(args, scene, output, output / scene["condition_dir"])
        manifest = {"schema_version": 1, "status": "planned", "created_utc": datetime.now(timezone.utc).isoformat(),
                    "source_root": str(source.root), "source_version": args.version, "eval_mode": args.eval_mode,
                    "source_access": args.source_access,
                    "condition_profile": args.condition_profile, "condition_resolution": list(PROFILES[args.condition_profile]),
                    "source_camera_resolution": list(PROFILES["native"]), "prompt": args.prompt,
                    "camera_names": list(DEFAULT_CAMERAS), "frames_per_video": FRAMES, "fps": FPS,
                    "occ_geometry": {"origin": [-64, -64, -6], "resolution": [0.1, 0.1, 0.1],
                                     "frame": "ego", "axis_order": "xyz", "key": "semantics", "num_classes": 20},
                    "condition_style": {"semantic_backend": "gaussian", "gaussian_scale": 0.08,
                                        "gaussian_opacity": 0.90, "alpha_threshold": 0.15, "max_points": 0,
                                        "semantic_color_order": "rgb", "ignore_classes": [0, 17, 255],
                                        "box_source": "nuscenes", "box_render_mode": "analytic",
                                        "box_color_mode": "semantic_frontness_strong_light"},
                    "pose_processing": "unchanged; no smoothing, registration or static fusion",
                    "gt_rgb_available": False, "rgb_reference_used_for_generation": False,
                    "selection_metadata_sha256": dict(source.read_sha256),
                    "scenes": scenes}
        if args.dry_run:
            return manifest
        source_files = ["condition_contract.py", "condition_metadata.py", "prepare_condition_dataset.py",
                        "render_single_frame_occ_gaussian.py", "render_single_frame_box_gaussian.py",
                        "nuscenes_api_index.py", "driving_prompt_utils.py", "refine_occ005/exo2world_geometry.py",
                        "refine_occ005/instance_ellipsoid_renderer.py", "refine_occ005/instance_gaussian_utils.py",
                        "refine_occ005/project_scene_occ_snapshot_to_rgb_gaussian.py",
                        "refine_occ005/render_scene_occ_sequence_gaussian.py",
                        "refine_occ005/tools/project_raw_occ_to_rgb.py"]
        manifest["render_source_sha256"] = {
            name: digest(args.render_source / "data_processing" / name) for name in source_files}
        manifest["entrypoint_sha256"] = digest(Path(__file__))
        manifest["motion_metrics_sha256"] = digest(Path(__file__).with_name("select_virtual_ego_motion.py"))
        manifest["environment"] = {"python": sys.version, "platform": {
            "system": platform.system(), "release": platform.release(), "machine": platform.machine()},
                                   "packages": package_versions(),
                                   "visible_devices": {key: os.environ.get(key) for key in
                                                       ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "HCU_VISIBLE_DEVICES")}}
        output.mkdir(parents=True, exist_ok=False)
        manifest_path = output / "condition_manifest.json"
        manifest["status"] = "preparing"
        write_json(manifest_path, manifest)
        try:
            manifest["source_files"] = (source.describe_unpacked(scenes) if args.source_access == "read-only"
                                        else source.materialize(output / "source_subset", scenes))
            manifest["status"] = "rendering"
            write_json(manifest_path, manifest)
            for scene in scenes:
                directory = output / scene["condition_dir"]
                directory.parent.mkdir()
                with (directory.parent / "render.log").open("xb") as log:
                    subprocess.run(scene["command"], stdout=log, stderr=subprocess.STDOUT, check=True)
                metadata = directory / META_NAME
                rows = json.loads(metadata.read_text(encoding="utf-8"))
                for row in rows:
                    row.update(source_dataset_kind="virtual", gt_rgb_available=False,
                               rgb_role="api_compatibility_not_gt", rgb_reference_used_for_generation=False)
                write_json(metadata, rows)
                receipt = validate_conditions(directory, scene, args.condition_profile, args.prompt)
                write_json(directory.parent / "condition_receipt.json", receipt)
            if any(digest(args.render_source / "data_processing" / name) != checksum
                   for name, checksum in manifest["render_source_sha256"].items()):
                raise ValueError("Renderer source changed during preparation")
            if args.source_access == "read-only":
                for record in manifest["source_files"]:
                    if digest(contained_file(source.root, record["path"])) != record["sha256"]:
                        raise ValueError(f"Read-only source changed during rendering: {record['path']}")
            manifest["status"] = "complete"
            manifest["completed_utc"] = datetime.now(timezone.utc).isoformat()
            write_json(manifest_path, manifest)
            return {"status": "complete", "scene_count": len(scenes),
                    "condition_profile": args.condition_profile, "frames_per_video": FRAMES}
        except BaseException as error:
            manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
            write_json(manifest_path, manifest)
            raise


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path, help="Virtual export containing gts(.zip), samples and API tables(.zip).")
    parser.add_argument("--output-dir", type=Path, required=True, help="New, isolated run directory; existing results are never replaced.")
    parser.add_argument("--version", choices=("v1.0-trainval",), default="v1.0-trainval")
    parser.add_argument("--eval-mode", default="train", choices=("train", "trainval", "val", "test"))
    parser.add_argument("--scene-names", nargs="+", help="Exact scene names in the selected split; requested order is preserved.")
    parser.add_argument("--scene-start", type=int, default=0)
    parser.add_argument("--num-scenes", type=int, default=None, help="Number of sorted API scenes; defaults to one if no names are given.")
    parser.add_argument("--condition-profile", choices=tuple(PROFILES), default="training_1280",
                        help="training_1280 matches the historical checkpoint; native uses 1920x1080.")
    parser.add_argument("--source-access", choices=("copy", "read-only"), default="copy",
                        help="read-only uses an unpacked source in place without duplicating API/OCC payloads.")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--rasterizer-path", type=Path, default=REPO_ROOT / "occ_rasterizer")
    parser.add_argument("--render-source", type=Path, default=REPO_ROOT / "occ_render",
                        help="Production occ_render tree, optionally an immutable snapshot with the same contract.")
    parser.add_argument("--dry-run", action="store_true", help="Validate selected source records and print a plan without writing or using GPUs.")
    parser.add_argument("--validate-only", action="store_true", help="Decode all completed videos and compare saved receipts without rendering or writing.")
    args = parser.parse_args(argv)
    if args.validate_only:
        if args.dry_run:
            parser.error("--validate-only cannot be combined with --dry-run")
        return args
    if args.dataset_path is None:
        parser.error("--dataset-path is required for preparation")
    if not args.prompt.strip():
        parser.error("Prompt-On requires a non-empty --prompt")
    args.prompt = args.prompt.strip()
    if args.scene_start < 0 or (args.num_scenes is not None and args.num_scenes <= 0):
        parser.error("Scene range must be non-negative and non-empty")
    if args.scene_names and (args.num_scenes is not None or args.scene_start):
        parser.error("Choose --scene-names or --scene-start/--num-scenes, not both")
    args.num_scenes = args.num_scenes or 1
    args.render_source = args.render_source.resolve()
    args.rasterizer_path = args.rasterizer_path.resolve()
    return args


def main() -> None:
    args = parse_args()
    report = verify_run(args.output_dir.resolve()) if args.validate_only else prepare(args)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
