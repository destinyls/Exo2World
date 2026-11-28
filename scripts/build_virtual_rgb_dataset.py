#!/usr/bin/env python3
"""Resume a bounded Virtual OCC -> native RGB -> independent nuScenes build."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import signal
import shutil
import tempfile
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "occ_render/data_processing"))
from generated_rgb_nuscenes import (CAMERA_NAMES, ExportConfig, MetadataSource,
                                    export_generated_rgb_dataset, load_tables, validate_generated_rgb_dataset)
from native_rgb_frames import sha256, write_json
from virtual_rgb_payload import source_file
from prepare_virtual_conditions import META_NAME, verify_run

PROMPT = ("Photorealistic urban road scene seen from synchronized front, right, rear, and left vehicle "
          "cameras, realistic road textures and buildings, consistent lighting and stable geometry.")
PATH_KEYS = ("source_root", "output_root", "work_root", "python", "render_source", "rasterizer_path",
             "model_source", "deployment_entrypoint", "checkpoint", "base_model", "model_config")


def load_config(path: Path) -> dict:
    config = json.loads(path.read_text())
    for key in PATH_KEYS:
        value = Path(config[key])
        if not value.is_absolute():
            raise ValueError(f"Configuration path must be absolute: {key}")
        config[key] = str(value.resolve())
    config.setdefault("devices", ["0"])
    config.setdefault("prompt", PROMPT)
    config.setdefault("max_attempts", 2)
    if not config["prompt"].strip() or not 1 <= config["max_attempts"] <= 2:
        raise ValueError("Prompt must be enabled; at most two attempts per stage")
    devices = [str(value) for value in config["devices"]]
    if not devices or len(devices) != len(set(devices)) or any(not value.isdigit() for value in devices):
        raise ValueError("Devices must be unique numeric identifiers")
    config["devices"] = devices
    if config.get("reuse_conditions_from"):
        previous = Path(config["reuse_conditions_from"])
        if not previous.is_absolute():
            raise ValueError("Previous condition work root must be absolute")
        config["reuse_conditions_from"] = str(previous.resolve())
    roots = config.get("reuse_work_roots", [])
    if not isinstance(roots, list) or any(not isinstance(root, str) or not Path(root).is_absolute() for root in roots):
        raise ValueError("Reused work roots must be a list of absolute paths")
    if roots:
        config["reuse_work_roots"] = list(dict.fromkeys(str(Path(root).resolve()) for root in roots))
    source = Path(config["source_root"])
    for key in ("work_root", "output_root"):
        target = Path(config[key])
        if target == source or source in target.parents:
            raise ValueError("Generated artifacts must be outside the read-only source")
    return config


def reuse_work_roots(config: dict) -> list[Path]:
    roots = config.get("reuse_work_roots", []) + ([config["reuse_conditions_from"]] if config.get("reuse_conditions_from") else [])
    result = list(dict.fromkeys(Path(root) for root in roots))
    if Path(config["work_root"]) in result:
        raise ValueError("A run cannot reuse itself as a previous work root")
    return result


def catalog(tables: dict) -> list[dict]:
    samples = {row["token"]: row for row in tables["sample"]}
    data = {row["token"]: row for row in tables["sample_data"]}
    poses = {row["token"]: row for row in tables["ego_pose"]}
    sensors = {row["token"]: row for row in tables["sensor"]}
    calibration = {row["token"]: row for row in tables["calibrated_sensor"]}
    by_sample = {}
    for row in data.values():
        camera = sensors[calibration[row["calibrated_sensor_token"]]["sensor_token"]]["channel"]
        bucket = by_sample.setdefault(row["sample_token"], {})
        if camera in bucket:
            raise ValueError("Duplicate sample camera")
        bucket[camera] = row
    membership = {}
    for split, names in tables["split"].items():
        for name in names:
            if name in membership:
                raise ValueError("Overlapping splits")
            membership[name] = split
    result = []
    for scene in sorted(tables["scene"], key=lambda row: row["name"]):
        token, previous, tokens, trajectory = scene["first_sample_token"], "", [], []
        camera_tokens = {camera: [] for camera in CAMERA_NAMES}
        while token:
            if token in tokens:
                raise ValueError("Cyclic sample chain")
            row = samples[token]
            if row["scene_token"] != scene["token"] or row["prev"] != previous:
                raise ValueError("Invalid sample chain")
            if tokens and row["timestamp"] - samples[tokens[-1]]["timestamp"] != 100000:
                raise ValueError("Expected exact 10 Hz source")
            rows = by_sample[token]
            pose = poses[rows["LIDAR_TOP"]["ego_pose_token"]]
            for camera in CAMERA_NAMES:
                camera_row = rows[camera]
                if (camera_row["timestamp"] != row["timestamp"] or camera_row["ego_pose_token"] != pose["token"]
                        or (camera_row["width"], camera_row["height"]) != (1920, 1080)):
                    raise ValueError("Camera source geometry or timestamp mismatch")
                camera_tokens[camera].append(camera_row["token"])
            trajectory.append((pose["translation"], pose["rotation"]))
            tokens.append(token)
            previous, token = token, row["next"]
        if len(tokens) != 81 or scene["nbr_samples"] != 81 or previous != scene["last_sample_token"]:
            raise ValueError("Expected complete 81-frame scenes")
        result.append({"scene_token": scene["token"], "scene_name": scene["name"],
                       "split": membership[scene["name"]], "sample_tokens": tokens,
                       "sample_data_tokens": camera_tokens,
                       "rig": by_sample[tokens[0]]["CAM_FRONT"]["calibrated_sensor_token"],
                       "constant_pose": all(value == trajectory[0] for value in trajectory)})
    if len(membership) != len(result):
        raise ValueError("Source splits do not cover precisely the scenes")
    return result


def select_pilot(rows: list[dict]) -> list[dict]:
    selected, rigs = [], set()
    for split in ("train", "val", "test"):
        for stationary in (True, False):
            candidates = [row for row in rows if row["split"] == split and row["constant_pose"] == stationary]
            if not candidates:
                raise ValueError(f"Pilot needs a {'constant' if stationary else 'moving'} pose scene in {split}")
            choice = sorted(candidates, key=lambda row: (row["rig"] in rigs, row["scene_name"]))[0]
            selected.append(choice)
            rigs.add(choice["rig"])
    if len(rigs) < 2 and len({row["rig"] for row in rows}) >= 2:
        raise ValueError("Pilot selection does not cover both available camera rigs")
    return selected


def seal_inputs(config: dict) -> dict:
    source = Path(config["source_root"])
    paths = sorted((source / "v1.0-trainval").glob("*.json"))
    paths += [source / name for name in ("dataset_manifest.json", "files.sha256", "gts/occ_meta.json",
                                        "gts_0.2/occ_meta.json")]
    paths += [Path(config["deployment_entrypoint"]), Path(config["model_config"]),
              ROOT / "scripts/build_virtual_rgb_dataset.py", ROOT / "scripts/run_stage2_native_frames.py",
              ROOT / "scripts/prepare_virtual_conditions.py", ROOT / "occ_render/data_processing/native_rgb_frames.py"]
    paths += [ROOT / "occ_render/data_processing" / name for name in
              ("virtual_rgb_payload.py", "generated_rgb_nuscenes.py", "nuscenes_api_index.py", "refine_occ005/exo2world_geometry.py")]
    digests = {str(path): sha256(path) for path in paths}
    checkpoint_manifest = Path(config["checkpoint"]) / "SHA256SUMS.remote"
    digests[str(checkpoint_manifest)] = sha256(checkpoint_manifest)
    value = {"config": config, "files_sha256": digests,
             "inference": {"frames": 81, "width": 1280, "height": 704, "fps": 10, "seed": 43,
                           "steps": 50, "guidance_scale": 5, "shift": 5, "prompt_condition": True,
                           "occ_resolution_m": 0.1, "dtype": "bf16", "memory_mode": "model_cpu_offload"}}
    value["sha256"] = hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
    return value


def preflight(config: dict, inputs: dict | None = None) -> None:
    for previous in reuse_work_roots(config):
        previous_inputs = json.loads((previous / "inputs.json").read_text())
        prior = previous_inputs["config"]
        for path, expected in previous_inputs["files_sha256"].items():
            if path.startswith(config["source_root"] + "/") and inputs is not None:
                if inputs["files_sha256"].get(path) != expected:
                    raise ValueError("Previous source identity changed; Conditions cannot be reused")
        for key in ("source_root", "render_source", "rasterizer_path", "prompt", "model_source",
                    "checkpoint", "base_model", "model_config"):
            if prior[key] != config[key]:
                raise ValueError("Previous Conditions belong to a different source/rendering/prompt contract")
        old_scripts = {str(previous.parent / "code/scripts" / name).encode() for name in
                       ("build_virtual_rgb_dataset.py", "run_virtual_rgb_fleet.py")}
        for process in Path("/proc").glob("[0-9]*/cmdline"):
            try:
                command = process.read_bytes().split(b"\0")
            except (FileNotFoundError, PermissionError, ProcessLookupError):
                continue
            if old_scripts.intersection(command):
                raise RuntimeError("Previous coordinator is still active; refusing duplicate work")
        # Fleet workers and their children retain these locks even if the parent exits.
        for lock_path in sorted(set(previous.glob("node*.lock")) | set((previous / "locks").glob("worker*.lock"))
                                | {previous / "export.lock"}):
            if not lock_path.exists():
                continue
            with lock_path.open("r") as old_lock:
                try:
                    fcntl.flock(old_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as error:
                    raise RuntimeError(f"Previous fleet is still active; refusing reuse: {lock_path}") from error
        deadline = time.monotonic() + 2 * 3600
        with (previous / "coordinator.lock").open("a+") as old_lock:
            while True:
                try:
                    fcntl.flock(old_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise RuntimeError("Previous owned worker is still active; refusing overlapping work")
                    print("Waiting for retained previous worker to finish; no duplicate task submitted.", flush=True)
                    time.sleep(30)
                else:
                    fcntl.flock(old_lock.fileno(), fcntl.LOCK_UN)
                    break
    for key in ("python", "deployment_entrypoint", "model_config"):
        if not Path(config[key]).is_file():
            raise FileNotFoundError(config[key])
    checkpoint = Path(config["checkpoint"])
    if checkpoint.name != "checkpoint-12000":
        raise ValueError("This build is frozen to checkpoint-12000")
    for relative in ("transformer/config.json", "lora.safetensors", "SHA256SUMS.remote"):
        path = checkpoint / relative
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Incomplete checkpoint: {path}")
    for line in (checkpoint / "SHA256SUMS.remote").read_text().splitlines():
        expected, separator, relative = line.partition("  ")
        if not separator or len(expected) != 64 or Path(relative).is_absolute() or ".." in Path(relative).parts:
            raise ValueError("Invalid checkpoint checksum manifest")
        if sha256(checkpoint / relative) != expected:
            raise ValueError(f"Checkpoint checksum mismatch: {relative}")
    if not (checkpoint / "transformer/diffusion_pytorch_model.safetensors").is_file():
        if not list((checkpoint / "transformer").glob("*.safetensors")):
            raise ValueError("Checkpoint has no transformer weights")
    work = Path(config["work_root"])
    work.mkdir(parents=True, exist_ok=True)
    probe = work / f".write-probe-{os.getpid()}"
    try:
        with probe.open("xb") as handle:
            handle.write(b"\0" * (1024 * 1024))
            handle.flush()
            os.fsync(handle.fileno())
    finally:
        if probe.exists():
            probe.unlink()


def run_command(command: list[str], log: Path, environment: dict, lock_fd: int) -> None:
    descriptor, local_name = tempfile.mkstemp(prefix="virtual-rgb-worker-", suffix=".log")
    local_log = Path(local_name)
    write_json(log.with_suffix(".command.json"), {"argv": command, "local_log": str(local_log),
               "visible_device": environment.get("HIP_VISIBLE_DEVICES"), "started_at": time.time()})
    with os.fdopen(descriptor, "wb") as stream:
        process = subprocess.Popen(command, env=environment, stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True, pass_fds=(lock_fd,))
        try:
            deadline, next_sync = time.monotonic() + 3 * 3600, time.monotonic() + 300
            while process.poll() is None:
                if time.monotonic() >= deadline:
                    raise subprocess.TimeoutExpired(command, 3 * 3600)
                if time.monotonic() >= next_sync:
                    try:
                        shutil.copyfile(local_log, log)
                    except OSError:
                        pass
                    next_sync = time.monotonic() + 300
                time.sleep(1)
            returncode = process.returncode
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            raise RuntimeError(f"Stage timed out; owned process group stopped: {log}")
    try:
        shutil.copyfile(local_log, log)
    except OSError:
        pass  # Keep node-local evidence; shared log I/O must not invalidate generated frames.
    else:
        local_log.unlink()
    if returncode:
        raise RuntimeError(f"Stage exited {returncode}; see {log}")


def stage_environment(config: dict, device: str) -> dict:
    env = dict(os.environ, EXO2WORLD_SOURCE_ROOT=config["model_source"],
               HIP_VISIBLE_DEVICES=device, CUDA_VISIBLE_DEVICES=device, HCU_VISIBLE_DEVICES=device,
               PYTHONFAULTHANDLER="1", DISABLE_PROMPT_CONDITION="0")
    env["PYTHONPATH"] = str(Path(config["rasterizer_path"]) / "diff-gaussian-rasterization") + os.pathsep + env.get("PYTHONPATH", "")
    return env


def build_condition(config: dict, scene: dict, device: str, lock_fd: int) -> Path:
    """Render or reuse only Conditions; never load the diffusion model."""
    root = Path(config["work_root"]) / "scenes" / scene["scene_token"]
    root.mkdir(parents=True, exist_ok=True)
    env = stage_environment(config, device)
    condition_pointer = root / "condition_completed.json"
    reused_verified = False
    for previous_root in reuse_work_roots(config):
        if condition_pointer.exists():
            break
        previous = previous_root / "scenes" / scene["scene_token"]
        previous_pointer = previous / "condition_completed.json"
        candidates = ([Path(json.loads(previous_pointer.read_text())["path"])] if previous_pointer.is_file() else [])
        candidates += sorted(path for path in previous.glob("condition_attempt*") if path.is_dir())
        for candidate in dict.fromkeys(candidates):
            manifest = candidate / "condition_manifest.json"
            # Preflight excludes active old workers; unfinished manifests are abandoned attempts.
            if not manifest.is_file() or json.loads(manifest.read_text()).get("status") != "complete":
                continue
            try:
                verify_run(candidate)
            except (ValueError, KeyError, FileNotFoundError):
                continue
            contract = json.loads(manifest.read_text())
            if (contract["source_root"] != config["source_root"] or contract["prompt"] != config["prompt"]
                    or contract["condition_profile"] != "training_1280"
                    or contract["scenes"][0]["sample_tokens"] != scene["sample_tokens"]):
                raise ValueError("Reused Condition contract mismatch")
            for record in contract["source_files"]:
                if sha256(source_file(Path(config["source_root"]), record["path"])) != record["sha256"]:
                    raise ValueError("Reused Condition source bytes changed")
            write_json(condition_pointer, {"path": str(candidate), "reused_from": str(previous_root)})
            reused_verified = True
            break
    if condition_pointer.exists():
        condition_run = Path(json.loads(condition_pointer.read_text())["path"])
        if not reused_verified:
            verify_run(condition_run)
    else:
        for attempt in range(1, config["max_attempts"] + 1):
            condition_run = root / f"condition_attempt{attempt}"
            if condition_run.exists():
                try:
                    verify_run(condition_run)
                except (ValueError, KeyError, FileNotFoundError):
                    continue
            else:
                command = [config["python"], str(ROOT / "scripts/prepare_virtual_conditions.py"),
                           "--dataset-path", config["source_root"], "--output-dir", str(condition_run),
                           "--eval-mode", scene["split"], "--scene-names", scene["scene_name"],
                           "--source-access", "read-only", "--condition-profile", "training_1280",
                           "--prompt", config["prompt"], "--render-source", config["render_source"],
                           "--rasterizer-path", config["rasterizer_path"]]
                try:
                    run_command(command, root / f"condition_attempt{attempt}.log", env, lock_fd)
                    verify_run(condition_run)
                except Exception as error:
                    write_json(root / f"condition_attempt{attempt}.failed.json", {"error": str(error)})
                    continue
            write_json(condition_pointer, {"path": str(condition_run)})
            break
        else:
            raise RuntimeError(f"Condition attempts exhausted: {scene['scene_name']}")
    return verified_condition(config, scene, verify_files=False)


def verified_condition(config: dict, scene: dict, *, verify_files: bool = True) -> Path:
    pointer = Path(config["work_root"]) / "scenes" / scene["scene_token"] / "condition_completed.json"
    if not pointer.is_file():
        raise ValueError(f"Condition has not completed: {scene['scene_token']}")
    run = Path(json.loads(pointer.read_text())["path"])
    manifest = json.loads((run / "condition_manifest.json").read_text())
    if (manifest.get("status") != "complete" or manifest.get("source_root") != config["source_root"]
            or manifest.get("prompt") != config["prompt"] or manifest.get("condition_profile") != "training_1280"
            or manifest.get("condition_resolution") != [1280, 704]
            or manifest.get("camera_names") != list(CAMERA_NAMES) or manifest.get("fps") != 10
            or manifest.get("frames_per_video") != 81
            or manifest.get("occ_geometry", {}).get("resolution") != [0.1, 0.1, 0.1]
            or len(manifest.get("scenes", [])) != 1):
        raise ValueError("Condition does not match the frozen source/geometry/prompt contract")
    row = manifest["scenes"][0]
    if (row["scene_token"] != scene["scene_token"] or row["scene_name"] != scene["scene_name"]
            or row["sample_tokens"] != scene["sample_tokens"] or row["condition_dir"] != "scene000/conditions"):
        raise ValueError("Condition scene or ordered frame mapping mismatch")
    if verify_files:
        verify_run(run)
    return run / row["condition_dir"]


def condition_signature(config: dict, scene: dict, *, verify_files: bool = True) -> dict:
    directory = verified_condition(config, scene, verify_files=verify_files)
    pointer = Path(config["work_root"]) / "scenes" / scene["scene_token"] / "condition_completed.json"
    return {"scene_token": scene["scene_token"], "condition_dir": str(directory),
            "pointer_sha256": sha256(pointer), "manifest_sha256": sha256(directory.parent.parent / "condition_manifest.json"),
            "receipt_sha256": sha256(directory.parent / "condition_receipt.json"),
            "metadata_sha256": sha256(directory / META_NAME)}


def generate_scene(config: dict, scene: dict, device: str, lock_fd: int) -> dict:
    """Use already verified Conditions; missing Conditions are not rendered here."""
    root = Path(config["work_root"]) / "scenes" / scene["scene_token"]
    condition_dir = verified_condition(config, scene)
    env = stage_environment(config, device)
    complete = root / "generation_completed.json"
    if complete.exists():
        entry = json.loads(complete.read_text())
        verify_generation_contract(config, scene, entry)
        verify_native(entry)
        return entry
    for previous_root in reuse_work_roots(config):
        previous = previous_root / "scenes" / scene["scene_token"]
        previous_complete = previous / "generation_completed.json"
        if previous_complete.is_file():
            entry = json.loads(previous_complete.read_text())
            verify_generation_contract(config, scene, entry)
            return save_generation_entry(config, scene, condition_dir, entry, entry["videos"], str(previous_root))
        for candidate in sorted(previous.glob("generation_attempt*")):
            receipt = candidate / "frames/generation_receipt.json"
            command_file = candidate / "inference.command.json"
            if not receipt.is_file() or not command_file.is_file():
                continue
            argv = json.loads(command_file.read_text())["argv"]
            for flag, value in (("--video_length", "81"), ("--num_inference_steps", "50"), ("--seed", "43"),
                                ("--guidance_scale", "5"), ("--shift", "5"), ("--width", "1280"), ("--height", "704")):
                if flag not in argv or argv[argv.index(flag) + 1] != value:
                    raise ValueError("Previous native RGB inference parameters disagree")
            entry = json.loads(receipt.read_text())
            if entry["frame_tokens"] != scene["sample_tokens"] or entry["sample_data_tokens"] != scene["sample_data_tokens"]:
                raise ValueError("Previous native RGB frame mapping disagrees")
            verify_native(entry)
            videos = {camera: str(candidate / "output/sample_000000" / f"{camera}.mp4") for camera in CAMERA_NAMES}
            return save_generation_entry(config, scene, condition_dir, entry, videos, str(previous_root))
    mapping = dict(scene, camera_names=list(CAMERA_NAMES), width=1280, height=704, fps=10)
    write_json(root / "frame_map.json", mapping)
    for attempt in range(1, config["max_attempts"] + 1):
        attempt_root = root / f"generation_attempt{attempt}"
        receipt = attempt_root / "frames/generation_receipt.json"
        if attempt_root.exists() and not receipt.exists():
            continue
        if not receipt.exists():
            attempt_root.mkdir()
            output = attempt_root / "output"
            command = [config["python"], str(ROOT / "scripts/run_stage2_native_frames.py"),
                       "--deployment-entrypoint", config["deployment_entrypoint"],
                       "--frame-map", str(root / "frame_map.json"), "--frames-output", str(attempt_root / "frames"),
                       "--video-output", str(output), "--",
                       "--transformer_path", config["checkpoint"], "--base_model_path", config["base_model"],
                       "--config_path", config["model_config"], "--condition_dir", str(condition_dir),
                       "--box_condition_dir", str(condition_dir), "--meta_path", str(condition_dir / META_NAME),
                       "--sample_idx", "0", "--condition_prefix", "SEMANTIC",
                       "--box_condition_prefix", "BOX_GAUSSIAN_NUSC_FRONTNESS", "--num_camera_views", "4",
                       "--camera_names", ",".join(CAMERA_NAMES), "--video_length", "81", "--height", "704",
                       "--width", "1280", "--fps", "10", "--num_inference_steps", "50", "--guidance_scale", "5",
                       "--shift", "5", "--seed", "43", "--dtype", "bf16", "--gpu_memory_mode", "model_cpu_offload",
                       "--lora_path", "auto", "--require_non_empty_prompt", "--allow_non_native_condition_input",
                       "--skip_gt_compare", "--save_path", str(output)]
            try:
                run_command(command, attempt_root / "inference.log", env, lock_fd)
            except Exception as error:
                write_json(attempt_root / "FAILED.json", {"error": str(error)})
                continue
        entry = json.loads(receipt.read_text())
        videos = {camera: str(attempt_root / "output/sample_000000" / f"{camera}.mp4") for camera in CAMERA_NAMES}
        return save_generation_entry(config, scene, condition_dir, entry, videos)
    raise RuntimeError(f"Generation attempts exhausted: {scene['scene_name']}")


def build_scene(config: dict, scene: dict, device: str, lock_fd: int) -> dict:
    """Keep the bounded pilot entrypoint; full fleets use separate stage calls."""
    build_condition(config, scene, device, lock_fd)
    return generate_scene(config, scene, device, lock_fd)


def verify_generation_contract(config: dict, scene: dict, entry: dict) -> None:
    expected = {"scene_token": scene["scene_token"], "frame_tokens": scene["sample_tokens"],
                "sample_data_tokens": scene["sample_data_tokens"], "checkpoint": config["checkpoint"],
                "prompt": config["prompt"], "seed": 43, "num_inference_steps": 50,
                "guidance_scale": 5, "shift": 5, "prompt_condition": "on"}
    if any(entry.get(key) != value for key, value in expected.items()):
        raise ValueError("Generated receipt does not match the frozen scene/model/prompt contract")


def save_generation_entry(config: dict, scene: dict, condition_dir: Path, entry: dict,
                          videos: dict, reused_from: str | None = None) -> dict:
    entry.update(condition_dir=str(condition_dir), checkpoint=config["checkpoint"], prompt=config["prompt"],
                 seed=43, num_inference_steps=50, guidance_scale=5, shift=5, prompt_condition="on", videos=videos)
    condition_receipt = json.loads((condition_dir.parent / "condition_receipt.json").read_text())
    entry["condition_files"] = [{"path": row["path"], "sha256": row["sha256"]} for row in condition_receipt["videos"]]
    entry["condition_files"].append({"path": META_NAME, "sha256": sha256(condition_dir / META_NAME)})
    if reused_from is not None:
        entry["reused_from"] = reused_from
    verify_generation_contract(config, scene, entry)
    verify_native(entry)
    write_json(Path(config["work_root"]) / "scenes" / scene["scene_token"] / "generation_completed.json", entry)
    return entry


def verify_native(entry: dict) -> None:
    if len(entry["frame_tokens"]) != 81:
        raise ValueError("Incomplete generated scene")
    for camera in CAMERA_NAMES:
        if len(entry["frames"][camera]) != 81 or len(entry["frames_sha256"][camera]) != 81:
            raise ValueError("Incomplete camera frames")
        for path, expected in zip(entry["frames"][camera], entry["frames_sha256"][camera], strict=True):
            if sha256(Path(path)) != expected:
                raise ValueError("Generated RGB checksum mismatch")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "pilot", "full", "status"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--accept-pilot", action="store_true", help="Explicit visual acceptance gate for full generation")
    args = parser.parse_args()
    config = load_config(args.config)
    work = Path(config["work_root"])
    if args.action == "status":
        print((work / "status.json").read_text())
        return
    tables = load_tables(MetadataSource(Path(config["source_root"]), "v1.0-trainval"))
    rows = catalog(tables)
    pilot = select_pilot(rows)
    inputs = seal_inputs(config)
    plan = {"source_scene_count": len(rows), "source_sample_count": len(rows) * 81,
            "pilot": pilot, "inputs": inputs}
    if args.action == "plan":
        print(json.dumps(plan, indent=2))
        return
    preflight(config, inputs)
    with (work / "coordinator.lock").open("a+") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("A coordinator or inherited worker already owns this run") from error
        sealed = work / "inputs.json"
        if sealed.exists() and json.loads(sealed.read_text()) != inputs:
            raise ValueError("Input/configuration changed; use a new isolated work directory")
        write_json(sealed, inputs)
        write_json(work / "plan.json", plan)
        output = work / "pilot_rgb" if args.action == "pilot" else Path(config["output_root"])
        if args.action == "full":
            if not args.accept_pilot or not (work / "pilot_rgb/validation_receipt.json").exists():
                raise ValueError("Full generation requires a validated pilot and explicit --accept-pilot")
            validate_generated_rgb_dataset(work / "pilot_rgb")
            write_json(work / "pilot_acceptance.json", {"input_sha256": inputs["sha256"], "accepted_at": time.time()})
        selected = pilot if args.action == "pilot" else rows
        status = {"action": args.action, "status": "running", "target_scenes": len(selected),
                  "complete_scenes": [], "failed_scenes": {}, "output": str(output), "started_at": time.time()}
        write_json(work / "status.json", status)
        entries = []
        if args.action == "pilot":
            try:
                entries.append(build_scene(config, selected[0], config["devices"][0], lock.fileno()))
            except Exception as error:
                status.update(status="failed", failed_scenes={selected[0]["scene_name"]: str(error)})
                write_json(work / "status.json", status)
                raise
            status["complete_scenes"] = [selected[0]["scene_name"]]
            write_json(work / "status.json", status)
            selected = selected[1:]
        # One device owns each shard; the inherited lock prevents duplicate children after a coordinator crash.
        def shard(index: int) -> list[dict]:
            results = []
            for scene in selected[index::len(config["devices"])]:
                results.append(build_scene(config, scene, config["devices"][index], lock.fileno()))
                write_json(work / f"worker{index}.json", {"completed": [row["scene_name"] for row in results],
                                                       "updated_at": time.time()})
            return results
        with ThreadPoolExecutor(max_workers=len(config["devices"])) as pool:
            futures = {pool.submit(shard, index): index for index in range(len(config["devices"]))}
            for future in as_completed(futures):
                try:
                    entries.extend(future.result())
                except Exception as error:
                    status["failed_scenes"][f"worker{futures[future]}"] = str(error)
                status["complete_scenes"] = [entry["scene_name"] for entry in entries]
                write_json(work / "status.json", status)
        if status["failed_scenes"]:
            status["status"] = "failed"
            write_json(work / "status.json", status)
            raise RuntimeError("A worker failed; partial artifacts retained, see status.json")
        manifest = work / f"{args.action}_generation_manifest.jsonl"
        manifest.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in sorted(entries, key=lambda row: row["scene_name"])))
        if not output.exists():
            export_generated_rgb_dataset(ExportConfig(source_root=Path(config["source_root"]), manifest_path=manifest,
                                                      output_root=output, copy_occ_data=True, rebuild_infos=True, resume=True))
        receipt = validate_generated_rgb_dataset(output)
        if receipt["scene_count"] != status["target_scenes"]:
            raise ValueError("Published scene coverage does not match selected run")
        status.update(status="complete", validation=receipt, finished_at=time.time())
        write_json(work / "status.json", status)
        print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
