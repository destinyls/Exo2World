"""Offline, one-directory OCC2Video inference using a verified frozen runtime."""

import argparse
import importlib.metadata
import json
import logging
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from bundle_utils import digest, verify, write_json

LOG = logging.getLogger(__name__)


def command(root: Path, conditions: Path, metadata: Path, output: Path, defaults: dict,
            sample_idx: int) -> list[str]:
    argv = [sys.executable, "-u", str(root / "checked_entrypoint.py"),
            "--transformer_path", str(root), "--base_model_path", str(root),
            "--config_path", str(root / "model.yaml"), "--lora_path", str(root / "lora.safetensors"),
            "--condition_dir", str(conditions), "--box_condition_dir", str(conditions),
            "--meta_path", str(metadata), "--sample_idx", str(sample_idx),
            "--camera_names", ",".join(defaults["camera_names"]), "--num_camera_views", "4",
            "--require_non_empty_prompt", "--allow_non_native_condition_input", "--skip_gt_compare",
            "--save_path", str(output / "videos")]
    for key in ("video_length", "height", "width", "fps", "num_inference_steps", "guidance_scale",
                "shift", "seed", "dtype", "gpu_memory_mode"):
        argv += ["--" + key, str(defaults[key])]
    return argv


def validate_videos(output: Path, defaults: dict, sample_idx: int) -> list[dict]:
    import av
    import numpy as np

    records = []
    for camera in defaults["camera_names"]:
        path = output / "videos" / f"sample_{sample_idx:06d}" / f"{camera}.mp4"
        frames, deviations = 0, []
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            width, height, fps = stream.width, stream.height, float(stream.average_rate)
            if (width, height, fps) != (
                    defaults["width"], defaults["height"], defaults["fps"]):
                raise ValueError(f"Video dimensions/FPS differ: {path}")
            for frame in container.decode(video=0):
                pixels = frame.to_ndarray(format="rgb24")
                deviations.append(float(np.std(pixels)))
                frames += 1
        if frames != defaults["video_length"] or min(deviations, default=0) <= 1:
            raise ValueError(f"Missing or blank frames: {path}")
        records.append({"path": path.name, "sha256": digest(path), "bytes": path.stat().st_size,
                        "frames": frames, "width": width, "height": height,
                        "fps": defaults["fps"]})
    return records


def run(args: argparse.Namespace) -> None:
    root = args.model_path.resolve()
    manifest = verify(root)
    LOG.info("Bundle SHA-256 verification passed: %d files", len(manifest["files"]))
    if args.check_only:
        return
    if args.output is None:
        raise ValueError("--output is required for inference")
    output = args.output.resolve()
    if output.is_relative_to(root):
        raise ValueError("Output must be outside the read-only model bundle")
    output.mkdir(parents=True, exist_ok=False)
    try:
        defaults = json.loads((root / "inference_defaults.json").read_text())
        conditions = (args.condition_dir or root / "example/conditions").resolve()
        metadata = (args.meta_path or conditions / "meta_single_frame_occ_box_prompt.json").resolve()
        row = json.loads(metadata.read_text())[args.sample_idx]
        if row["camera_names"] != defaults["camera_names"] or not row["text"].strip():
            raise ValueError("Metadata camera order or Prompt does not match the bundle contract")
        argv = command(root, conditions, metadata, output, defaults, args.sample_idx)
        env = os.environ.copy()
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                   HF_HOME=str(output / "cache/huggingface"), TORCH_HOME=str(output / "cache/torch"),
                   TRITON_CACHE_DIR=str(output / "cache/triton"), XDG_CACHE_HOME=str(output / "cache"),
                   PYTHONPATH=str(root / "runtime/occ_render"), PYTHONDONTWRITEBYTECODE="1",
                   PYTHONUNBUFFERED="1", EXO2WORLD_OUTPUT=str(output))
        started = time.time()
        write_json(output / "run.json", {
            "argv": argv, "defaults": defaults, "scene_token": row["scene_token"],
            "metadata_sha256": digest(metadata), "bundle_manifest_sha256": digest(root / "manifest.json"),
            "offline": True, "started_unix": started,
            "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()
                         if d.metadata["Name"]},
        })
        write_json(output / "status.json", {"status": "running", "phase": "inference", "started_unix": started})
        with (output / "inference.log").open("xb") as log:
            result = subprocess.run(argv, env=env, cwd=root, stdout=log, stderr=subprocess.STDOUT, check=False)
        write_json(output / "exit.json", {"returncode": result.returncode, "finished_unix": time.time()})
        if result.returncode:
            raise RuntimeError(f"Inference failed ({result.returncode}); see inference.log")
        log_text = (output / "inference.log").read_text(errors="replace")
        for key in ("missing", "unexpected"):
            counts = re.findall(r"### " + key + r" keys:\s*(\d+)", log_text)
            if not counts or any(int(x) for x in counts):
                raise RuntimeError(f"Transformer {key} keys were not verified as zero")
        if "50/50" not in log_text:
            raise RuntimeError("Full denoising completion is absent from the log")
        records = validate_videos(output, defaults, args.sample_idx)
        reference = json.loads((root / "example/reference_outputs.json").read_text())["outputs"]
        is_example = (conditions == root / "example/conditions"
                      and metadata == conditions / "meta_single_frame_occ_box_prompt.json" and args.sample_idx == 0)
        equal = {x["path"]: x["sha256"] for x in records} == {x["path"]: x["sha256"] for x in reference}
        write_json(output / "validation.json", {
            "status": "complete", "outputs": records, "denoising_steps": 50,
            "reference_applicable": is_example, "reference_bytes_identical": equal if is_example else None,
            "elapsed_seconds": time.time() - started,
            "scope": "offline inference and video decoding; not a quality benchmark or training validation",
        })
        write_json(output / "status.json", {"status": "complete", "finished_unix": time.time()})
        LOG.info("Inference complete: %s", output)
    except Exception as exc:
        write_json(output / "status.json", {"status": "failed", "error": str(exc), "finished_unix": time.time()})
        raise


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_path", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--condition_dir", type=Path)
    parser.add_argument("--meta_path", type=Path)
    parser.add_argument("--sample_idx", type=int, default=0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-only", action="store_true")
    run(parser.parse_args())
