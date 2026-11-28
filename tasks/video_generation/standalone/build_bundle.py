"""Copy the verified checkpoint and frozen runtime into a new portable bundle."""

import argparse
import json
import logging
import shutil
from pathlib import Path

from bundle_utils import contained, digest, verify, write_json

LOG = logging.getLogger(__name__)
CAMERAS = ["CAM_FRONT", "CAM_RIGHT", "CAM_BACK", "CAM_LEFT"]


def copy_file(source: Path, destination: Path) -> None:
    if not source.is_file() or source.is_symlink():
        raise ValueError(f"Expected a regular source file: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    if source.stat().st_size != destination.stat().st_size or digest(source) != digest(destination):
        raise ValueError(f"Copy verification failed: {source}")
    LOG.info("Copied and verified %s", destination.name)


def build(args: argparse.Namespace) -> None:
    checkpoint, base, snapshot = args.checkpoint.resolve(), args.base.resolve(), args.snapshot.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    receipt = json.loads(args.checkpoint_receipt.read_text())
    if receipt.get("status") != "complete":
        raise ValueError("Checkpoint download receipt is not complete")
    expected_hashes = {x["sha256"] for x in receipt["files"] if x.get("verified")}
    index = json.loads((checkpoint / "transformer/diffusion_pytorch_model.safetensors.index.json").read_text())
    names = ["lora.safetensors", "transformer/config.json",
             "transformer/diffusion_pytorch_model.safetensors.index.json"]
    names += ["transformer/" + name for name in sorted(set(index["weight_map"].values()))]
    for name in names:
        source = contained(checkpoint, name)
        if digest(source) not in expected_hashes:
            raise ValueError(f"Checkpoint file differs from verified download: {name}")
        copy_file(source, output / name)
    for name in ("Wan2.2_VAE.pth", "models_t5_umt5-xxl-enc-bf16.pth"):
        copy_file(base / name, output / name)
    for source in sorted((base / "google/umt5-xxl").iterdir()):
        copy_file(source, output / "google/umt5-xxl" / source.name)
    for name in ("videox_fun", "data_processing", "examples"):
        source_root = snapshot / "occ_render" / name
        for source in sorted(source_root.rglob("*")):
            if source.is_file() and source.suffix in {".py", ".json", ".yaml", ".yml"}:
                copy_file(source, output / "runtime" / source.relative_to(snapshot))
    for name in ("__init__.py", "LICENSE", "requirements.txt"):
        copy_file(snapshot / "occ_render" / name, output / "runtime/occ_render" / name)
    copy_file(snapshot / "deployment/run_stage2_from_snapshot.py",
              output / "runtime/deployment/run_stage2_from_snapshot.py")
    copy_file(snapshot / "occ_render/config/wan2.2/wan_civitai_5b.yaml", output / "model.yaml")
    for name in ("inference.py", "checked_entrypoint.py", "bundle_utils.py", "README.md", "build_bundle.py"):
        copy_file(Path(__file__).parent / name, output / name)
    metadata_name = "meta_single_frame_occ_box_prompt.json"
    metadata = json.loads((args.example / "conditions" / metadata_name).read_text())
    if len(metadata) != 1 or metadata[0]["camera_names"] != CAMERAS:
        raise ValueError("Expected one four-camera example")
    example_names = {metadata_name}
    for camera in CAMERAS:
        for prefix in ("control_file_path_", "box_control_file_path_"):
            example_names.add(metadata[0][prefix + camera])
    for name in sorted(example_names):
        copy_file(contained(args.example / "conditions", name), output / "example/conditions" / name)
    copy_file(args.example / "output_receipt.json", output / "example/reference_outputs.json")
    defaults = {
        "camera_names": CAMERAS, "video_length": 81, "height": 704, "width": 1280,
        "fps": 10, "num_inference_steps": 50, "guidance_scale": 5.0, "shift": 5.0,
        "seed": 43, "dtype": "bf16", "gpu_memory_mode": "model_cpu_offload",
        "lora_modules": 244, "lora_tensors": 732,
    }
    write_json(output / "inference_defaults.json", defaults)
    files = [{"path": str(p.relative_to(output)), "bytes": p.stat().st_size, "sha256": digest(p)}
             for p in sorted(output.rglob("*")) if p.is_file()]
    write_json(output / "manifest.json", {
        "schema_version": 1, "status": "complete", "model": "Exo2World-OCC2Video-checkpoint-12000",
        "scope": "independent inference; not full-state training resume",
        "checkpoint_repository": receipt["repository"], "weights_merged": False,
        "total_bytes": sum(x["bytes"] for x in files), "files": files,
    })
    verify(output)
    LOG.info("Bundle complete: %s", output)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "checkpoint-receipt", "base", "snapshot", "example", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    build(parser.parse_args())
