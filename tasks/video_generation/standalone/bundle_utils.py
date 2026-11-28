"""Small, dependency-free helpers for the portable OCC2Video bundle."""

import hashlib
import json
from pathlib import Path


def split_checkpoint_keys(keys) -> tuple[set[str], dict[str, str]]:
    """The original loader defers embedded LoRA tensors to the separate LoRA file."""
    prefix = "lora_network."
    backbone = {key for key in keys if not key.startswith(prefix)}
    adapters = {key: key[len(prefix):] for key in keys if key.startswith(prefix)}
    return backbone, adapters


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def contained(root: Path, relative: str) -> Path:
    path = root / relative
    if Path(relative).is_absolute() or ".." in Path(relative).parts:
        raise ValueError(f"Not a bundle-relative path: {relative}")
    if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"External or symbolic bundle path: {relative}")
    return path


def verify(root: Path) -> dict:
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("status") != "complete" or manifest.get("schema_version") != 1:
        raise ValueError("Bundle is not complete or has an unsupported schema")
    seen = set()
    for item in manifest["files"]:
        if item["path"] in seen:
            raise ValueError(f"Duplicate manifest path: {item['path']}")
        seen.add(item["path"])
        path = contained(root, item["path"])
        if not path.is_file() or path.stat().st_size != item["bytes"]:
            raise ValueError(f"Missing or truncated bundle file: {item['path']}")
        if digest(path) != item["sha256"]:
            raise ValueError(f"Bundle SHA-256 mismatch: {item['path']}")
    required = {
        "inference.py", "checked_entrypoint.py", "bundle_utils.py", "inference_defaults.json",
        "model.yaml", "lora.safetensors", "transformer/config.json",
        "transformer/diffusion_pytorch_model.safetensors.index.json", "Wan2.2_VAE.pth",
        "models_t5_umt5-xxl-enc-bf16.pth", "google/umt5-xxl/tokenizer_config.json",
        "google/umt5-xxl/spiece.model", "runtime/deployment/run_stage2_from_snapshot.py",
        "runtime/occ_render/examples/wan2.2_fun/predict_occ_side_adapter.py",
    }
    if not required.issubset(seen):
        raise ValueError(f"Manifest omits required files: {sorted(required - seen)}")
    index = json.loads(contained(root, "transformer/diffusion_pytorch_model.safetensors.index.json").read_text())
    required.update("transformer/" + name for name in set(index["weight_map"].values()))
    if not required.issubset(seen):
        raise ValueError(f"Manifest omits required files: {sorted(required - seen)}")
    return manifest
