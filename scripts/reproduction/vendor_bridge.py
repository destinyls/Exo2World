#!/usr/bin/env python3
"""Expose only vendor accelerator distributions in a new, otherwise clean venv."""
from __future__ import annotations

import argparse
import importlib.metadata as metadata
import json
import subprocess
from pathlib import Path


def bridge(environment: Path, names=("torch", "torchvision", "triton", "flash_attn")) -> dict:
    python = environment / "bin/python"
    target = Path(subprocess.check_output([
        str(python), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"
    ], text=True).strip())
    if not target.resolve().is_relative_to(environment.resolve()):
        raise ValueError("Destination is not inside the new environment")
    receipt = environment / "vendor-binaries.json"
    result = json.loads(receipt.read_text()) if receipt.exists() else {}
    for name in names:
        try:
            distribution = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            if name == "flash_attn":
                # Some vendor torch builds bundle SDPA; the device check decides.
                result[name] = dict(available=False)
                continue
            raise
        roots = {Path(str(f)).parts[0] for f in distribution.files or []
                 if not Path(str(f)).is_absolute() and Path(str(f)).parts[0] not in ("..", ".")}
        if not roots:
            raise ValueError(f"Missing vendor package file inventory: {name}")
        links = []
        for relative in sorted(roots):
            source = Path(distribution.locate_file(relative)).resolve(strict=True)
            # Some vendor images use a build-suffixed directory but a shorter
            # METADATA version. pip and importlib otherwise disagree on the pin.
            name_in_env = relative
            if relative.endswith(".dist-info"):
                name_in_env = f"{name.replace('-', '_')}-{distribution.version}.dist-info"
            dest = target / name_in_env
            if dest.exists() or dest.is_symlink():
                raise FileExistsError(dest)
            dest.symlink_to(source, target_is_directory=source.is_dir())
            links.append(dict(name=name_in_env, source=str(source)))
        result[name] = dict(version=distribution.version, links=links)
    receipt.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment", type=Path, required=True)
    parser.add_argument("--packages", nargs="+", default=["torch", "torchvision", "triton", "flash_attn"])
    args = parser.parse_args()
    print(json.dumps(bridge(args.environment, args.packages)))


if __name__ == "__main__":
    main()
