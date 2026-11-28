"""Batch-compatible handoff into an explicitly built, isolated MomAD runtime."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    for name in ("runtime", "root", "infos", "datasets", "backbone", "priors"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--attempt", required=True)
    args = parser.parse_args()
    if not all(path.is_absolute() for name, path in vars(args).items() if name != "attempt"):
        raise ValueError("All runtime/data/output paths must be absolute")
    manifest = json.loads((args.runtime / "runtime_manifest.json").read_text())
    if manifest["model"] != "MomAD four-camera map-free adaptation":
        raise ValueError("Not a four-camera MomAD runtime")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from common.protocol import sha256
    for relative, digest in manifest["files"].items():
        if sha256(args.runtime / relative) != digest:
            raise ValueError(f"Runtime changed: {relative}")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(args.runtime)
    command = [sys.executable, str(args.runtime / "qualify.py")]
    for key, value in vars(args).items():
        command.extend(["--" + key, str(value)])
    return subprocess.call(command, cwd=args.runtime, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
