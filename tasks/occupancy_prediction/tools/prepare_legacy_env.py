"""Prepare a private YAPF cache before cold-starting legacy MMLab workers."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--base-runtime", type=Path, required=True)
    args = parser.parse_args()
    overlay = args.root / "env"
    receipt = overlay / "yapf_prepared.json"
    if receipt.exists():
        print(receipt.read_text())
        return
    # Never delete caches in an environment shared with an existing experiment.
    packages = ("yapf", "yapf_third_party")
    for name in packages:
        if (overlay / name).exists():
            raise FileExistsError(f"Use a fresh overlay; refusing overwrite: {overlay / name}")
        if not (args.base_runtime / "python_deps" / name).is_dir():
            raise FileNotFoundError(name)
    overlay.mkdir(parents=True, exist_ok=True)
    for name in packages:
        shutil.copytree(args.base_runtime / "python_deps" / name, overlay / name,
                        ignore=shutil.ignore_patterns("*.pickle", "__pycache__", "*.pyc"))
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join((str(overlay), str(args.base_runtime / "python_deps"),
                                      env.get("PYTHONPATH", "")))
    version = subprocess.check_output(
        [sys.executable, "-c", "import yapf; print(yapf.__version__)"], env=env, text=True).strip()
    record = dict(status="complete", yapf=version, source=str(args.base_runtime / "python_deps"),
                  private_overlay=str(overlay), shared_environment_modified=False)
    receipt.write_text(json.dumps(record, indent=2))
    print(json.dumps(record))


if __name__ == "__main__":
    main()
