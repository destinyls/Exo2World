"""Fetch exact upstream commits without modifying an existing checkout."""

import argparse
import json
import os
import subprocess
from pathlib import Path


def main():
    locks = json.loads((Path(__file__).parents[1] / "sources.json").read_text())
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--models", nargs="+", choices=sorted(locks), default=sorted(locks))
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, GIT_LFS_SKIP_SMUDGE="1")
    for name in args.models:
        lock, root = locks[name], args.output / name
        if root.exists():
            head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
            dirty = subprocess.check_output(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"], text=True)
            if head != lock["revision"] or dirty:
                raise RuntimeError(f"Refusing to replace modified/mismatched checkout: {root}")
        else:
            root.mkdir()
            subprocess.run(["git", "init", str(root)], check=True, env=env)
            subprocess.run(["git", "-C", str(root), "remote", "add", "origin", lock["repository"]], check=True, env=env)
            subprocess.run(["git", "-C", str(root), "fetch", "--depth=1", "origin", lock["revision"]], check=True, env=env)
            subprocess.run(["git", "-C", str(root), "checkout", "--detach", "FETCH_HEAD"], check=True, env=env)
        print(json.dumps(dict(model=name, path=str(root), commit=lock["revision"])), flush=True)


if __name__ == "__main__":
    main()
