"""Package pinned, unmodified upstream sources and this adapter for qualification."""

import argparse
import hashlib
import io
import json
import subprocess
import tarfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapters-only", action="store_true")
    parser.add_argument("--models", nargs="+", help="Package only these pinned families")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[3]
    task = repo / "tasks/occupancy_prediction"
    sources = json.loads((task / "sources.json").read_text())
    if args.models:
        unknown = set(args.models) - sources.keys()
        if unknown:
            raise ValueError(f"Unknown models: {sorted(unknown)}")
        sources = {name: sources[name] for name in args.models}
    files = {}
    for model, entry in (() if args.adapters_only else sources.items()):
        root = args.upstream / model
        revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
        if revision != entry["revision"]:
            raise RuntimeError(f"Unpinned source: {model}")
        if subprocess.check_output(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"]):
            raise RuntimeError(f"Modified upstream: {model}")
        names = subprocess.check_output(["git", "-C", str(root), "ls-files", "-z"]).decode().split("\0")
        for name in filter(None, names):
            path = root / name
            if (path.is_file() and not path.is_symlink() and
                    not any(p in {"assets", "figs", "images", "ckpts", "weights", "data"} for p in Path(name).parts)
                    and path.suffix not in {".pth", ".pt", ".gif", ".mp4", ".jpg", ".png", ".pdf"}):
                files[f"upstream/{model}/{name}"] = path
    for path in task.rglob("*"):
        if path.is_file() and "__pycache__" not in path.parts:
            files[str(path.relative_to(repo))] = path
    for name in ("__init__.py", "geometry.py", "schema.py", "temporal.py", "sampling.py"):
        path = repo / "tasks/detection_3d/common" / name
        files[str(path.relative_to(repo))] = path
    identity = dict(sources=sources, files={name: hashlib.sha256(path.read_bytes()).hexdigest()
                                          for name, path in sorted(files.items())})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.output, "x:gz") as archive:
        for name, path in sorted(files.items()):
            archive.add(path, arcname=name, recursive=False)
        content = json.dumps(identity, indent=2).encode()
        member = tarfile.TarInfo("source_manifest.json")
        member.size = len(content)
        archive.addfile(member, io.BytesIO(content))
    print(json.dumps(dict(package=str(args.output), files=len(files),
                          sha256=hashlib.sha256(args.output.read_bytes()).hexdigest())))


if __name__ == "__main__":
    main()
