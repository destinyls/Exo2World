"""Resolve source identity without inheriting the enclosing release Git repository."""
import hashlib
import json
import subprocess
from pathlib import Path


def upstream_identity(source):
    source = Path(source).resolve()
    e2e = source.parents[1]
    spec = json.loads((e2e / "sources.json").read_text())[source.parent.name]
    if not source.is_dir():
        raise FileNotFoundError("Missing upstream source; see tasks/e2e/common/fetch_sources.py")
    if (source / ".git").exists():
        revision = subprocess.check_output(
            ["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
        if revision != spec["revision"]:
            raise ValueError("Upstream checkout does not match sources.json")
    else:
        root = e2e.parents[1]
        manifest = json.loads((root / "VENDOR_SOURCE_MANIFEST.json").read_text())
        prefix = source.relative_to(root).as_posix()
        if manifest["base_commits"].get(prefix) != spec["revision"]:
            raise ValueError("Vendored source revision does not match sources.json")
        rows = [row for row in manifest["files"] if row["path"].startswith(prefix + "/")]
        if not rows:
            raise ValueError("Vendored source has no integrity records")
        for row in rows:
            path = root / row["path"]
            if not path.resolve().is_relative_to(source) or not path.is_file():
                raise ValueError("Invalid vendored source path")
            if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(f"Vendored source changed: {row['path']}")
    return dict(upstream_url=spec["repository"], upstream_commit=spec["revision"])
