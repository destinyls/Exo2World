"""Restore public initializers to this benchmark only, checking historical SHA256."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

ASSETS = [
    ("sparsedrive_stage1.pth", "https://github.com/swc-17/SparseDrive/releases/download/v1.0/sparsedrive_stage1.pth",
     907903010, "9e004f02486777134ed4e7d3a42faff79887d464aaf0f4eb6de328a4bfb47820"),
    ("resnet50-19c8e357.pth", "https://download.pytorch.org/models/resnet50-19c8e357.pth",
     102502400, "19c8e3572231adff6824a2da93fd67b5986919a2e65f8b6007eab4edee220097"),
]


def restore(root):
    root.mkdir(parents=True, exist_ok=True)
    receipt = []
    for name, url, size, expected in ASSETS:
        final = root / name
        pending = root / (name + ".partial")
        if not final.exists():
            child = subprocess.Popen(["curl", "--fail", "--location", "--silent", "--show-error",
                                      "--connect-timeout", "30", "--max-time", "1800", "--retry", "2",
                                      "--continue-at", "-", "--output", str(pending), url])
            while child.poll() is None:
                print(json.dumps(dict(asset=name, downloaded=pending.stat().st_size if pending.exists() else 0,
                                      expected=size)), flush=True)
                time.sleep(10)
            if child.returncode:
                raise RuntimeError(f"Download failed for {name}: {child.returncode}")
            candidate = pending
        else:
            candidate = final
        digest = hashlib.sha256()
        with candidate.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024**2), b""):
                digest.update(block)
        if candidate.stat().st_size != size or digest.hexdigest() != expected:
            raise ValueError(f"Historical initializer integrity mismatch: {candidate}")
        if candidate == pending:
            pending.rename(final)
        receipt.append(dict(name=name, url=url, bytes=size, sha256=expected, historical_match=True))
        print(json.dumps(receipt[-1]), flush=True)
    (root / "restoration_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    restore(parser.parse_args().output)
