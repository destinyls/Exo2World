#!/usr/bin/env python3
"""Download upstream planning/detection assets into a NEW directory, with receipts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

ANCHORS = ("kmeans_det_900.npy", "kmeans_map_100.npy", "kmeans_motion_6.npy", "kmeans_plan_6.npy")
RELEASE = "https://github.com/hustvl/DiffusionDrive/releases/download/DiffusionDrive_nuScenes/"
ASSETS = {
    "resnet50-19c8e357.pth": "https://download.pytorch.org/models/resnet50-19c8e357.pth",
    "sparsedrive_stage1.pth": "https://github.com/swc-17/SparseDrive/releases/download/v1.0/sparsedrive_stage1.pth",
    **{f"kmeans/{name}": RELEASE + name for name in ANCHORS},
}
ANCHOR_SHA256 = {
    "kmeans_det_900.npy": "865af8af867d00a901a636eb27dd6f72ea736a9be3a72b391600974c724b78f4",
    "kmeans_map_100.npy": "138ed41865d8ae9e87b803295b4ba0aa8ee7ae4ee7e6d3a1c555e935d8d6ec28",
    "kmeans_motion_6.npy": "b22503486591fe3c5d037bb4856083c2c25a61cff935c83931f053fac81ef570",
    "kmeans_plan_6.npy": "00fcb112628afd4d9b259c0c1fed1c3b713e5c164261f5d7f7723b32c8721970",
}


def download(url: str, target: Path) -> dict:
    if not url.startswith("https://"):
        raise ValueError("Only HTTPS assets are accepted")
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".partial")
    h = hashlib.sha256()
    size = 0
    with urlopen(url, timeout=120) as response, partial.open("xb") as output:
        if not response.geturl().startswith("https://"):
            raise ValueError("Refusing insecure redirect")
        for block in iter(lambda: response.read(8 * 1024**2), b""):
            output.write(block)
            h.update(block)
            size += len(block)
    if size == 0:
        raise ValueError(f"Empty upstream asset: {url}")
    expected = ANCHOR_SHA256.get(target.name)
    if expected and h.hexdigest() != expected:
        raise ValueError(f"Upstream anchor changed; review before use: {target.name}")
    if target.exists():
        raise FileExistsError(target)
    partial.rename(target)
    return dict(url=url, bytes=size, sha256=h.hexdigest(), pinned_digest_checked=expected is not None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("planning", "detection", "anchors"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    receipt = dict(status="running", task=args.task, files={},
                   integrity="SHA-256 records downloaded content; not a publisher-signed digest",
                   terms="Upstream checkpoint and dataset licenses apply separately")
    manifest = args.output / "download_receipt.json"
    try:
        for name, url in ASSETS.items():
            if args.task == "detection" and name != "resnet50-19c8e357.pth":
                continue
            if args.task == "anchors" and not name.startswith("kmeans/"):
                continue
            receipt["files"][name] = download(url, args.output / name)
            print(name, receipt["files"][name]["sha256"], flush=True)
            manifest.write_text(json.dumps(receipt, indent=2) + "\n")
        receipt["status"] = "complete"
    except Exception as exc:
        receipt.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        manifest.write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
