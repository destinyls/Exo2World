"""Prepare new train-only assets, then qualify both arms without launching training."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import shutil
import subprocess
import sys

from fit_anchors import fit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", required=True)
    parser.add_argument("--datasets", type=Path, required=True)
    args = parser.parse_args()
    root = Path("/experiment")
    runtime = Path(__file__).resolve().parent
    infos = Path("/frozen_infos")
    expected = {"gt_train.pkl": 10368, "mixed_train.pkl": 53379,
                "gt_val.pkl": 340, "gt_test.pkl": 578}
    counts = {}
    for name, count in expected.items():
        with (infos / name).open("rb") as stream:
            data = pickle.load(stream)
        rows = data["infos"]
        if len(rows) != count:
            raise ValueError(f"Frozen sample count changed: {name}")
        row = rows[0]
        paths = [row["lidar_path"]] + [cam["data_path"] for cam in row["cams"].values()]
        if len(row["cams"]) != 4 or any(not Path(p).is_file() for p in paths):
            raise ValueError(f"Missing physical four-camera data: {paths}")
        counts[name] = count
    assets = root / "assets"
    assets.mkdir(exist_ok=True)
    source = Path("/imagenet/resnet50-19c8e357.pth")
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    if not sha.startswith("19c8e357"):
        raise ValueError("Backbone differs from the official ImageNet checksum prefix")
    target = assets / source.name
    if not target.exists():
        shutil.copy2(source, target)
    elif hashlib.sha256(target.read_bytes()).hexdigest() != sha:
        raise ValueError("Existing backbone changed")
    (assets / "backbone_receipt.json").write_text(json.dumps(dict(
        origin="https://download.pytorch.org/models/resnet50-19c8e357.pth",
        sha256=sha, training_dataset="ImageNet", nuscenes_pretrained=False), indent=2))
    (root / "input_receipt.json").write_text(json.dumps(dict(status="checked", counts=counts), indent=2))
    for arm, name in (("gt_only", "gt_train.pkl"), ("gt_virtual", "mixed_train.pkl")):
        anchor_dir = root / "anchors" / arm
        if anchor_dir.exists():
            receipt = json.loads((anchor_dir / "receipt.json").read_text())
            if receipt["input_sha256"] != hashlib.sha256((infos / name).read_bytes()).hexdigest():
                raise ValueError("Anchor input changed")
            for filename, expected_hash in receipt["files"].items():
                if hashlib.sha256((anchor_dir / filename).read_bytes()).hexdigest() != expected_hash:
                    raise ValueError("Existing anchor changed")
        else:
            receipt = fit(infos / name, anchor_dir)
        print(json.dumps(dict(arm=arm, anchor_receipt=receipt)), flush=True)
        subprocess.run([sys.executable, "qualify.py", "--root", str(root), "--runtime", str(runtime),
                        "--infos", str(infos), "--datasets", str(args.datasets),
                        "--backbone", str(assets / source.name), "--arm", arm, "--world-size", "8",
                        "--attempt", args.attempt], check=True)
    (root / "qualification/receipt.json").write_text(json.dumps(dict(
        status="passed", attempt=args.attempt, arms=["gt_only", "gt_virtual"],
        runtime_manifest_sha256=hashlib.sha256((runtime / "runtime_manifest.json").read_bytes()).hexdigest(),
        formal_training_started=False), indent=2))


if __name__ == "__main__":
    main()
