#!/usr/bin/env python3
"""List, explicitly fetch, or verify reproduction assets; never start a model."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path, PurePosixPath

if __package__:
    from .fetch_assets import download
else:
    from fetch_assets import download

ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / "docs/reproduction/assets.json"


def load_catalog(path: Path = CATALOG) -> dict:
    catalog = json.loads(path.read_text())
    if catalog.get("schema_version") != 1:
        raise ValueError("Unsupported asset catalog")
    for asset in catalog["assets"].values():
        for entry in asset.get("files", []):
            safe_relative(entry["name"])
            if len(entry["sha256"]) != 64 or any(c not in "0123456789abcdef" for c in entry["sha256"]):
                raise ValueError("Invalid asset SHA256")
        if "remote_prefix" in asset:
            safe_relative(asset["remote_prefix"])
        if "filename" in asset:
            safe_relative(asset["filename"])
    return catalog


def safe_relative(name: str) -> str:
    path = PurePosixPath(name)
    if not name or path.is_absolute() or ".." in path.parts or "\\" in name or str(path) != name or name == ".":
        raise ValueError("Unsafe asset-relative path")
    return name


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            value.update(block)
    return value.hexdigest()


def verify(asset: dict, directory: Path) -> dict:
    directory = directory.resolve(strict=True)
    files = asset.get("files")
    if not files and asset.get("filename"):
        files = [{"name": asset["filename"], "sha256": asset.get("sha256")}]
    if not files:
        raise ValueError("Use the dataset restore command for archive/completion verification")
    records = []
    for entry in files:
        path = directory / safe_relative(entry["name"])
        if path.is_symlink() or not path.is_file() or directory not in path.resolve().parents:
            raise ValueError(f"Missing or unsafe asset file: {entry['name']}")
        size = path.stat().st_size
        if not size or ("bytes" in entry and entry["bytes"] != size):
            raise ValueError(f"Asset size mismatch: {entry['name']}")
        checksum = sha256(path)
        if entry.get("sha256") and checksum != entry["sha256"]:
            raise ValueError(f"Asset checksum mismatch: {entry['name']}")
        records.append(dict(name=entry["name"], bytes=size, sha256=checksum,
                            pinned_digest_checked=bool(entry.get("sha256"))))
    pinned = all(record["pinned_digest_checked"] for record in records)
    return dict(status="verified" if pinned else "downloaded_digest_recorded", files=records,
                training_state_included=asset.get("training_state_included", False),
                scope="File integrity only; no checkpoint deserialization or model execution")


def fetch(asset: dict, output: Path, *, allow_private: bool = False, api=None, revision: str | None = None) -> dict:
    if asset["access"] == "upstream_manual":
        raise ValueError(f"Acquire the exact initializer through {asset['guide']}; no interchangeable fallback")
    if asset["access"] == "authorization_required" and not allow_private:
        raise ValueError("Private asset: obtain owner approval and SDK login, then pass --allow-private")
    if not output.is_absolute() or output.exists() or output.is_symlink():
        raise ValueError("Use a new absolute output directory")
    if output.resolve() == ROOT or ROOT in output.resolve().parents:
        raise ValueError("Store downloaded assets outside the source checkout")
    output.mkdir(parents=True, exist_ok=False)
    receipt = dict(status="failed", access=asset["access"], kind=asset["kind"])
    try:
        if asset["access"] == "public":
            download(asset["url"], output / safe_relative(asset["filename"]))
            receipt.update(verify(asset, output))
        else:
            if api is None:
                from modelscope_hub import HubApi
                api = HubApi()
            resolved = revision or asset["revision"]
            kwargs = dict(repo_id=asset["repository"], repo_type=asset["repo_type"], revision=resolved)
            prefix = safe_relative(asset["remote_prefix"])
            receipt.update(repository=asset["repository"], revision=resolved, remote_prefix=prefix)
            if asset["kind"] == "dataset":
                # Require a completion marker before fetching a potentially large dataset.
                marker = api.download_file(**kwargs, file_path=prefix + "/completion.json", cache_dir=str(output / ".cache"))
                completion = json.loads(Path(marker).read_text())
                if completion.get("status") != "complete" or not completion.get("archives"):
                    raise ValueError("Dataset has no complete release marker")
                api.download_repo(**kwargs, local_dir=str(output / "snapshot"),
                                  allow_patterns=[prefix + "/completion.json", prefix + "/release.json",
                                                  prefix + "/README.md", prefix + "/archives/*.tar"], max_workers=2)
                receipt.update(status="downloaded_pending_restore_verification",
                               package=str(output / "snapshot" / prefix),
                               next_step="Run modelscope_dataset_release.py restore; it verifies each archive before extracting that archive")
            else:
                for entry in asset["files"]:
                    name = safe_relative(entry["name"])
                    cached = Path(api.download_file(**kwargs, file_path=prefix + "/" + name,
                                                   cache_dir=str(output / ".cache")))
                    target = output / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open("xb") as dest, cached.open("rb") as source:
                        shutil.copyfileobj(source, dest)
                receipt.update(verify(asset, output))
    except Exception as error:
        # SDK exceptions may contain signed URLs; do not copy them into receipts/logs.
        receipt["error_type"] = type(error).__name__
        raise RuntimeError(f"Asset acquisition failed ({type(error).__name__}); check access, integrity and network. Partial output retained.") from None
    finally:
        (output / "asset_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("list", "show", "fetch", "verify"))
    parser.add_argument("--model")
    parser.add_argument("--asset")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--allow-private", action="store_true")
    parser.add_argument("--revision", help="Owner-provided immutable ModelScope revision when available")
    args = parser.parse_args()
    catalog = load_catalog()
    if args.action == "list":
        if args.model:
            if args.model not in catalog["models"]:
                parser.error("Unknown model")
            model = catalog["models"][args.model]
            keys = [model["initialization"], *model["datasets"], *model["checkpoints"]]
        else:
            keys = list(catalog["assets"])
        print(json.dumps({key: {field: catalog["assets"][key][field] for field in ("kind", "access")}
                          for key in keys}, indent=2))
        return
    if args.asset not in catalog["assets"]:
        parser.error("Select a catalog --asset")
    asset = catalog["assets"][args.asset]
    if args.action == "show":
        result = asset
    elif args.action == "fetch":
        if args.output is None:
            parser.error("fetch requires --output")
        result = fetch(asset, args.output, allow_private=args.allow_private, revision=args.revision)
    else:
        if args.directory is None:
            parser.error("verify requires --directory")
        result = verify(asset, args.directory)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
