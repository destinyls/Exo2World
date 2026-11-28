"""Publish the verified OCC2Video bundle without changing existing repo files."""

from __future__ import annotations

import argparse
import fcntl
import json
import logging
import os
from pathlib import Path
import time

from modelscope_dataset_release import digest, metadata_matches, require_private, safe_relative, write_json


REPO = {"repo_id": "xiaoyan/Exo2World", "repo_type": "dataset", "revision": "master"}
PREFIX = "Checkpoints/Exo2World-OCC2Video-standalone-20261028"


def expected_files(bundle: Path, card: Path) -> dict:
    manifest = json.loads((bundle / "manifest.json").read_text())
    if manifest.get("status") != "complete" or not manifest.get("files"):
        raise ValueError("Bundle manifest is not complete")
    records = {}
    for row in manifest["files"]:
        relative = safe_relative(row["path"])
        path = bundle / relative
        if (relative in records or relative == "manifest.json" or path.is_symlink()
                or not path.is_file() or not path.resolve().is_relative_to(bundle.resolve())
                or path.stat().st_size != row["bytes"]):
            raise ValueError(f"Bundle file mismatch: {relative}")
        if len(row["sha256"]) != 64 or any(c not in "0123456789abcdef" for c in row["sha256"]):
            raise ValueError(f"Invalid checksum: {relative}")
        records[relative] = {"local": path, "bytes": row["bytes"], "sha256": row["sha256"]}
    if sum(r["bytes"] for r in records.values()) != manifest["total_bytes"]:
        raise ValueError("Bundle byte total differs from manifest")
    actual = {p.relative_to(bundle).as_posix() for p in bundle.rglob("*") if p.is_file()}
    if actual != set(records) | {"manifest.json"}:
        raise ValueError("Unlisted or missing files in bundle")
    result = {PREFIX + "/model/" + name: row for name, row in records.items()}
    for name, path in (("model/manifest.json", bundle / "manifest.json"), ("README.md", card)):
        result[PREFIX + "/" + name] = {
            "local": path, "bytes": path.stat().st_size, "sha256": digest(path),
        }
    return result


def matches(api, remote, path: str, expected: dict) -> bool:
    if remote is None:
        return False
    if remote.size != expected["bytes"]:
        raise ValueError(f"Remote size conflict; refusing overwrite: {path}")
    if remote.sha256:
        if remote.sha256 != expected["sha256"]:
            raise ValueError(f"Remote checksum conflict; refusing overwrite: {path}")
        return True
    if expected["bytes"] > 5 * 1024 * 1024:
        raise ValueError(f"Remote large file has no checksum: {path}")
    if not metadata_matches(api, REPO, path, expected["local"]):
        raise ValueError(f"Remote content conflict; refusing overwrite: {path}")
    return True


def run(args, api) -> None:
    expected = expected_files(args.bundle, args.card)
    state = {**REPO, "prefix": PREFIX, "pid": os.getpid(), "status": "running",
             "total_files": len(expected), "total_bytes": sum(r["bytes"] for r in expected.values()),
             "verified_files": 0, "verified_bytes": 0, "started_at": time.time()}

    def update(stage: str, **extra) -> None:
        state.update(stage=stage, updated_at=time.time(), **extra)
        write_json(args.state, state)
        print(json.dumps({k: state[k] for k in ("status", "stage", "verified_files", "total_files")}), flush=True)

    try:
        update("checking_destination")
        require_private(api, {**REPO, "required_visibility": "private"})
        current = {f.path: f for f in api.list_repo_files(**REPO)}
        matching = {p for p, row in expected.items() if matches(api, current.get(p), p, row)}
        update("uploading_model", verified_files=len(matching),
               verified_bytes=sum(expected[p]["bytes"] for p in matching))
        model_prefix = PREFIX + "/model/"
        missing = [p[len(model_prefix):] for p in expected if p.startswith(model_prefix) and p not in matching]

        def progress(event: dict) -> None:
            update("uploading_model", transfer={k: event.get(k) for k in
                   ("event", "committed_files", "committed_bytes", "total_files", "total_bytes", "elapsed")})

        if missing:
            api.upload_folder(**REPO, folder_path=str(args.bundle), path_in_repo=PREFIX + "/model",
                              allow_patterns=missing, max_workers=4, use_cache=True,
                              tracker_path=str(args.state.parent / "upload-cache"),
                              disable_tqdm=True, sync_remote_repo=False, progress_callback=progress,
                              commit_message="Add standalone Exo2World OCC2Video checkpoint-12000")
        update("verifying_model")
        model_paths = [p for p in expected if p.startswith(model_prefix)]
        for delay in (0, 2, 5, 15, 30):
            if delay:
                time.sleep(delay)
            current = {f.path: f for f in api.list_repo_files(**REPO)}
            verified = [p for p in model_paths if matches(api, current.get(p), p, expected[p])]
            update("verifying_model", verified_files=len(verified),
                   verified_bytes=sum(expected[p]["bytes"] for p in verified))
            if len(verified) == len(model_paths):
                break
        if len(verified) != len(model_paths):
            raise ValueError("Some model files are not visible after upload")
        update("publishing_model_card")
        card_path = PREFIX + "/README.md"
        if not matches(api, current.get(card_path), card_path, expected[card_path]):
            api.upload_file(**REPO, path_or_fileobj=str(args.card), path_in_repo=card_path,
                            disable_tqdm=True, commit_message="Document standalone OCC2Video inference bundle")
        for path in (card_path, model_prefix + "manifest.json"):
            if not metadata_matches(api, REPO, path, expected[path]["local"]):
                raise ValueError(f"Metadata readback mismatch: {path}")
        require_private(api, {**REPO, "required_visibility": "private"})
        receipt = {**REPO, "prefix": PREFIX, "status": "complete", "verified_at": time.time(),
                   "verification": "remote size and SHA-256; README and manifest readback",
                   "files": [{"path": p, "bytes": r["bytes"], "sha256": r["sha256"]}
                             for p, r in expected.items()]}
        write_json(args.state.parent / "upload_complete.json", receipt)
        cookie = Path(os.environ["MODELSCOPE_HOME"]) / "credentials/cookies"
        if args.remove_cookie_on_complete:
            if args.remove_cookie_on_complete != cookie or cookie.is_symlink():
                raise ValueError("Refusing to remove a different credential")
            cookie.unlink(missing_ok=True)
        update("complete", status="complete", verified_files=len(expected),
               verified_bytes=state["total_bytes"], finished_at=time.time(),
               temporary_cookie_removed=bool(args.remove_cookie_on_complete and not cookie.exists()))
    except Exception as exc:
        failed_stage = state["stage"]
        update(failed_stage, status="failed", error_type=type(exc).__name__,
               error=str(exc) if isinstance(exc, ValueError) else "SDK operation failed; credentials not logged")
        raise SystemExit(1) from None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--card", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--remove-cookie-on-complete", type=Path)
    args = parser.parse_args()
    if not args.execute:
        records = expected_files(args.bundle, args.card)
        print(json.dumps({"status": "dry_run", "prefix": PREFIX, "files": len(records),
                          "bytes": sum(r["bytes"] for r in records.values())}))
        return
    from modelscope_hub import HubApi
    logging.getLogger("modelscope_hub").setLevel(logging.WARNING)
    args.state.parent.mkdir(parents=True, exist_ok=True)
    with args.state.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, HubApi())


if __name__ == "__main__":
    main()
