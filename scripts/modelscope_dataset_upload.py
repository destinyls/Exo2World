#!/usr/bin/env python3
"""Upload prepared datasets serially, retaining receipts and bounded temporary storage."""
from __future__ import annotations

import argparse
import fcntl
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from modelscope_dataset_release import (
    digest,
    finalize,
    load_plan,
    pack,
    read_json,
    require_private,
    upload_shard,
    write_json,
)


def run(ready: Path, cache: Path, state_path: Path, *, execute: bool = False,
        discard_verified_cache: bool = False, max_shards: int | None = None,
        remove_cookie_on_complete: Path | None = None, api=None) -> dict:
    summary = read_json(ready / "summary.json")
    if summary["status"] != "prepared_not_uploaded" or summary["required_visibility"] != "private":
        raise ValueError("Expected a private prepared release")
    names = [row["dataset"] for row in summary["datasets"]]
    if len(names) != len(set(names)) or any(Path(n).name != n or n in (".", "..") for n in names):
        raise ValueError("Invalid dataset list")
    if not execute:
        return {"status": "dry_run_no_upload", "datasets": names, "repo_id": summary["repo_id"]}
    if max_shards is not None and max_shards < 1:
        raise ValueError("max_shards must be positive")
    cookie_identity = None
    if remove_cookie_on_complete is not None:
        home = os.environ.get("MODELSCOPE_HOME")
        cookie = remove_cookie_on_complete
        if (not home or cookie.is_symlink()
                or cookie.resolve() != (Path(home) / "credentials/cookies").resolve()
                or cookie.resolve().is_relative_to(ready.resolve())
                or cookie.resolve().is_relative_to(cache.resolve())):
            raise ValueError("Cleanup requires the explicitly configured private cookie file")
        info = cookie.stat()
        if info.st_mode & 0o077:
            raise ValueError("Cookie file must not be accessible to group or others")
        cookie_identity = (info.st_dev, info.st_ino, digest(cookie))
    if api is None:
        from modelscope_hub import HubApi
        api = HubApi()
    state_path.parent.mkdir(parents=True, exist_ok=True)
    with state_path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = {"status": "running", "pid": os.getpid(), "repo_id": summary["repo_id"],
                 "started_at": datetime.now(timezone.utc).isoformat(), "completed_datasets": [],
                 "verified_shards": 0, "verified_bytes": 0,
                 "total_shards": summary["total_shards"], "total_bytes": summary["total_tar_bytes"],
                 "discard_verified_cache": discard_verified_cache}

        def update(**values) -> None:
            state.update(values, updated_at=datetime.now(timezone.utc).isoformat())
            temporary = state_path.with_suffix(".tmp")
            write_json(temporary, state)
            temporary.replace(state_path)
            print(json.dumps(state, ensure_ascii=False), flush=True)

        def transfer(operation, *args):
            # Retry only temporary network/service errors; never retry privacy or checksum conflicts.
            for attempt in range(3):
                try:
                    return operation(*args, True, api)
                except Exception as exc:
                    if type(exc).__name__ not in {"NetworkError", "RequestTimeoutError", "RateLimitError", "ServerError"} or attempt == 2:
                        raise
                    update(phase="retry_wait", retry=attempt + 1, error_type=type(exc).__name__)
                    time.sleep((30, 120)[attempt])

        transferred = 0
        update(phase="checking_repository")
        try:
            for name in names:
                directory = ready / name
                plan, release = load_plan(directory)
                if plan["repo_id"] != summary["repo_id"] or plan["revision"] != summary["revision"]:
                    raise ValueError("Release destination differs from summary")
                require_private(api, plan)
                kwargs = {"repo_id": plan["repo_id"], "repo_type": "dataset", "revision": plan["revision"]}
                remote = {f.path: f for f in api.list_repo_files(**kwargs)}
                for shard in release["shards"]:
                    number = shard["shard"]
                    archive = cache / name / f"part-{number:06d}.tar"
                    receipt_path = directory / f"upload-{number:06d}.json"
                    verified = False
                    if receipt_path.exists():
                        receipt = read_json(receipt_path)
                        remote_path = plan["remote_prefix"] + "/archives/" + archive.name
                        current = remote.get(remote_path)
                        verified = (
                            receipt.get("status") == "shard_upload_verified_not_dataset_complete"
                            and receipt.get("inventory_sha256") == plan["inventory_sha256"]
                            and receipt.get("repo_id") == plan["repo_id"]
                            and receipt.get("remote_path") == remote_path
                            and receipt.get("shard") == number and receipt.get("file") == archive.name
                            and receipt.get("bytes") == shard["tar_bytes"]
                            and receipt.get("files") == shard["files"] and current is not None
                            and (current.size, current.sha256) == (receipt["bytes"], receipt["sha256"]))
                    if not verified:
                        update(dataset=name, shard=number, phase="packing", retry=0, error_type=None)
                        pack(directory, number, archive.parent)
                        update(phase="uploading")
                        transfer(upload_shard, directory, archive)
                        transferred += 1
                    if discard_verified_cache and archive.exists():
                        receipt = read_json(receipt_path)
                        if archive.is_symlink() or digest(archive) != receipt["sha256"]:
                            raise ValueError("Refusing cleanup of an unverified archive")
                        archive.unlink()
                    update(dataset=name, shard=number, phase="shard_verified",
                           verified_shards=state["verified_shards"] + 1,
                           verified_bytes=state["verified_bytes"] + shard["tar_bytes"])
                    if max_shards is not None and transferred >= max_shards:
                        update(status="paused_after_shard_limit")
                        return state
                update(phase="finalizing_dataset")
                transfer(finalize, directory)
                update(completed_datasets=state["completed_datasets"] + [name])
            if remove_cookie_on_complete is not None:
                update(phase="removing_temporary_cookie")
                cookie = remove_cookie_on_complete
                info = cookie.stat()
                if cookie.is_symlink() or (info.st_dev, info.st_ino, digest(cookie)) != cookie_identity:
                    raise ValueError("Temporary credential changed; refusing cleanup")
                cookie.unlink()
                update(temporary_cookie_removed=True)
            update(status="complete", phase="complete")
            return state
        except BaseException as exc:
            # Never persist raw SDK exceptions: they may contain signed request URLs or credentials.
            update(status="failed", error_type=type(exc).__name__)
            raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ready", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--discard-verified-cache", action="store_true")
    parser.add_argument("--max-shards", type=int)
    parser.add_argument("--remove-cookie-on-complete", type=Path,
                        help="Delete this explicitly authorized MODELSCOPE_HOME/credentials/cookies only after full verification")
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    try:
        result = run(args.ready, args.cache, args.state, execute=args.execute,
                     discard_verified_cache=args.discard_verified_cache, max_shards=args.max_shards,
                     remove_cookie_on_complete=args.remove_cookie_on_complete)
        print(json.dumps(result), flush=True)
        return 0
    except BaseException as exc:
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__}), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
