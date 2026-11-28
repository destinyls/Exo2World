"""Explicit, one-step access to the external GT / Virtual OCC build recipes."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

SOURCE_LOCK = Path(__file__).with_name("source_manifest.json")
TARGETS = {
    "sample-input": "Create a one-scene symlink view; do not copy raw data",
    "map-extract": "Extract unlabeled static point windows",
    "map-merge": "Merge static geometry, without inventing semantic labels",
    "map-check": "Check the supplied semantic map and write its receipt",
    "map-align": "Render semantic-map alignment for the selected raw frame",
    "gt-select": "Select complete GT vehicle segments with map coverage",
    "gt-export": "Build GT objects, OCC and nuScenes-style tables",
    "gt-check": "Read GT tables with nuScenes-devkit and render sample zero",
    "virtual-calibrate": "Calibrate Virtual Ego templates from raw training data",
    "virtual-tracks": "Extract multi-platform object tracks",
    "virtual-anchors": "Select Virtual Ego segments and retain parent trajectories",
    "virtual-consensus": "Build sticky-source pose consensus",
    "virtual-grade": "Grade pose evidence with the native Gold/Silver stage",
    "virtual-refine": "Run the existing kinematic refinement route",
    "virtual-audit": "Compare refined poses with their baseline",
    "virtual-qc": "Gate candidate anchors using the bound quality report",
    "virtual-export": "Build ground-aligned poses, OCC and nuScenes-style tables",
    "virtual-check": "Read Virtual tables with nuScenes-devkit and render sample zero",
}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _digest_stream(stream)


def _digest_stream(stream) -> str:
    result = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        result.update(chunk)
    return result.hexdigest()


def check_source(root: Path) -> dict:
    manifest = json.loads(SOURCE_LOCK.read_text())
    failures = []
    for relative, expected in manifest["files"].items():
        path = root / relative
        if path.is_symlink() or not path.is_file():
            failures.append(f"missing file or symlink: {relative}")
        elif digest(path) != expected:
            failures.append(f"changed source: {relative}")
    if failures:
        raise ValueError("Authorized source snapshot does not match:\n" + "\n".join(failures))
    return {"manifest_sha256": digest(SOURCE_LOCK), "checked_files": len(manifest["files"])}


def safe_value(value: str) -> str:
    # The native recipes quote paths in shell commands, but Make still expands '$'.
    if not value or any(char in value for char in '$`"\\\n\r\x00'):
        raise ValueError("Paths/values must not contain Make or shell expansion characters")
    return value


def absolute_path(value: str, *, resolve: bool = True) -> Path:
    safe_value(value)
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError(f"Use an absolute path: {value}")
    result = path.resolve() if resolve else path
    safe_value(str(result))
    return result


def prepare(args: argparse.Namespace) -> tuple[Path, Path, dict, list[str], dict]:
    source = absolute_path(args.source_root)
    raw = absolute_path(args.raw_root)
    build = absolute_path(args.build_root)
    for protected in (source, raw, Path(__file__).resolve().parents[2]):
        if build == protected or build in protected.parents or protected in build.parents:
            raise ValueError("BUILD_ROOT must be separate from raw data and both source trees")
    if build == Path.home() or Path.home() in build.parents:
        raise ValueError("The native recipe requires BUILD_ROOT outside the home directory")
    if not raw.is_dir():
        raise ValueError("RAW_ROOT must be an existing raw dataset directory")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.scene):
        raise ValueError("SCENE must be a single directory name")
    if not re.fullmatch(r"[0-9]+", args.frame) or args.workers < 1:
        raise ValueError("FRAME must be numeric and WORKERS must be positive")
    if args.map_sha256 and not re.fullmatch(r"[a-fA-F0-9]{64}", args.map_sha256):
        raise ValueError("MAP_SHA256 must contain 64 hexadecimal characters")
    python = absolute_path(args.python, resolve=False)
    if not python.is_file() or not os.access(python, os.X_OK):
        raise ValueError("--python must name an executable in the prepared build environment")
    static_map = absolute_path(args.static_map)
    calibration = absolute_path(args.calibration) if args.calibration else build / "virtual_pose/calibration.json"
    if args.target == "virtual-calibrate" and build not in calibration.parents:
        raise ValueError("New calibration must be written inside BUILD_ROOT; external calibration is read-only")
    rigs = [absolute_path(value) if value else raw / args.split / args.scene / str(agent) / f"{args.frame}.yaml"
            for agent, value in ((1, args.rig1), (2, args.rig2))]
    variables = {
        "PYTHON": str(python), "RAW_ROOT": str(raw), "BUILD_ROOT": str(build),
        "STATIC_MAP": str(static_map), "MAP_SHA256": args.map_sha256.lower(),
        "SPLIT": args.split, "SCENE": args.scene, "AGENT": args.agent,
        "FRAME": args.frame, "WORKERS": str(args.workers), "CALIB_SPLITS": "train",
        "CALIBRATION": str(calibration), "RIG1": str(rigs[0]), "RIG2": str(rigs[1]),
    }
    for value in variables.values():
        if value:
            safe_value(value)
    identity = check_source(source)
    make = shutil.which("make")
    if not make:
        raise ValueError("Install GNU Make before using these recipes")
    argv = [make, "--no-print-directory", "-f", "dataset_build/Makefile"]
    if args.action == "plan":
        argv.append("-n")
    argv.extend(f"{key}={value}" for key, value in variables.items())
    argv.append(args.target)
    env = dict(os.environ)
    for name in ("MAKEFLAGS", "GNUMAKEFLAGS", "MAKEFILES", "MFLAGS", "MAKEOVERRIDES", "MAKELEVEL"):
        env.pop(name, None)
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(source))
    binding = {"schema_version": 1, "source_root": str(source), "source": identity, "variables": variables}
    return source, build, binding, argv, env


def execute(source: Path, build: Path, binding: dict, argv: list[str], env: dict, target: str) -> int:
    receipt_dir = build / ".occupancy-build"
    binding_file = receipt_dir / "inputs.json"
    if build.exists() and not binding_file.exists() and any(build.iterdir()):
        raise ValueError("Use a new/empty BUILD_ROOT; unowned outputs are never adopted")
    build.mkdir(parents=True, exist_ok=True)
    lock = build / ".occupancy-build.lock"
    with lock.open("x") as stream:
        stream.write(str(os.getpid()) + "\n")
    try:
        receipt_dir.mkdir(exist_ok=True)
        if binding_file.exists():
            if json.loads(binding_file.read_text()) != binding:
                raise ValueError("Build inputs/source changed; use a new BUILD_ROOT")
        else:
            with binding_file.open("x") as stream:
                json.dump(binding, stream, indent=2)
        receipt = receipt_dir / f"{target}.json"
        log = receipt_dir / f"{target}.log"
        if receipt.exists() or log.exists():
            raise ValueError("This step was already attempted; inspect its log, do not overwrite it")
        record = {"target": target, "argv": argv, "cwd": str(source),
                  "started_at": datetime.now(timezone.utc).isoformat(), "status": "running"}
        with receipt.open("x") as stream:
            json.dump(record, stream, indent=2)
        print(f"Running {target}; log: {log}", flush=True)
        try:
            with log.open("x") as stream:
                result = subprocess.run(argv, cwd=source, env=env, stdout=stream, stderr=subprocess.STDOUT)
            record.update(returncode=result.returncode, status="complete" if result.returncode == 0 else "failed")
        except BaseException:
            record.update(status="interrupted")
            raise
        finally:
            record["finished_at"] = datetime.now(timezone.utc).isoformat()
            receipt.write_text(json.dumps(record, indent=2) + "\n")
        return result.returncode
    finally:
        lock.unlink()


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    sub = result.add_subparsers(dest="action", required=True)
    sub.add_parser("targets", help="List native steps without accessing any data")
    source = argparse.ArgumentParser(add_help=False)
    source.add_argument("--source-root", required=True, help="Authorized external V2X-Real snapshot")
    sub.add_parser("check-source", parents=[source], help="Check the pinned entrypoints and helpers")
    for name in ("plan", "run"):
        action = sub.add_parser(name, parents=[source])
        action.add_argument("target", choices=TARGETS)
        action.add_argument("--raw-root", required=True)
        action.add_argument("--build-root", required=True)
        action.add_argument("--static-map", required=True)
        action.add_argument("--scene", required=True)
        action.add_argument("--split", choices=("train", "val", "test"), default="train")
        action.add_argument("--agent", choices=("1", "2"), default="1")
        action.add_argument("--frame", default="000052")
        action.add_argument("--python", default=sys.executable)
        action.add_argument("--workers", type=int, default=1)
        action.add_argument("--map-sha256", default="")
        action.add_argument("--calibration", help="Existing calibration, or a new path within BUILD_ROOT")
        action.add_argument("--rig1")
        action.add_argument("--rig2")
        if name == "run":
            action.add_argument("--execute", action="store_true", help="Explicitly permit this one build step")
    return result


def main(argv: list[str] | None = None) -> int:
    arguments = parser()
    args = arguments.parse_args(argv)
    try:
        if args.action == "targets":
            for target, description in TARGETS.items():
                print(f"{target:20s} {description}")
            return 0
        if args.action == "check-source":
            print(json.dumps(check_source(absolute_path(args.source_root)), indent=2))
            return 0
        if args.action == "run" and not args.execute:
            raise ValueError("Use plan to preview, or run --execute to execute one step")
        source, build, binding, command, env = prepare(args)
        if args.action == "plan":
            return subprocess.run(command, cwd=source, env=env).returncode
        return execute(source, build, binding, command, env, args.target)
    except (OSError, ValueError) as error:
        print(f"occupancy: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
