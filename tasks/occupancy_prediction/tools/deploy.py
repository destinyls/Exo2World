"""Run on an explicitly selected idle node. Never stops existing containers."""

import argparse
import hashlib
import json
import subprocess
import tarfile
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--container", required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    args = parser.parse_args()
    if not args.root.is_absolute() or args.root.exists():
        raise RuntimeError("New absolute output directory required; refusing overwrite")
    if hashlib.sha256(args.archive.read_bytes()).hexdigest() != args.sha256:
        raise RuntimeError("Package checksum mismatch")
    occupancy = subprocess.check_output(["/opt/hyhal/bin/hy-smi", "--showpids"], text=True)
    if "No KFD PIDs currently running" not in occupancy:
        raise RuntimeError("Node is occupied; refusing to interfere")
    if subprocess.run(["docker", "container", "inspect", args.container], stdout=subprocess.DEVNULL,
                      stderr=subprocess.DEVNULL).returncode == 0:
        raise RuntimeError("Container name already exists")
    subprocess.run(["docker", "image", "inspect", args.image], stdout=subprocess.DEVNULL, check=True)
    args.root.mkdir(parents=True, exist_ok=False)
    code = args.root / "code"
    code.mkdir()
    with tarfile.open(args.archive) as archive:
        for member in archive.getmembers():
            if not member.isfile() or code.resolve() not in (code / member.name).resolve().parents:
                raise RuntimeError("Unsafe package member")
        archive.extractall(code)
    manifest = json.loads((code / "source_manifest.json").read_text())
    for name, digest in manifest["files"].items():
        if hashlib.sha256((code / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Extracted source mismatch: {name}")
    command = ["docker", "run", "-d", "--name", args.container, "--network", "host", "--shm-size", "16g",
               "--device", "/dev/kfd", "--device", "/dev/dri", "-e", "PYTHONDONTWRITEBYTECODE=1"]
    mounts = [("/opt/hyhal", "/opt/hyhal", "ro"), ("/etc/hfm", "/etc/hfm", "ro"),
              (str(args.workspace), "/workspace", "ro"), (str(args.prior), "/prior", "ro"),
              ("/mnt/data/task/yanglei", "/mnt/data/task/yanglei", "ro"),
              (str(args.root), str(args.root), "rw")]
    for source, target, mode in mounts:
        command += ["-v", f"{source}:{target}:{mode}"]
    container_id = subprocess.check_output(command + [args.image, "sleep", "infinity"], text=True).strip()
    receipt = dict(status="deployed_not_qualified", container=args.container, container_id=container_id,
                   node=subprocess.check_output(["hostname"], text=True).strip(), image=args.image,
                   root=str(args.root), package_sha256=args.sha256, created_unix=time.time(),
                   existing_jobs_stopped=False, mounts=mounts)
    (args.root / "deployment.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
