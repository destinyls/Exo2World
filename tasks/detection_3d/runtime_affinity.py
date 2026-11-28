"""Reversible NUMA affinity for an explicitly selected, running HCU container."""

import argparse
import json
import os
import re
import socket
import subprocess
import time
from pathlib import Path


def cpu_set(value):
    result = set()
    for part in value.strip().split(","):
        bounds = [int(v) for v in part.split("-")]
        if len(bounds) == 1:
            result.add(bounds[0])
        elif len(bounds) == 2 and bounds[0] <= bounds[1]:
            result.update(range(bounds[0], bounds[1] + 1))
        else:
            raise ValueError(f"Invalid CPU list: {value}")
    return result


def identity(pid):
    fields = (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
    return int(fields[19])


def local_affinity(before, local):
    # HIP/RCCL may bind helper threads itself; never override those restrictions.
    return set(local) if set(local) <= set(before) else set(before)


def targets(container):
    rows = subprocess.check_output(
        ["docker", "top", container, "-eo", "pid,ppid"], text=True
    ).splitlines()[1:]
    parents = {int(row.split()[0]): int(row.split()[1]) for row in rows}
    roots = {}
    for pid in parents:
        proc = Path("/proc") / str(pid)
        command = (proc / "cmdline").read_bytes().split(b"\0")
        if b"tasks.detection_3d.common.benchmark" not in command:
            continue
        env = dict(v.split("=", 1) for v in (proc / "environ").read_text().split("\0") if "=" in v)
        if "LOCAL_RANK" not in env:
            continue
        for key in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
            if env.get(key) not in (None, "", "0,1,2,3,4,5,6,7"):
                raise RuntimeError(f"Refusing an unverified device remapping: {key}")
        roots[pid] = int(env["LOCAL_RANK"])
    if sorted(roots.values()) != list(range(8)):
        raise RuntimeError(f"Expected exactly eight benchmark ranks, got {roots}")
    owners = dict(roots)
    for _ in range(len(parents)):
        previous = len(owners)
        for pid, parent in parents.items():
            if parent in owners:
                owners[pid] = owners[parent]
        if len(owners) == previous:
            break
    return owners


def topology():
    output = subprocess.check_output(["/opt/hyhal/bin/hy-smi", "--showbus"], text=True)
    buses = re.findall(r"HCU\[(\d+)\].*PCI Bus: ([0-9a-fA-F:.]+)", output)
    result = {}
    for rank, bus in buses:
        device = Path("/sys/bus/pci/devices") / bus.lower()
        cpus = cpu_set((device / "local_cpulist").read_text())
        node = int((device / "numa_node").read_text())
        if node < 0 or not cpus:
            raise RuntimeError(f"No verified NUMA locality for {bus}")
        result[int(rank)] = dict(pci=bus.lower(), node=node, cpus=sorted(cpus))
    if sorted(result) != list(range(8)):
        raise RuntimeError("Expected exactly eight HCU PCI mappings")
    if len({v["node"] for v in result.values()}) != 8:
        raise RuntimeError("Shared NUMA domains require a separate CPU allocation policy")
    return result


def restore(record):
    restored = 0
    for item in record["threads"]:
        try:
            if identity(item["tid"]) != item["starttime"]:
                continue
            os.sched_setaffinity(item["tid"], item["before"])
            restored += 1
        except FileNotFoundError:
            continue
    return restored


def apply(container, receipt):
    mapping = topology()
    owners = targets(container)
    record = dict(container=container, hostname=socket.gethostname(), at=time.time(),
                  topology=mapping, threads=[], status="prepared")
    for pid, rank in owners.items():
        for thread in (Path("/proc") / str(pid) / "task").iterdir():
            tid = int(thread.name)
            before = os.sched_getaffinity(tid)
            after = local_affinity(before, mapping[rank]["cpus"])
            record["threads"].append(dict(pid=pid, tid=tid, rank=rank,
                                          starttime=identity(tid), before=sorted(before), after=sorted(after)))
    receipt.parent.mkdir(parents=True, exist_ok=True)
    with receipt.open("x") as handle:
        json.dump(record, handle, indent=2)
    try:
        for item in record["threads"]:
            if identity(item["tid"]) != item["starttime"]:
                raise RuntimeError("Process identity changed during affinity application")
            os.sched_setaffinity(item["tid"], item["after"])
            if os.sched_getaffinity(item["tid"]) != set(item["after"]):
                raise RuntimeError("Affinity verification failed")
        record["status"] = "applied"
    except Exception:
        restore(record)
        record["status"] = "rolled_back"
        receipt.write_text(json.dumps(record, indent=2) + "\n")
        raise
    receipt.write_text(json.dumps(record, indent=2) + "\n")
    return dict(status=record["status"], ranks=8, processes=len(owners),
                threads=len(record["threads"]), topology=mapping, receipt=str(receipt), at=record["at"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--container")
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--restore", action="store_true")
    args = parser.parse_args()
    if args.restore:
        record = json.loads(args.receipt.read_text())
        if record["hostname"] != socket.gethostname():
            raise RuntimeError("Receipt belongs to a different host")
        result = dict(restored_threads=restore(record), status="restored", at=time.time())
        args.receipt.with_suffix(".restored.json").write_text(json.dumps(result, indent=2) + "\n")
    else:
        if not args.container:
            parser.error("--container is required unless restoring")
        result = apply(args.container, args.receipt)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
