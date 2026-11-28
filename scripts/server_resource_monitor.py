#!/usr/bin/env python3
"""Collect read-only server utilization and render human-friendly reports."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence
from zoneinfo import ZoneInfo


SCHEMA_VERSION = 1
LOCAL_TIMEZONE = ZoneInfo("Asia/Singapore")


TASK_PROBE_HELPERS = r'''import os, re
from pathlib import Path

def task_from_args(args, cwd=""):
    if not args or not re.match(r"(?:python|pypy|torchrun)", Path(args[0]).name):
        return None
    entry = ""
    entry_index = 0
    index = 1
    while index < len(args):
        arg = args[index]
        if arg == "-c":
            return None
        if arg == "-m" and index + 1 < len(args):
            module = args[index + 1]
            if module.startswith(("multiprocessing.", "joblib.")):
                return None
            if module not in ("torch.distributed.run", "torch.distributed.launch"):
                if re.fullmatch(r"[\w.]+", module):
                    entry, entry_index = module, index + 1
                break
            index += 2
            continue
        if arg.endswith(".py") and not arg.startswith("-"):
            entry, entry_index = arg, index
            break
        if arg in ("-u", "-O", "-OO", "-B", "-s", "-S", "-E", "-I") or arg.startswith("--") and "=" in arg:
            index += 1
        elif arg.startswith("--"):
            index += 2
        else:
            return None
    if not entry:
        return None
    # Only whitelisted run identifiers are exposed; never publish full argv or environ.
    keys = {"--root", "--arm", "--model", "--model-name", "--task", "--run-name",
            "--experiment-name", "--config", "--config-file", "--work-dir", "--output-dir"}
    options = {}
    for index, arg in enumerate(args):
        key, separator, value = arg.partition("=")
        if key not in keys:
            continue
        if not separator:
            value = args[index + 1] if index + 1 < len(args) else ""
        if value and re.fullmatch(r"[\w./:+ -]{1,512}", value) and "://" not in value and not value.startswith("-"):
            options[key] = value
    context = next((options[k] for k in ("--run-name", "--experiment-name", "--root", "--config", "--config-file", "--work-dir", "--output-dir") if k in options), "")
    if context:
        context = Path(context).stem if Path(context).suffix in (".json", ".yaml", ".yml", ".py") else Path(context).name
    else:
        context = Path(cwd).name if cwd else Path(entry).parent.name
    if context in ("", "code", "scripts", "tools", "src", "runner"):
        context = Path(entry).parent.parent.name
    context = {"ssr": "SSR", "diffusiondrive": "DiffusionDrive"}.get(context.lower(), context)
    if any(re.fullmatch(r"diffusiondrive(?:[-_].+)?", part, re.I)
           for part in (*Path(cwd).parts, *Path(entry).parts)) and not context.lower().startswith("diffusiondrive"):
        context = "DiffusionDrive / " + context
    arm = {"gt_only": "GT-only", "gt_virtual": "GT+Virtual", "mixed": "GT+Virtual"}.get(options.get("--arm"), options.get("--arm", ""))
    extras = [Path(options[k]).name for k in ("--model", "--model-name", "--task") if k in options]
    phase = args[entry_index + 1] if entry_index + 1 < len(args) and args[entry_index + 1] in ("train", "evaluate", "run") else ""
    title = " / ".join(dict.fromkeys(part for part in (context, arm, *extras) if part))
    command = Path(entry).name
    if not title:
        title = command
    elif not arm:
        title += " / " + command
    return {"task_name": title[:240], "command": command, "phase": phase, "task_name_available": True}

def scan_task_processes(proc_root="/proc"):
    result = []
    for directory in Path(proc_root).iterdir():
        if not directory.name.isdigit():
            continue
        try:
            with (directory / "cmdline").open("rb") as handle:
                args = handle.read(65536).decode(errors="replace").split("\0")
            try:
                cwd = os.readlink(directory / "cwd")
            except OSError:
                cwd = ""
            task = task_from_args(args, cwd)
            if not task:
                continue
            pasids = set()
            gpu_devices = set()
            for fd in (directory / "fd").glob("*"):
                try:
                    target = os.readlink(fd)
                    if target.startswith("/dev/dri/render"):
                        info = (directory / "fdinfo" / fd.name).read_text()
                        match = re.search(r"^pasid:\s*(\d+)", info, re.M)
                        if match:
                            pasids.add(int(match.group(1)))
                    match = re.fullmatch(r"/dev/nvidia(\d+)", target)
                    if match:
                        gpu_devices.add(int(match.group(1)))
                except OSError:
                    continue
            task.update(pid=int(directory.name), pasids=sorted(pasids), gpu_devices=sorted(gpu_devices))
            result.append(task)
        except OSError:
            continue
    return result

def visible_task_groups(processes):
    groups = {}
    for process in processes:
        name = process["task_name"]
        group = groups.setdefault(name, {"name": name, "pids": [], "source": "proc-cmdline", "device_handles": False})
        group["pids"].append(process["pid"])
        group["device_handles"] |= bool(process.get("pasids") or process.get("gpu_devices"))
    return sorted(groups.values(), key=lambda group: (not group["device_handles"], group["name"]))

def match_pasid(pasid, processes):
    candidates = [process for process in processes if pasid in process.get("pasids", [])]
    names = {process["task_name"] for process in candidates}
    if len(names) != 1:
        return {}
    result = {key: candidates[0][key] for key in ("task_name", "command", "task_name_available")}
    result.update(local_pids=sorted({p["pid"] for p in candidates}), task_name_source="kfd-pasid")
    return result

def process_label(pid, proc_root="/proc"):
    root = Path(proc_root) / str(pid)
    try:
        command = (root / "comm").read_text().strip()
    except OSError:
        return "Task name unavailable", False
    try:
        args = (root / "cmdline").read_bytes().decode(errors="replace").split("\0")
        # Only publish executable/script names, never arbitrary CLI arguments or credentials.
        for index, arg in enumerate(args[1:], 1):
            if arg in ("-u", "-O", "-OO", "-B", "-s", "-S", "-E", "-I"):
                continue
            if arg == "-m" and index + 1 < len(args):
                module = args[index + 1]
                if re.fullmatch(r"[\w.]+", module):
                    return command + " -m " + module, True
                break
            if arg.endswith(".py") and not arg.startswith("-"):
                return command + " " + Path(arg).name, True
            break
    except OSError:
        pass
    return command, True
'''


REMOTE_NODE_PROBE = TASK_PROBE_HELPERS + r'''import json, subprocess, time

def run(args, timeout=12):
    try:
        proc = subprocess.run(args, text=True, capture_output=True, timeout=timeout)
        return {"rc": proc.returncode, "out": proc.stdout.strip(), "err": proc.stderr.strip()[:800]}
    except Exception as exc:
        return {"rc": -1, "out": "", "err": str(exc)}

def cpu_sample():
    with open("/proc/stat", encoding="utf-8") as handle:
        fields = [int(value) for value in handle.readline().split()[1:9]]
    return sum(fields), fields[3] + fields[4]

def kfd_processes(node_ids_output, kfd_root="/sys/class/kfd/kfd", task_processes=()):
    root = Path(kfd_root)
    gpu_to_index = {}
    for index, node_id in re.findall(r"HCU\[(\d+)\].*Node Id: (\d+)", node_ids_output):
        gpu_id = int((root / "topology" / "nodes" / node_id / "gpu_id").read_text())
        if gpu_id:
            gpu_to_index[gpu_id] = int(index)
    if not gpu_to_index:
        raise ValueError("No HCU-to-KFD device mapping")
    # KFD exports host PIDs; a same-number container PID is not proof of identity.
    result = []
    for directory in (root / "proc").iterdir():
        if not directory.name.isdigit():
            continue
        host_pid = int(directory.name)
        task = {}
        try:
            task = match_pasid(int((directory / "pasid").read_text()), task_processes)
        except (OSError, ValueError):
            pass
        for counter in directory.glob("vram_*"):
            try:
                used_bytes = int(counter.read_text())
            except FileNotFoundError:
                continue  # Process exited between enumeration and counter read.
            gpu_id = int(counter.name.split("_", 1)[1])
            if used_bytes <= 10 * 2**20:
                continue
            if gpu_id not in gpu_to_index:
                raise ValueError("Unmapped KFD device " + str(gpu_id))
            result.append({
                "pid": host_pid, "host_pid": host_pid,
                "pid_namespace": "host", "command": "Task name unavailable",
                "task_name": "Unresolved task (host PID " + str(host_pid) + ")",
                "task_name_available": False, "container": "host",
                "memory_used_mib": round(used_bytes / 2**20, 2),
                "device_index": gpu_to_index[gpu_id], "source": "kfd-sysfs",
                **task,
            })
    return sorted(result, key=lambda row: (row["device_index"], row["pid"]))

first = cpu_sample()
smi = run(["/opt/hyhal/bin/hy-smi"])
pids = run(["/opt/hyhal/bin/hy-smi", "--showpids"])
memory = run(["/opt/hyhal/bin/hy-smi", "--showmeminfo", "vram"])
containers = run(["docker", "ps", "--format", "{{.ID}}|{{.Names}}|{{.Status}}"])
stats = run(["docker", "stats", "--no-stream", "--format", "{{.Name}}|{{.CPUPerc}}|{{.MemUsage}}"], 15)
task_processes = scan_task_processes()

meminfo = {}
with open("/proc/meminfo", encoding="utf-8") as handle:
    for line in handle:
        key, value = line.split(":", 1)
        meminfo[key] = int(value.strip().split()[0]) * 1024

cards = []
for line in smi["out"].splitlines():
    fields = line.split()
    if len(fields) >= 7 and fields[0].isdigit() and fields[1].endswith("C"):
        cards.append({
            "id": int(fields[0]),
            "temperature_c": float(fields[1][:-1]),
            "power_w": float(fields[2][:-1]),
            "vram_percent": float(fields[5][:-1]),
            "utilization_percent": float(fields[6][:-1]),
        })

memory_used = {
    int(index): int(value)
    for index, value in re.findall(
        r"HCU\[(\d+)\].*vram Total Used Memory \(MiB\): (\d+)", memory["out"]
    )
}
memory_total = {
    int(index): int(value)
    for index, value in re.findall(
        r"HCU\[(\d+)\].*vram Total Memory \(MiB\): (\d+)", memory["out"]
    )
}
for card in cards:
    card["memory_used_mib"] = memory_used.get(card["id"])
    card["memory_total_mib"] = memory_total.get(card["id"])

container_names = {}
container_rows = []
for line in containers["out"].splitlines():
    fields = line.split("|", 2)
    if len(fields) == 3:
        container_names[fields[0]] = fields[1]
        container_rows.append({"id": fields[0], "name": fields[1], "status": fields[2]})

stat_by_name = {}
for line in stats["out"].splitlines():
    fields = line.split("|", 2)
    if len(fields) == 3:
        stat_by_name[fields[0]] = {"cpu_percent": fields[1], "memory": fields[2]}
for row in container_rows:
    row.update(stat_by_name.get(row["name"], {}))

device_processes = []
for block in re.split(r"(?=PID: \d+)", pids["out"]):
    match = re.match(r"PID: (\d+)", block)
    used = re.search(r"VRAM USED\(MiB\): (\d+)", block)
    if not match or not used or int(used.group(1)) <= 10:
        continue
    pid = int(match.group(1))
    try:
        cgroup = open(f"/proc/{pid}/cgroup", encoding="utf-8").read()
        command = open(f"/proc/{pid}/comm", encoding="utf-8").read().strip()
    except OSError:
        cgroup, command = "", "exited"
    owner = next((name for cid, name in container_names.items() if cid in cgroup), "host")
    index = re.search(r"HCU Index: ([^\n]*)", block)
    task_name, task_name_available = process_label(pid)
    device_processes.append({
        "pid": pid,
        "command": command,
        "task_name": task_name,
        "task_name_available": task_name_available,
        "container": owner,
        "memory_used_mib": int(used.group(1)),
        "device_index": index.group(1).strip() if index else "",
    })

process_probe_available = pids["rc"] == 0 and not pids["err"]
process_probe_source = "hy-smi"
process_probe_error = pids["err"]
if not process_probe_available:
    node_ids = run(["/opt/hyhal/bin/hy-smi", "--shownodeid"])
    try:
        if node_ids["rc"] or node_ids["err"]:
            raise ValueError(node_ids["err"] or "HCU node-ID query failed")
        device_processes = kfd_processes(node_ids["out"], task_processes=task_processes)
        process_probe_available = True
        process_probe_source = "kfd-sysfs"
        process_probe_error = ""
    except (OSError, ValueError) as exc:
        process_probe_error = "HCU process details unavailable: " + str(exc)

time.sleep(1)
second = cpu_sample()
cpu_busy = 100.0 * (1.0 - (second[1] - first[1]) / max(1, second[0] - first[0]))
filesystem = run(["df", "-P", "-B1", *globals().get("filesystem_paths", ["/mnt/data/task", "/"])])

print(json.dumps({
    "hostname": os.uname().nodename,
    "cpu_cores": os.cpu_count(),
    "cpu_busy_percent": round(cpu_busy, 1),
    "load_average": [round(value, 2) for value in os.getloadavg()],
    "ram_total_gib": round(meminfo["MemTotal"] / 2**30, 1),
    "ram_used_gib": round(
        (meminfo["MemTotal"] - meminfo.get("MemAvailable", meminfo["MemFree"])) / 2**30,
        1,
    ),
    "cards": cards,
    "containers": container_rows,
    "device_processes": device_processes,
    "visible_tasks": visible_task_groups(task_processes),
    "process_probe_available": process_probe_available,
    "process_probe_source": process_probe_source,
    "process_probe_diagnostic": pids["err"] if process_probe_source == "kfd-sysfs" else "",
    "filesystem_raw": filesystem["out"],
    "errors": [entry for entry in [smi["err"], process_probe_error, memory["err"], filesystem["err"]] if entry],
}), flush=True)
'''


NVIDIA_NODE_PROBE = TASK_PROBE_HELPERS + r'''import csv, json, os, subprocess, time

def nvidia_process_identity(pid, index, driver_name, tasks, external_pids=False, proc_root="/proc"):
    identity = {"command": "Task name unavailable", "task_name": "Task name unavailable",
                "task_name_available": False, "task_name_source": "unresolved", "cgroup": ""}
    if external_pids:
        # NVML may resolve a host PID against an unrelated same-number container process.
        identity.update(host_pid=pid, pid_namespace="host")
        return identity
    task = next((p for p in tasks if p["pid"] == pid and index in p["gpu_devices"]
                 and driver_name not in ("", "N/A", "[Not Found]")), None)
    if task:
        identity.update({key: task[key] for key in ("task_name", "command", "task_name_available")})
        identity.update(local_pids=[pid], task_name_source="proc-device-handle")
        try:
            identity["cgroup"] = (Path(proc_root) / str(pid) / "cgroup").read_text()
        except OSError:
            pass
    return identity

def run(args, timeout=12):
    try:
        proc = subprocess.run(args, text=True, capture_output=True, timeout=timeout)
        return {"rc": proc.returncode, "out": proc.stdout.strip(), "err": proc.stderr.strip()[:800]}
    except Exception as exc:
        return {"rc": -1, "out": "", "err": str(exc)}

def cpu_sample():
    with open("/proc/stat", encoding="utf-8") as handle:
        fields = [int(value) for value in handle.readline().split()[1:9]]
    return sum(fields), fields[3] + fields[4]

def number(value, default=0.0):
    try:
        return float(value.strip())
    except (AttributeError, ValueError):
        return default

def rows(raw):
    return [[value.strip() for value in row] for row in csv.reader(raw.splitlines()) if row]

first = cpu_sample()
gpu_query = run([
    "nvidia-smi",
    "--query-gpu=index,uuid,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
    "--format=csv,noheader,nounits",
])
process_query = run([
    "nvidia-smi",
    "--query-compute-apps=pid,gpu_uuid,used_memory,process_name",
    "--format=csv,noheader,nounits",
])
containers = run(["docker", "ps", "--format", "{{.ID}}|{{.Names}}|{{.Status}}"])
stats = run(["docker", "stats", "--no-stream", "--format", "{{.Name}}|{{.CPUPerc}}|{{.MemUsage}}"], 15)
task_processes = scan_task_processes()

meminfo = {}
with open("/proc/meminfo", encoding="utf-8") as handle:
    for line in handle:
        key, value = line.split(":", 1)
        meminfo[key] = int(value.strip().split()[0]) * 1024

cards = []
uuid_to_index = {}
for fields in rows(gpu_query["out"]):
    if len(fields) < 8:
        continue
    index = int(number(fields[0], -1))
    used = number(fields[4])
    total = number(fields[5])
    uuid_to_index[fields[1]] = index
    cards.append({
        "id": index,
        "uuid": fields[1],
        "name": fields[2],
        "utilization_percent": number(fields[3]),
        "memory_used_mib": int(used),
        "memory_total_mib": int(total),
        "vram_percent": round(100.0 * used / total, 1) if total else 0.0,
        "temperature_c": number(fields[6]),
        "power_w": number(fields[7]),
    })

container_names = {}
container_rows = []
for line in containers["out"].splitlines():
    fields = line.split("|", 2)
    if len(fields) == 3:
        container_names[fields[0]] = fields[1]
        container_rows.append({"id": fields[0], "name": fields[1], "status": fields[2]})

stat_by_name = {}
for line in stats["out"].splitlines():
    fields = line.split("|", 2)
    if len(fields) == 3:
        stat_by_name[fields[0]] = {"cpu_percent": fields[1], "memory": fields[2]}
for row in container_rows:
    row.update(stat_by_name.get(row["name"], {}))

device_processes = []
for fields in rows(process_query["out"]):
    if len(fields) < 4:
        continue
    pid = int(number(fields[0], -1))
    used = int(number(fields[2]))
    if pid < 0 or used <= 10:
        continue
    index = uuid_to_index.get(fields[1], "")
    identity = nvidia_process_identity(pid, index, fields[3], task_processes,
                                      globals().get("NVML_HOST_PIDS_EXTERNAL", False))
    cgroup = identity.pop("cgroup")
    owner = next((name for cid, name in container_names.items() if cid in cgroup), "host")
    device_processes.append({
        "pid": pid,
        "container": owner,
        "memory_used_mib": used,
        "device_index": index,
        **identity,
    })

time.sleep(1)
second = cpu_sample()
cpu_busy = 100.0 * (1.0 - (second[1] - first[1]) / max(1, second[0] - first[0]))
filesystem_paths = ["/"]
if os.path.exists("/mnt/data/task"):
    filesystem_paths.insert(0, "/mnt/data/task")
filesystem = run(["df", "-P", "-B1", *filesystem_paths])

print(json.dumps({
    "hostname": os.uname().nodename,
    "cpu_cores": os.cpu_count(),
    "cpu_busy_percent": round(cpu_busy, 1),
    "load_average": [round(value, 2) for value in os.getloadavg()],
    "ram_total_gib": round(meminfo["MemTotal"] / 2**30, 1),
    "ram_used_gib": round(
        (meminfo["MemTotal"] - meminfo.get("MemAvailable", meminfo["MemFree"])) / 2**30,
        1,
    ),
    "cards": cards,
    "containers": container_rows,
    "device_processes": device_processes,
    "visible_tasks": visible_task_groups(task_processes),
    "filesystem_raw": filesystem["out"],
    "errors": [entry for entry in [gpu_query["err"], process_query["err"], filesystem["err"]] if entry],
}), flush=True)
'''


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    stdout: str
    stderr: str


def run_command(
    command: Sequence[str],
    *,
    input_text: str | None = None,
    timeout: int = 180,
) -> CommandResult:
    try:
        process = subprocess.run(
            list(command),
            input=input_text,
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
        return CommandResult(process.returncode, process.stdout, process.stderr)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return CommandResult(255, "", str(exc))


def parse_filesystems(raw: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in raw.splitlines()[1:]:
        fields = line.split()
        if len(fields) < 6 or not fields[1].isdigit():
            continue
        rows.append(
            {
                "filesystem": fields[0],
                "total_bytes": int(fields[1]),
                "used_bytes": int(fields[2]),
                "available_bytes": int(fields[3]),
                "used_percent": int(fields[4].rstrip("%")),
                "mountpoint": fields[5],
            }
        )
    return rows


def make_hub_program(
    nodes: Sequence[str],
    peer_port: int,
    max_workers: int,
    *,
    hub_ip: str | None = None,
    peer_ssh_options: Sequence[str] = (),
    filesystem_paths: Sequence[str] = ("/mnt/data/task", "/"),
) -> str:
    local_addresses = (
        repr({hub_ip}) if hub_ip else
        'set(subprocess.check_output(["hostname", "-I"], text=True).split())'
    )
    probe = f"filesystem_paths = {list(filesystem_paths)!r}\n" + REMOTE_NODE_PROBE
    return f'''import concurrent.futures, json, subprocess
probe = {probe!r}
nodes = {list(nodes)!r}
local_addresses = {local_addresses}

def inspect(ip):
    if ip in local_addresses:
        command = ["python3", "-u", "-"]
    else:
        command = [
            "ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
            "-o", "ConnectTimeout=7", "-o", "ConnectionAttempts=1",
            *{list(peer_ssh_options)!r},
            "-p", {str(peer_port)!r}, "root@" + ip, "python3 -u -",
        ]
    try:
        process = subprocess.run(command, input=probe, text=True, capture_output=True, timeout=75)
        if process.returncode:
            result = {{"ip": ip, "reachable": False, "error": process.stderr.strip()[:800]}}
        else:
            result = json.loads(process.stdout)
            result.update(ip=ip, reachable=True)
    except Exception as exc:
        result = {{"ip": ip, "reachable": False, "error": str(exc)}}
    print(json.dumps(result, ensure_ascii=True), flush=True)

with concurrent.futures.ThreadPoolExecutor(max_workers={max_workers!r}) as pool:
    list(pool.map(inspect, nodes))
'''


def collect_lingchu(config: dict[str, Any]) -> dict[str, Any]:
    nodes = config["nodes"]
    max_workers = max(1, min(len(nodes), int(config.get("max_workers", 3))))
    program = make_hub_program(
        nodes, int(config.get("peer_port", 36000)), max_workers=max_workers,
        hub_ip=config.get("hub_ip"), peer_ssh_options=config.get("peer_ssh_options", []),
        filesystem_paths=config.get("filesystem_paths", ["/mnt/data/task", "/"]),
    )
    result = run_command([*config["hub_ssh"], "python3 -u -"], input_text=program, timeout=480)
    rows: list[dict[str, Any]] = []
    for line in result.stdout.splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("reachable"):
            row["filesystems"] = parse_filesystems(row.pop("filesystem_raw", ""))
            row["shared_mountpoints"] = config.get("shared_mountpoints", ["/mnt/data/task"])
        rows.append(row)
    observed = {row.get("ip") for row in rows}
    for ip in nodes:
        if ip not in observed:
            rows.append({"ip": ip, "reachable": False, "error": "No result returned by hub probe"})
    rows.sort(key=lambda row: tuple(int(part) for part in row["ip"].split(".")))
    return {
        "reachable": result.returncode == 0,
        "error": result.stderr.strip()[:1200] if result.returncode else "",
        "nodes": rows,
    }


def collect_hcu_clusters(config: dict[str, Any]) -> dict[str, Any]:
    clusters = [cluster for cluster in [config["lingchu"], *config.get("additional_hcu_clusters", [])]
                if cluster.get("enabled", True)]
    if not clusters:
        return {"enabled": False, "reachable": False, "nodes": [], "groups": []}
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(clusters)) as pool:
        results = list(pool.map(collect_lingchu, clusters))
    nodes: list[dict[str, Any]] = []
    groups: list[dict[str, Any]] = []
    for index, (cluster, result) in enumerate(zip(clusters, results)):
        name = cluster.get("name", "Lingchu" if index == 0 else f"HCU cluster {index}")
        for node in result["nodes"]:
            node["cluster"] = name
            if cluster.get("master_ip"):
                node["role"] = "master" if node["ip"] == cluster["master_ip"] else "worker"
        nodes.extend(result["nodes"])
        groups.append({"name": name, "reachable": result["reachable"], "error": result.get("error", "")})
    reachable = any(group["reachable"] for group in groups)
    return {
        "reachable": reachable,
        "error": "" if reachable else "; ".join(group["error"] for group in groups if group["error"]),
        "nodes": nodes,
        "groups": groups,
    }


# A probe that outlives one collection keeps running here and is picked up by a later
# collection, so one slow login does not hold up the snapshot for every other node.
_DIRECT_PROBE_POOL: concurrent.futures.ThreadPoolExecutor | None = None
_DIRECT_PROBES: dict[str, tuple[float, concurrent.futures.Future[dict[str, Any]]]] = {}
_DIRECT_LAST_RESULT: dict[str, dict[str, Any]] = {}  # newest finished probe per node, reading or failure
_DIRECT_LAST_GOOD: dict[str, dict[str, Any]] = {}  # newest reading per node, stamped "observed_at_unix"
_DIRECT_SHOWN_ONLY = ("stale_seconds", "kept", "last_error", "probe_running_seconds", "keep_last_seconds")


def probe_direct_gpu_node(node: dict[str, Any]) -> dict[str, Any]:
    host = str(node["host"])
    port = int(node["port"])
    user = str(node.get("user", "root"))
    endpoint = f"{host}:{port}"
    command = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        f"ConnectTimeout={int(node.get('connect_timeout', 7))}",
        "-o",
        "ConnectionAttempts=1",
        *[str(option) for option in node.get("ssh_options", [])],
        "-p",
        str(port),
        f"{user}@{host}",
        "python3 -u -",
    ]
    probe = NVIDIA_NODE_PROBE
    if node.get("nvml_pid_namespace") == "host-external":
        probe = "NVML_HOST_PIDS_EXTERNAL = True\n" + probe
    # "timeout" is the whole time budget for this node; failed attempts are retried inside it.
    started = time.monotonic()
    deadline = started + float(node.get("timeout", 75))
    attempts_allowed = 1 + max(0, int(node.get("retries", 0)))
    attempts = 0
    while True:
        attempts += 1
        result = run_command(command, input_text=probe, timeout=max(1, math.ceil(deadline - time.monotonic())))
        if not result.returncode or attempts >= attempts_allowed or deadline - time.monotonic() < 5:
            break
        time.sleep(2)
    if result.returncode:
        return {
            "endpoint": endpoint,
            "ip": endpoint,
            "reachable": False,
            "error": result.stderr.strip()[:800] or f"SSH exited {result.returncode}",
            "attempts": attempts,
            "probe_seconds": round(time.monotonic() - started, 1),
        }
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        return {
            "endpoint": endpoint,
            "ip": endpoint,
            "reachable": False,
            "error": f"Invalid GPU probe response: {exc}",
            "attempts": attempts,
        }
    payload.update(endpoint=endpoint, ip=endpoint, reachable=True, observed_at_unix=int(time.time()))
    payload["probe_seconds"] = round(time.monotonic() - started, 1)
    payload["filesystems"] = parse_filesystems(payload.pop("filesystem_raw", ""))
    return payload


def shown_direct_gpu_row(
    node: dict[str, Any], endpoint: str, running_seconds: float | None, max_stale: float
) -> dict[str, Any]:
    """What to publish for a node whose newest probe gave no reading: still running, or failed."""
    last = _DIRECT_LAST_RESULT.get(endpoint)
    good = _DIRECT_LAST_GOOD.get(endpoint)
    age = max(0.0, time.time() - good["observed_at_unix"]) if good else 0.0
    # "keep_last_seconds" keeps a node's last reading on show through failures for that long.
    keep = float(node.get("keep_last_seconds") or 0)
    if good is not None and keep > 0 and age <= keep:
        row = dict(good, stale_seconds=round(age), kept=True)
        if last is not None and not last.get("reachable"):
            row["last_error"] = last.get("error", "")
        if running_seconds is not None:
            row["probe_running_seconds"] = round(running_seconds)
        return row
    if running_seconds is None:
        row = dict(last or {"endpoint": endpoint, "ip": endpoint, "reachable": False, "error": "No probe result"})
    elif last is not None and last.get("reachable") and age <= max_stale:
        return dict(last, stale_seconds=round(age), probe_running_seconds=round(running_seconds))
    elif last is not None and not last.get("reachable"):
        row = dict(last, probe_running_seconds=round(running_seconds))  # still failing until a probe succeeds
    else:
        limit = round(float(node.get("timeout", 75)))
        row = {
            "endpoint": endpoint,
            "ip": endpoint,
            "reachable": False,
            "pending": True,
            "error": f"Probe still running after {round(running_seconds)} s (limit {limit} s)",
        }
    if good is not None:
        row["last_seen_unix"] = good["observed_at_unix"]
    return row


def remember_direct_gpu_reading(row: dict[str, Any], observed_at_unix: float | None = None) -> None:
    """Adopt a reading from an earlier run (a snapshot or the saved readings) unless a newer one is held."""
    endpoint = row.get("endpoint")
    observed = row.get("observed_at_unix") or observed_at_unix
    if not endpoint or not row.get("reachable") or not observed:
        return
    held = _DIRECT_LAST_GOOD.get(endpoint)
    if held is None or held["observed_at_unix"] < observed:
        reading = {key: value for key, value in row.items() if key not in _DIRECT_SHOWN_ONLY}
        _DIRECT_LAST_GOOD[endpoint] = dict(reading, observed_at_unix=int(observed))


def remember_direct_gpu_snapshot(snapshot: dict[str, Any]) -> None:
    try:
        taken = datetime.strptime(snapshot.get("collected_at_utc", ""), "%Y%m%dT%H%M%SZ")
    except (TypeError, ValueError):
        return
    taken_unix = taken.replace(tzinfo=timezone.utc).timestamp()
    for row in (snapshot.get("direct_gpu") or {}).get("nodes", []):
        remember_direct_gpu_reading(row, taken_unix - float(row.get("stale_seconds") or 0))


def direct_gpu_readings() -> dict[str, dict[str, Any]]:
    return dict(_DIRECT_LAST_GOOD)


def collect_direct_gpu(config: dict[str, Any]) -> dict[str, Any]:
    global _DIRECT_PROBE_POOL
    if not config.get("enabled", True):
        return {"enabled": False, "reachable": False, "nodes": []}
    nodes = config.get("nodes", [])
    if not nodes:
        return {"reachable": False, "error": "No direct GPU nodes configured", "nodes": []}

    # Without "wait_seconds" every probe is awaited, which is what a one-shot report needs.
    # With it, a probe still running after that long stays in the background; until it
    # returns, the node shows its last result: a reading (for at most "max_stale_seconds",
    # marked with its age) or the last failure. A node with "keep_last_seconds" goes further
    # and keeps showing its last reading through failed probes too, for that long.
    wait_seconds = config.get("wait_seconds")
    max_stale = float(config.get("max_stale_seconds", 300))
    if _DIRECT_PROBE_POOL is None:
        workers = max(len(nodes), int(config.get("max_workers", 4)), 1)
        _DIRECT_PROBE_POOL = concurrent.futures.ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="direct-gpu"
        )
    started = time.monotonic()
    endpoints = [f"{node['host']}:{int(node['port'])}" for node in nodes]
    for node, endpoint in zip(nodes, endpoints):
        if endpoint not in _DIRECT_PROBES:
            _DIRECT_PROBES[endpoint] = (started, _DIRECT_PROBE_POOL.submit(probe_direct_gpu_node, node))
    rows: list[dict[str, Any]] = []
    for node, endpoint in zip(nodes, endpoints):
        launched, future = _DIRECT_PROBES[endpoint]
        remaining = None if wait_seconds is None else max(0.0, float(wait_seconds) - (time.monotonic() - started))
        try:
            row = future.result(timeout=remaining)
        except concurrent.futures.TimeoutError:
            if not future.done():
                rows.append(shown_direct_gpu_row(node, endpoint, time.monotonic() - launched, max_stale))
                continue
            row = {"endpoint": endpoint, "ip": endpoint, "reachable": False, "error": "Probe failed: timed out"}
        except Exception as exc:  # A crashed probe must not take the other nodes down with it.
            row = {"endpoint": endpoint, "ip": endpoint, "reachable": False, "error": f"Probe failed: {exc}"}
        del _DIRECT_PROBES[endpoint]
        _DIRECT_LAST_RESULT[endpoint] = row
        if row.get("reachable"):
            _DIRECT_LAST_GOOD[endpoint] = row
            rows.append(row)
        else:
            rows.append(shown_direct_gpu_row(node, endpoint, None, max_stale))
    for index, node in enumerate(nodes):  # rows are still in node order here
        if node.get("keep_last_seconds"):
            rows[index] = dict(rows[index], keep_last_seconds=node["keep_last_seconds"])
    rows.sort(key=lambda row: row["endpoint"])
    reachable = [row for row in rows if row.get("reachable")]
    return {
        "reachable": bool(reachable),
        "error": "" if reachable else "No direct GPU node was reachable",
        "nodes": rows,
    }


WESTLAKE_COMMAND = r'''set -eu
squeue_bin="$(command -v squeue || true)"
sinfo_bin="$(command -v sinfo || true)"
if [ -z "$squeue_bin" ] && [ -x /soft/slurm/bin/squeue ]; then squeue_bin=/soft/slurm/bin/squeue; fi
if [ -z "$sinfo_bin" ] && [ -x /soft/slurm/bin/sinfo ]; then sinfo_bin=/soft/slurm/bin/sinfo; fi
if [ -z "$squeue_bin" ] || [ -z "$sinfo_bin" ]; then
    printf '%s\n' 'Slurm commands unavailable' >&2
    exit 127
fi
date -u +%Y-%m-%dT%H:%M:%SZ
hostname
printf '%s\n' '__SQUEUE__'
"$squeue_bin" -h -o '%i|%u|%j|%T|%M|%N|%b'
printf '%s\n' '__SINFO__'
"$sinfo_bin" -h -N -o '%N|%T|%G'
'''


def collect_westlake(config: dict[str, Any]) -> dict[str, Any]:
    if not config.get("enabled", True):
        return {"enabled": False, "reachable": False, "jobs": [], "nodes": []}
    result = run_command([*config["ssh"], WESTLAKE_COMMAND], timeout=45)
    if result.returncode:
        return {"reachable": False, "error": result.stderr.strip()[:1200]}
    lines = result.stdout.splitlines()
    try:
        queue_index = lines.index("__SQUEUE__")
        info_index = lines.index("__SINFO__")
    except ValueError:
        return {"reachable": False, "error": "Unexpected Slurm response"}
    jobs = []
    for line in lines[queue_index + 1 : info_index]:
        fields = line.split("|", 6)
        if len(fields) == 7:
            jobs.append(dict(zip(["id", "user", "name", "state", "elapsed", "nodes", "gres"], fields)))
    node_rows = []
    for line in lines[info_index + 1 :]:
        fields = line.split("|", 2)
        if len(fields) == 3:
            node_rows.append({"name": fields[0], "state": fields[1], "gres": fields[2]})
    return {
        "reachable": True,
        "remote_timestamp_utc": lines[0] if lines else "",
        "hostname": lines[1] if len(lines) > 1 else "",
        "jobs": jobs,
        "nodes": node_rows,
    }


def classify_node(node: dict[str, Any]) -> str:
    if not node.get("reachable"):
        return "unreachable"
    cards = node.get("cards", [])
    if any(card.get("utilization_percent", 0) >= 10 for card in cards):
        return "active"
    if node.get("device_processes") or any(card.get("memory_used_mib", 0) > 32 for card in cards):
        return "reserved"
    return "idle"


def summarize(snapshot: dict[str, Any]) -> dict[str, Any]:
    nodes = snapshot["lingchu"]["nodes"]
    reachable = [node for node in nodes if node.get("reachable")]
    cards = [card for node in reachable for card in node.get("cards", [])]
    active_cards = sum(card.get("utilization_percent", 0) >= 10 for card in cards)
    resident_cards = sum(card.get("memory_used_mib", 0) > 32 for card in cards)
    reserved_only_cards = sum(
        card.get("utilization_percent", 0) < 10 and card.get("memory_used_mib", 0) > 32
        for card in cards
    )
    gpu_nodes = snapshot.get("direct_gpu", {}).get("nodes", [])
    reachable_gpu_nodes = [node for node in gpu_nodes if node.get("reachable")]
    gpu_cards = [card for node in reachable_gpu_nodes for card in node.get("cards", [])]
    active_gpu_cards = sum(card.get("utilization_percent", 0) >= 10 for card in gpu_cards)
    resident_gpu_cards = sum(card.get("memory_used_mib", 0) > 32 for card in gpu_cards)
    reserved_only_gpu_cards = sum(
        card.get("utilization_percent", 0) < 10 and card.get("memory_used_mib", 0) > 32
        for card in gpu_cards
    )
    idle_gpu_cards = sum(
        card.get("utilization_percent", 0) < 10 and card.get("memory_used_mib", 0) <= 32
        for card in gpu_cards
    )
    idle_cards = sum(
        card.get("utilization_percent", 0) < 10 and card.get("memory_used_mib", 0) <= 32
        for card in cards
    )
    shared_filesystems: dict[str, dict[str, Any]] = {}
    for node in reachable:
        for filesystem in node.get("filesystems", []):
            if filesystem["mountpoint"] in node.get("shared_mountpoints", ["/mnt/data/task"]):
                shared_filesystems.setdefault(filesystem["filesystem"], filesystem)
    critical = [fs for fs in shared_filesystems.values() if fs["used_percent"] >= 95]
    westlake = snapshot["westlake"]
    return {
        "known_lingchu_nodes": len(nodes),
        "reachable_lingchu_nodes": len(reachable),
        "unreachable_lingchu_nodes": len(nodes) - len(reachable),
        "observed_hcu_cards": len(cards),
        "active_hcu_cards": active_cards,
        "resident_hcu_cards": resident_cards,
        "reserved_only_hcu_cards": reserved_only_cards,
        "idle_hcu_cards": idle_cards,
        "known_direct_gpu_nodes": len(gpu_nodes),
        "reachable_direct_gpu_nodes": len(reachable_gpu_nodes),
        "unreachable_direct_gpu_nodes": len(gpu_nodes) - len(reachable_gpu_nodes),
        "observed_gpu_cards": len(gpu_cards),
        "active_gpu_cards": active_gpu_cards,
        "resident_gpu_cards": resident_gpu_cards,
        "reserved_only_gpu_cards": reserved_only_gpu_cards,
        "idle_gpu_cards": idle_gpu_cards,
        "total_gpu_memory_used_mib": sum(card.get("memory_used_mib", 0) for card in gpu_cards),
        "total_gpu_memory_mib": sum(card.get("memory_total_mib", 0) for card in gpu_cards),
        "shared_filesystems": list(shared_filesystems.values()),
        "critical_shared_filesystems": critical,
        "westlake_reachable": bool(westlake.get("reachable")),
        "westlake_jobs": len(westlake.get("jobs", [])),
    }


def format_bytes(value: int) -> str:
    return f"{value / 2**30:.1f} GiB"


def node_task(node: dict[str, Any]) -> str:
    processes = {
        process.get("container") if process.get("container") not in (None, "host")
        else process.get("task_name", process.get("command", "Device process"))
        for process in node.get("device_processes", []) if process.get("task_name_available") is not False
    }
    if processes:
        return ", ".join(sorted(processes))
    if node.get("visible_tasks"):
        return ", ".join(task["name"] for task in node["visible_tasks"][:3])
    containers = [container["name"] for container in node.get("containers", [])]
    return ", ".join(containers[:2]) or "No active container"


def normalized_task_name(name: str) -> str:
    """Collapse per-rank container suffixes into one distributed task."""
    return re.sub(r"-r\d+$", "", name)


def device_index(process: dict[str, Any]) -> int | None:
    match = re.search(r"\d+", str(process.get("device_index", "")))
    return int(match.group()) if match else None


def aggregate_tasks(snapshot: dict[str, Any]) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = {}
    sources = (
        ("HCU", snapshot["lingchu"]["nodes"]),
        ("GPU", snapshot.get("direct_gpu", {}).get("nodes", [])),
    )
    for device_kind, nodes in sources:
        for node in nodes:
            if not node.get("reachable"):
                continue
            cards = {card["id"]: card for card in node.get("cards", [])}
            for process in node.get("device_processes", []):
                container = process.get("container")
                raw_name = (
                    str(container)
                    if container and container != "host"
                    else process.get("task_name") or f"host:{process.get('command', 'device-process')}"
                )
                if process.get("task_name_available") is False:
                    raw_name = f"{node['ip']} / Task names unavailable"
                name = normalized_task_name(raw_name)
                task = grouped.setdefault(
                    name,
                    {
                        "name": name,
                        "containers": set(),
                        "nodes": set(),
                        "device_kinds": set(),
                        "device_processes": 0,
                        "active_device_cards": 0,
                        "memory_used_mib": 0,
                        "max_utilization_percent": 0.0,
                        "process_ids": set(),
                        "active_devices": set(),
                    },
                )
                task["containers"].add(raw_name)
                task["nodes"].add(node["ip"])
                task["device_kinds"].add(device_kind)
                task["process_ids"].add((node["ip"], process.get("pid")))
                task["memory_used_mib"] += float(process.get("memory_used_mib", 0))
                index = device_index(process)
                utilization = float(cards.get(index, {}).get("utilization_percent", 0))
                task["max_utilization_percent"] = max(task["max_utilization_percent"], utilization)
                if utilization >= 10:
                    task["active_devices"].add((node["ip"], index))
    tasks = []
    for task in grouped.values():
        task["device_processes"] = len(task.pop("process_ids"))
        task["active_device_cards"] = len(task.pop("active_devices"))
        task["containers"] = sorted(task["containers"])
        task["nodes"] = sorted(task["nodes"])
        task["device_kinds"] = sorted(task["device_kinds"])
        task["active_hcu_cards"] = task["active_device_cards"]
        task["status"] = "computing" if task["active_device_cards"] else "vram-only"
        tasks.append(task)
    return sorted(
        tasks,
        key=lambda task: (
            task["status"] != "computing",
            -task["active_device_cards"],
            -task["device_processes"],
            task["name"],
        ),
    )


def render_markdown(snapshot: dict[str, Any]) -> str:
    summary = snapshot["summary"]
    lines = [
        "# Server Resource Report",
        "",
        f"Collected: {snapshot['collected_at_local']}",
        "",
        "## Summary",
        "",
        f"- Lingchu reachable: {summary['reachable_lingchu_nodes']}/{summary['known_lingchu_nodes']} nodes",
        f"- Observed HCU: {summary['observed_hcu_cards']} cards; active {summary['active_hcu_cards']}; VRAM-only {summary['reserved_only_hcu_cards']}; idle {summary['idle_hcu_cards']}",
        f"- Direct NVIDIA reachable: {summary['reachable_direct_gpu_nodes']}/{summary['known_direct_gpu_nodes']} nodes",
        f"- Observed GPU: {summary['observed_gpu_cards']} cards; active {summary['active_gpu_cards']}; VRAM-only {summary['reserved_only_gpu_cards']}; idle {summary['idle_gpu_cards']}",
        f"- Westlake: {'reachable' if summary['westlake_reachable'] else 'unreachable'}; {summary['westlake_jobs']} queued/running jobs",
    ]
    for filesystem in summary["critical_shared_filesystems"]:
        lines.append(
            f"- CRITICAL storage: `{filesystem['mountpoint']}` is {filesystem['used_percent']}% used, "
            f"{format_bytes(filesystem['available_bytes'])} available"
        )
    lines.extend(
        [
            "",
            "## Training And Device Tasks",
            "",
            "| Task | State | Devices | Nodes | Device processes | Computing devices | VRAM |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for task in snapshot.get("tasks", []):
        node_names = ", ".join(task["nodes"])
        lines.append(
            f"| `{task['name']}` | {task['status']} | {', '.join(task['device_kinds'])} | {node_names} | "
            f"{task['device_processes']} | {task['active_device_cards']} | {task['memory_used_mib'] / 1024:.1f} GiB |"
        )
    if not snapshot.get("tasks"):
        lines.append("| No device task observed | - | - | - | - | - | - |")
    lines.extend(
        [
            "",
            "## Lingchu",
            "",
            "| Node | State | HCU util | VRAM | CPU | RAM | Workload |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for node in snapshot["lingchu"]["nodes"]:
        if not node.get("reachable"):
            lines.append(f"| `{node['ip']}` | unreachable | - | - | - | - | {node.get('error', '')} |")
            continue
        cards = node.get("cards", [])
        util = [card.get("utilization_percent", 0) for card in cards]
        vram = [card.get("memory_used_mib", 0) / 1024 for card in cards]
        util_text = f"{min(util):.0f}-{max(util):.0f}%" if util else "-"
        vram_text = f"{min(vram):.1f}-{max(vram):.1f} GiB" if vram else "-"
        lines.append(
            f"| `{node['ip']}` | {classify_node(node)} | {util_text} | {vram_text} | "
            f"{node.get('cpu_busy_percent', 0):.1f}% | {node.get('ram_used_gib', 0):.1f}/{node.get('ram_total_gib', 0):.1f} GiB | "
            f"{node_task(node)} |"
        )
    lines.extend(
        [
            "",
            "## Direct NVIDIA Nodes",
            "",
            "| Endpoint | Hostname | State | GPU model | GPU util | VRAM | CPU | RAM | Workload |",
            "|---|---|---:|---|---:|---:|---:|---:|---|",
        ]
    )
    for node in snapshot.get("direct_gpu", {}).get("nodes", []):
        if not node.get("reachable"):
            lines.append(
                f"| `{node['endpoint']}` | - | unreachable | - | - | - | - | - | {node.get('error', '')} |"
            )
            continue
        cards = node.get("cards", [])
        util = [card.get("utilization_percent", 0) for card in cards]
        vram = [card.get("memory_used_mib", 0) / 1024 for card in cards]
        models = ", ".join(sorted({str(card.get("name", "GPU")) for card in cards})) or "-"
        util_text = f"{min(util):.0f}-{max(util):.0f}%" if util else "-"
        vram_text = f"{min(vram):.1f}-{max(vram):.1f} GiB" if vram else "-"
        lines.append(
            f"| `{node['endpoint']}` | `{node.get('hostname', '-')}` | {classify_node(node)} | {models} | "
            f"{util_text} | {vram_text} | {node.get('cpu_busy_percent', 0):.1f}% | "
            f"{node.get('ram_used_gib', 0):.1f}/{node.get('ram_total_gib', 0):.1f} GiB | {node_task(node)} |"
        )
    if not snapshot["westlake"].get("reachable"):
        lines.extend(["", "## Westlake", "", f"Unreachable: {snapshot['westlake'].get('error', '')}"])
    else:
        lines.extend(["", "## Westlake", "", "| Job | User | State | Time | Nodes | GRES |", "|---|---|---|---:|---|---|"])
        for job in snapshot["westlake"].get("jobs", []):
            lines.append(
                f"| `{job['id']}` {job['name']} | {job['user']} | {job['state']} | {job['elapsed']} | {job['nodes']} | {job['gres']} |"
            )
        if not snapshot["westlake"].get("jobs"):
            lines.append("| - | - | No queued or running jobs | - | - | - |")
    return "\n".join(lines) + "\n"


DASHBOARD_TEMPLATE_VERSION = "20261126.4"

# The page is a static shell: its script draws every figure from the snapshot
# embedded at the end, and redraws in place when the live service has a newer one.
DASHBOARD_TEMPLATE = r'''<!doctype html>
<html lang="en" data-theme="dark"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><link rel="icon" href="data:,">
<title>Server resource monitor</title>
<script>try{var t=localStorage.getItem('srm-theme')||'dark';if(t==='auto')t=matchMedia('(prefers-color-scheme: light)').matches?'light':'dark';document.documentElement.dataset.theme=t==='light'?'light':'dark'}catch(e){}</script>
<style>
:root{color-scheme:dark;--page:#0b0b0b;--surface:#191919;--surface-2:#222222;--line:#303030;--line-strong:#474747;--ring:rgba(255,255,255,.10);--text:#efefef;--text-2:#9c9c9c;--accent:#338ced;--meter-track:#12305c;--track:#303030;--seq-0:#262626;--seq-0-ink:#9c9c9c;--seq-1:#1757ac;--seq-2:#2370cd;--seq-3:#338ced;--seq-4:#6aabf1;--seq-5:#9dc8f7;--seq-1-ink:#fff;--seq-2-ink:#fff;--seq-3-ink:#fff;--seq-4-ink:#0b0b0b;--seq-5-ink:#0b0b0b;--part-strong:#6aabf1;--part-mid:#1757ac;--good:#0aac23;--warning:#fbb315;--serious:#f18a59;--critical:#dc3c3d;--critical-wash:rgba(220,60,61,.12);--warning-wash:rgba(251,179,21,.10);--shadow:none}
:root[data-theme="light"]{color-scheme:light;--page:#f9f9f9;--surface:#ffffff;--surface-2:#f3f3f3;--line:#e7e7e7;--line-strong:#c2c2c2;--ring:rgba(11,11,11,.10);--text:#191919;--text-2:#666666;--accent:#257de0;--meter-track:#cce3fd;--track:#e7e7e7;--seq-0:#efefef;--seq-0-ink:#666666;--seq-1:#84b9f3;--seq-2:#519ced;--seq-3:#257de0;--seq-4:#1b64be;--seq-5:#0e3d7e;--seq-1-ink:#0b0b0b;--seq-2-ink:#fff;--seq-3-ink:#fff;--seq-4-ink:#fff;--seq-5-ink:#fff;--part-strong:#1b64be;--part-mid:#84b9f3;--critical-wash:rgba(220,60,61,.08);--warning-wash:rgba(251,179,21,.14);--shadow:0 1px 2px rgba(11,11,11,.05)}
*{box-sizing:border-box}html{background:var(--page)}body{margin:0;background:var(--page);color:var(--text);font:13px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif;letter-spacing:0;-webkit-font-smoothing:antialiased}
button,input{font:inherit;letter-spacing:0;color:inherit}code,pre{font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
.sr-only{position:absolute;width:1px;height:1px;padding:0;margin:-1px;overflow:hidden;clip:rect(0,0,0,0);white-space:nowrap;border:0}[hidden]{display:none!important}
.ico{flex:none;width:14px;height:14px;display:inline-block;vertical-align:-2px}.ico.good{color:var(--good)}.ico.warning{color:var(--warning)}.ico.critical{color:var(--critical)}.ico.neutral{color:var(--text-2)}.ico.accent{color:var(--accent)}
.topbar{position:sticky;top:0;z-index:20;background:color-mix(in srgb,var(--page) 88%,transparent);backdrop-filter:blur(8px);-webkit-backdrop-filter:blur(8px);border-bottom:1px solid var(--line)}
.topbar-inner{max-width:1720px;margin:auto;padding:12px 24px;display:flex;align-items:center;justify-content:space-between;gap:20px}
.kicker{margin:0;color:var(--text-2);font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.04em}h1{font-size:18px;line-height:1.25;margin:1px 0 0;font-weight:650}
.live-panel{display:flex;align-items:center;gap:14px;min-width:0}.live-text{display:flex;flex-direction:column;align-items:flex-end;min-width:0}
.sync{display:inline-flex;align-items:center;gap:7px;font-weight:600;white-space:nowrap}.sync .ico{width:10px;height:10px;vertical-align:0}.snapshot-time{color:var(--text-2);font-size:11px;font-variant-numeric:tabular-nums;white-space:nowrap}
.ghost{border:1px solid var(--line);border-radius:6px;background:var(--surface);padding:5px 10px;cursor:pointer;color:var(--text-2);white-space:nowrap}.ghost:hover{color:var(--text);border-color:var(--line-strong)}a.ghost{text-decoration:none;display:inline-flex;align-items:center}
button:focus-visible,input:focus-visible,.node-main:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
main{max-width:1720px;margin:auto;padding:18px 24px 48px}
.alerts{margin:0 0 12px;background:var(--surface);border:1px solid var(--ring);border-left:3px solid var(--critical);border-radius:8px;box-shadow:var(--shadow);overflow:hidden}.alerts.warning{border-left-color:var(--warning)}.alert{display:flex;align-items:flex-start;gap:9px;padding:8px 12px;border-bottom:1px solid var(--line)}.alert:last-child{border-bottom:0}.alert .ico{margin-top:2px}.alert strong{font-weight:600}.alert span{color:var(--text-2);overflow-wrap:anywhere}
.metrics{display:grid;grid-template-columns:.78fr 1.3fr 1.3fr .78fr 1.3fr 1.3fr 1.15fr;gap:10px}.gpu-off .metrics{grid-template-columns:.78fr 1.3fr 1.3fr 1.15fr}.storage-off .metrics{grid-template-columns:.78fr 1.3fr 1.3fr .78fr 1.3fr 1.3fr}.gpu-off.storage-off .metrics{grid-template-columns:.78fr 1.3fr 1.3fr}
.metric{position:relative;container-type:inline-size;background:var(--surface);border:1px solid var(--ring);border-radius:8px;padding:12px 14px 13px;min-width:0;box-shadow:var(--shadow)}
.metric>span{display:block;color:var(--text-2);font-size:12px;font-weight:500}
.metric strong{display:block;margin-top:2px;font-size:26px;line-height:1.15;font-weight:650}.metric strong em{font-style:normal;font-size:14px;font-weight:500;color:var(--text-2)}
.metric small{display:flex;flex-wrap:wrap;align-items:center;gap:4px 10px;margin-top:7px;color:var(--text-2);font-size:11px;font-variant-numeric:tabular-nums}.metric small b{font-weight:600;color:var(--text)}
.key{display:inline-flex;align-items:center;gap:5px;white-space:nowrap}.swatch{width:8px;height:8px;border-radius:2px;flex:none}
.seg{display:flex;gap:2px;height:8px;margin-top:9px}.seg i{display:block;height:100%;border-radius:4px;min-width:3px}.seg .p-active,.swatch.p-active{background:var(--part-strong)}.seg .p-reserved,.swatch.p-reserved{background:var(--part-mid)}.seg .p-idle,.swatch.p-idle{background:var(--track)}.seg.none{background:var(--track);border-radius:4px}
.meter{height:6px;border-radius:3px;background:var(--meter-track);overflow:hidden}.meter i{display:block;height:100%;border-radius:3px;background:var(--accent)}.meter.warning{background:color-mix(in srgb,var(--warning) 22%,var(--surface))}.meter.warning i{background:var(--warning)}.meter.critical{background:color-mix(in srgb,var(--critical) 22%,var(--surface))}.meter.critical i{background:var(--critical)}.metric .meter{margin-top:10px;height:8px;border-radius:4px}.metric .meter i{border-radius:4px}
.spark{position:absolute;top:8px;right:12px;margin:0;display:flex;align-items:center;gap:7px}.spark svg{display:block;width:88px;height:22px;overflow:visible;cursor:crosshair}.spark figcaption{order:-1;color:var(--text-2);font-size:10px;white-space:nowrap}.spark .trace{fill:none;stroke:var(--line-strong);stroke-width:1.5;stroke-linejoin:round;stroke-linecap:round}.spark .now{fill:var(--accent);stroke:var(--surface);stroke-width:2}.spark .probe{fill:var(--text);stroke:var(--surface);stroke-width:2}
.section{margin-top:22px}.section-head{display:flex;align-items:flex-end;justify-content:space-between;gap:16px;margin-bottom:9px}h2{font-size:15px;line-height:1.3;margin:0;font-weight:650}.section-copy{margin:1px 0 0;color:var(--text-2);font-size:12px}.section-count{color:var(--text-2);font-size:12px;white-space:nowrap;font-variant-numeric:tabular-nums}
.node-tools{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;margin-bottom:9px}.segmented{display:inline-flex;padding:2px;border:1px solid var(--line);border-radius:7px;background:var(--surface)}.filter-button{border:0;border-radius:5px;padding:5px 10px;background:transparent;color:var(--text-2);cursor:pointer;white-space:nowrap}.filter-button b{font-weight:500;margin-left:4px;font-variant-numeric:tabular-nums;opacity:.75}.filter-button:hover{color:var(--text);background:var(--surface-2)}.filter-button[aria-pressed="true"]{background:var(--text);color:var(--page)}
.search{display:flex;align-items:center;min-width:240px}.search input{width:100%;height:32px;border:1px solid var(--line);border-radius:7px;background:var(--surface);color:var(--text);padding:0 10px}.search input::placeholder{color:var(--text-2)}
.legend{display:flex;flex-wrap:wrap;align-items:center;gap:6px 18px;margin:0 0 9px;color:var(--text-2);font-size:11px}.legend-scale{display:inline-flex;align-items:center;gap:6px}.legend-scale ol{display:inline-flex;gap:2px;list-style:none;margin:0;padding:0}.legend-scale li{min-width:38px;padding:1px 0;border-radius:3px;text-align:center;font-size:10px;font-variant-numeric:tabular-nums}.legend .vkey{display:inline-block;width:26px;height:4px;border-radius:2px;background:linear-gradient(90deg,var(--text-2) 62%,var(--line-strong) 62%)}
.fleet{background:var(--surface);border:1px solid var(--ring);border-radius:8px;box-shadow:var(--shadow);overflow:hidden}
.fleet-cols,.node-main{display:grid;grid-template-columns:minmax(188px,1fr) 330px minmax(150px,.8fr) 100px minmax(200px,1.5fr) 28px;align-items:center;column-gap:18px;padding:9px 14px}
.fleet-cols{padding-top:7px;padding-bottom:7px;border-bottom:1px solid var(--line);color:var(--text-2);font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.03em}
.fleet-group{padding:7px 14px;background:var(--surface-2);border-bottom:1px solid var(--line);color:var(--text-2);font-size:11px;font-weight:600}.fleet-group .ico{margin-right:5px}.fleet-group span{font-weight:400}
.node{border-bottom:1px solid var(--line)}.node:last-child{border-bottom:0}.node-main{cursor:pointer}.node-main:hover{background:var(--surface-2)}.node[data-state="unreachable"] .node-main{box-shadow:inset 3px 0 0 var(--critical)}.node[data-state="pending"] .node-main{box-shadow:inset 3px 0 0 var(--warning)}.lag{display:inline-flex;flex:none}.node[data-kept] .tiles,.node[data-kept] .node-vram,.node[data-kept] .node-env{opacity:.5}
.node-name{display:flex;align-items:center;gap:7px;min-width:0}.node-name strong{font-size:14px;font-weight:650;font-variant-numeric:tabular-nums;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.role{flex:none;padding:0 6px;border:1px solid var(--line-strong);border-radius:999px;color:var(--text-2);font-size:10px;line-height:15px;text-transform:uppercase;letter-spacing:.03em}
.node-sub{margin-top:2px;padding-left:21px;color:var(--text-2);font-size:11px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.tiles{display:flex;flex-wrap:wrap;gap:3px}.tile{position:relative;width:38px;height:38px;border-radius:5px;background:var(--seq-0);color:var(--seq-0-ink);display:flex;align-items:flex-start;justify-content:center;padding-top:7px;font-style:normal}.tile b{font-size:13px;font-weight:650;font-variant-numeric:tabular-nums;line-height:1}.tile i{position:absolute;left:5px;right:5px;bottom:5px;height:4px;border-radius:2px;background:color-mix(in srgb,currentColor 26%,transparent);overflow:hidden}.tile i::after{content:'';display:block;height:100%;width:var(--v,0%);border-radius:2px;background:currentColor}
.tile.s1{background:var(--seq-1);color:var(--seq-1-ink)}.tile.s2{background:var(--seq-2);color:var(--seq-2-ink)}.tile.s3{background:var(--seq-3);color:var(--seq-3-ink)}.tile.s4{background:var(--seq-4);color:var(--seq-4-ink)}.tile.s5{background:var(--seq-5);color:var(--seq-5-ink)}.tile:hover,.tile.hot{outline:2px solid var(--text);outline-offset:1px}
.legend-scale li.s0{background:var(--seq-0);color:var(--seq-0-ink)}.legend-scale li.s1{background:var(--seq-1);color:var(--seq-1-ink)}.legend-scale li.s2{background:var(--seq-2);color:var(--seq-2-ink)}.legend-scale li.s3{background:var(--seq-3);color:var(--seq-3-ink)}.legend-scale li.s4{background:var(--seq-4);color:var(--seq-4-ink)}.legend-scale li.s5{background:var(--seq-5);color:var(--seq-5-ink)}
.fig{font-variant-numeric:tabular-nums;white-space:nowrap}.fig em{font-style:normal;color:var(--text-2)}.node-vram .row{display:flex;justify-content:space-between;gap:8px;margin-bottom:5px}.node-env{font-variant-numeric:tabular-nums;white-space:nowrap}.node-env div+div,.node-work div+div{margin-top:2px;color:var(--text-2);font-size:11px}
.node-work{min-width:0}.node-work div{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.node-work div+div{font-variant-numeric:tabular-nums}
.node-issue{grid-column:2/6;display:flex;align-items:baseline;gap:8px;min-width:0}.node-issue strong{font-weight:600;white-space:nowrap}.node-issue span{color:var(--text-2);font-size:11px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.node-toggle{width:26px;height:26px;border:0;border-radius:5px;background:transparent;color:var(--text-2);cursor:pointer;display:grid;place-items:center}.node-toggle svg{width:14px;height:14px;transition:transform .12s}.node-toggle[aria-expanded="true"] svg{transform:rotate(90deg)}
.node-detail{display:grid;grid-template-columns:minmax(0,1.7fr) minmax(260px,1fr);gap:18px;padding:4px 14px 16px 35px;background:var(--surface)}.node-detail h3{margin:10px 0 6px;color:var(--text-2);font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.03em}.node-detail pre{margin:0;padding:9px 10px;border:1px solid var(--line);border-radius:6px;background:var(--surface-2);font-size:11px;white-space:pre-wrap;overflow-wrap:anywhere}
.note{margin:6px 0 0;color:var(--text-2);font-size:11px}.plain-list{list-style:none;margin:0;padding:0}.plain-list li{padding:5px 0;border-bottom:1px solid var(--line);overflow-wrap:anywhere}.plain-list li:last-child{border-bottom:0}.plain-list small{display:block;color:var(--text-2);font-size:11px;font-variant-numeric:tabular-nums}.fs-row{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:2px 10px;align-items:baseline}.fs-row .meter{grid-column:1/-1;margin-top:3px}
.table-wrap{max-width:100%;overflow:auto;border:1px solid var(--ring);border-radius:8px;background:var(--surface);box-shadow:var(--shadow)}.table-scroll{max-height:430px}.node-detail .table-wrap{border-color:var(--line);box-shadow:none}
table{width:100%;border-collapse:collapse}th,td{padding:7px 12px;text-align:left;border-bottom:1px solid var(--line);vertical-align:top}tr:last-child td{border-bottom:0}th{position:sticky;top:0;z-index:1;background:var(--surface);color:var(--text-2);font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.03em;white-space:nowrap}td{font-size:12px}td.num,th.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}td.wrap{overflow-wrap:break-word;min-width:150px}td .sub{display:block;color:var(--text-2);font-size:11px}.state{display:inline-flex;align-items:center;gap:6px;white-space:nowrap}.util-cell{display:flex;align-items:center;justify-content:flex-end;gap:8px}.util-cell .meter{width:56px}
.jobs-table{min-width:720px}.node-table{min-width:360px}.task-table{min-width:860px}.bad{color:var(--text)}.empty{padding:18px;border:1px dashed var(--line-strong);border-radius:8px;color:var(--text-2);text-align:center}
.state-summary{display:flex;flex-wrap:wrap;gap:7px;margin:0 0 10px}.state-chip{padding:3px 8px;border:1px solid var(--line);border-radius:999px;background:var(--surface);color:var(--text-2);font-size:11px}.state-chip strong{color:var(--text);font-variant-numeric:tabular-nums}
.westlake-grid{display:grid;grid-template-columns:minmax(0,2fr) minmax(340px,1fr);gap:12px}.westlake-grid>div{min-width:0}.subsection-title{margin:0 0 6px;font-size:11px;color:var(--text-2);font-weight:600;text-transform:uppercase;letter-spacing:.03em}
.fleet-section{margin-top:12px}.fleet-section:first-of-type{margin-top:0}.sub-head{display:flex;align-items:baseline;justify-content:space-between;gap:12px;margin:0 2px 6px}.sub-head .subsection-title{margin:0}
.tip{position:fixed;z-index:50;pointer-events:none;max-width:300px;padding:9px 11px;border:1px solid var(--line-strong);border-radius:7px;background:var(--surface-2);color:var(--text);box-shadow:0 6px 24px rgba(0,0,0,.35);font-size:12px}.tip h4{margin:0 0 5px;font-size:11px;font-weight:600;color:var(--text-2)}.tip dl{display:grid;grid-template-columns:auto auto;gap:2px 14px;margin:0}.tip dt{color:var(--text-2)}.tip dd{margin:0;text-align:right;font-weight:600;font-variant-numeric:tabular-nums}.tip p{margin:6px 0 0;color:var(--text-2);overflow-wrap:anywhere}
.foot{margin-top:26px;color:var(--text-2);font-size:11px}
@container (max-width:240px){.spark figcaption{display:none}}
@container (max-width:196px){.spark{display:none}}
@media(max-width:1520px){.metrics{grid-template-columns:.78fr 1.3fr 1.3fr 1.15fr}.storage-off .metrics,.gpu-off.storage-off .metrics{grid-template-columns:.78fr 1.3fr 1.3fr}.metric.storage{grid-column:4;grid-row:1/span 2}.gpu-off .metric.storage{grid-row:auto}}
@media(max-width:1280px){.fleet-cols,.node-main{grid-template-columns:minmax(170px,1fr) 330px minmax(140px,.8fr) minmax(180px,1.3fr) 28px}.fleet-cols .c-env,.node-env{display:none}.node-issue{grid-column:2/5}.node-detail{grid-template-columns:minmax(0,1fr);gap:4px}}
@media(max-width:1000px){.westlake-grid{grid-template-columns:1fr}.fleet-cols{display:none}.node-main{grid-template-columns:minmax(0,1fr) 28px;row-gap:9px}.node-id{grid-column:1;grid-row:1}.node-toggle{grid-column:2;grid-row:1}.tiles,.node-vram,.node-work,.node-issue{grid-column:1/-1}.node-issue{flex-direction:column;gap:2px}.node-issue span{white-space:normal}.node-detail{grid-template-columns:1fr;padding-left:14px}.live-text{align-items:flex-start}}
@media(max-width:820px){.metrics,.gpu-off .metrics,.storage-off .metrics,.gpu-off.storage-off .metrics{grid-template-columns:repeat(2,minmax(0,1fr))}.metric.storage{grid-column:1/-1;grid-row:auto}}
@media(max-width:640px){main{padding:14px 12px 36px}.topbar-inner{padding:10px 12px;flex-direction:column;align-items:flex-start;gap:8px}.live-panel{width:100%;justify-content:space-between}.spark{display:none}.segmented{width:100%;overflow-x:auto}.search{min-width:0;width:100%}.metric strong{font-size:22px}}
@media(prefers-reduced-motion:reduce){*{transition:none!important}}
@media(forced-colors:active){.tile,.seg i,.meter i{forced-color-adjust:none}}
</style></head>
<body>
<header class="topbar"><div class="topbar-inner">
<div><p class="kicker">GenieDrive infrastructure</p><h1>Compute operations</h1></div>
<div class="live-panel"><div class="live-text"><span id="sync-status" class="sync">Static snapshot</span><span id="snapshot-time" class="snapshot-time"></span></div><a id="usage-link" class="ghost" href="/usage" hidden>Usage</a><button id="theme-toggle" class="ghost" type="button">Theme</button></div>
</div></header>
<main>
<div id="alerts" class="alerts" role="status" aria-live="polite" hidden></div>
<section class="metrics" aria-label="Fleet summary">
<article class="metric"><span>HCU fleet</span><div data-kpi="hcu-nodes"></div></article>
<article class="metric"><span>HCU computing</span><div data-kpi="hcu-cards"></div></article>
<article class="metric"><span>HCU VRAM</span><div data-kpi="hcu-vram"></div></article>
<article class="metric"__GPU_HIDDEN__><span>Direct GPU fleet</span><div data-kpi="gpu-nodes"></div></article>
<article class="metric"__GPU_HIDDEN__><span>GPU computing</span><div data-kpi="gpu-cards"></div></article>
<article class="metric"__GPU_HIDDEN__><span>GPU VRAM</span><div data-kpi="gpu-vram"></div></article>
<article class="metric storage" hidden><span>Shared storage</span><div data-kpi="storage"></div></article>
</section>
<section class="section" aria-labelledby="devices-title">
<div class="section-head"><div><h2 id="devices-title">Nodes and devices</h2><p class="section-copy">One tile per device: the number is utilization %, the bar underneath is VRAM in use</p></div><span id="node-count" class="section-count"></span></div>
<div class="node-tools">
<div class="segmented" role="group" aria-label="Filter nodes by state">
<button class="filter-button" type="button" data-filter="all" aria-pressed="true">All</button>
<button class="filter-button" type="button" data-filter="active" aria-pressed="false">Computing</button>
<button class="filter-button" type="button" data-filter="reserved" aria-pressed="false">VRAM only</button>
<button class="filter-button" type="button" data-filter="idle" aria-pressed="false">Idle</button>
<button class="filter-button" type="button" data-filter="unreachable" aria-pressed="false">Unreachable</button>
</div>
<label class="search"><span class="sr-only">Search nodes</span><input id="node-search" type="search" placeholder="Search node or workload" autocomplete="off"></label>
</div>
<div class="legend" aria-label="How to read the device tiles">
<span class="legend-scale">Utilization %<ol><li class="s0">&lt;10</li><li class="s1">10+</li><li class="s2">30+</li><li class="s3">50+</li><li class="s4">70+</li><li class="s5">90+</li></ol></span>
<span class="key"><span class="vkey"></span>VRAM in use</span>
<span class="key" data-legend-state="active"></span><span class="key" data-legend-state="reserved"></span><span class="key" data-legend-state="idle"></span><span class="key" data-legend-state="unreachable"></span>
</div>
<section class="fleet-section" aria-labelledby="nodes-title">
<div class="sub-head"><h3 id="nodes-title" class="subsection-title">HCU nodes</h3><span id="hcu-node-count" class="section-count"></span></div>
<div id="node-grid" class="fleet"></div>
</section>
<section class="fleet-section" aria-labelledby="gpu-nodes-title"__GPU_HIDDEN__>
<div class="sub-head"><h3 id="gpu-nodes-title" class="subsection-title">Direct NVIDIA nodes</h3><span id="gpu-node-count" class="section-count"></span></div>
<div id="gpu-node-grid" class="fleet"></div>
</section>
</section>
<section class="section" aria-labelledby="tasks-title">
<div class="section-head"><div><h2 id="tasks-title">Training and device tasks</h2><p id="task-scope" class="section-copy"></p></div><span id="task-count" class="section-count"></span></div>
<div id="task-grid"></div>
</section>
<section class="section" aria-labelledby="westlake-title"__WESTLAKE_HIDDEN__>
<div class="section-head"><div><h2 id="westlake-title">Westlake Slurm</h2><p class="section-copy">Scheduler queue and allocation</p></div><span id="westlake-count" class="section-count"></span></div>
<div id="westlake-states" class="state-summary"></div>
<div class="westlake-grid">
<div><h3 class="subsection-title">Jobs</h3><div class="table-wrap table-scroll"><table class="jobs-table"><thead><tr><th>Job</th><th>User</th><th>State</th><th>Elapsed</th><th>Nodes</th><th>GRES</th></tr></thead><tbody id="westlake-jobs"></tbody></table></div></div>
<div><h3 class="subsection-title">Nodes</h3><div class="table-wrap table-scroll"><table class="node-table"><thead><tr><th>Node</th><th>State</th><th>GRES</th></tr></thead><tbody id="westlake-nodes"></tbody></table></div></div>
</div>
</section>
<p class="foot">Read-only probes. A device counts as computing at 10% utilization or more; VRAM only means memory is in use below that. Select a node for per-device figures, processes and filesystems.</p>
</main>
<div id="tip" class="tip" role="tooltip" hidden></div>
<script id="snapshot-data" type="application/json">__SNAPSHOT_JSON__</script>
<script>
(() => {
'use strict';
const TEMPLATE_VERSION = '__TEMPLATE_VERSION__';
const DELAYED_SECONDS = 180, STALE_SECONDS = 600, SLOW_PROBE_SECONDS = 45, HISTORY_WINDOW_MS = 60 * 60 * 1000;
const $ = (selector, root = document) => root.querySelector(selector);
const esc = v => String(v ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let snapshot = JSON.parse($('#snapshot-data').textContent);

const ICONS = {
  dot: '<circle cx="8" cy="8" r="5" fill="currentColor"/>',
  half: '<circle cx="8" cy="8" r="5" fill="none" stroke="currentColor" stroke-width="1.6"/><path d="M8 3a5 5 0 0 0 0 10z" fill="currentColor"/>',
  ring: '<circle cx="8" cy="8" r="5" fill="none" stroke="currentColor" stroke-width="1.6"/>',
  x: '<circle cx="8" cy="8" r="7" fill="currentColor"/><path d="M5.6 5.6l4.8 4.8m0-4.8l-4.8 4.8" stroke="#fff" stroke-width="1.6" stroke-linecap="round"/>',
  warn: '<path d="M8 1.5 15.2 14H.8z" fill="currentColor"/><path d="M8 6.2v3.6" stroke="#0b0b0b" stroke-width="1.6" stroke-linecap="round"/><circle cx="8" cy="11.9" r=".9" fill="#0b0b0b"/>',
  check: '<circle cx="8" cy="8" r="7" fill="currentColor"/><path d="M4.8 8.3l2.2 2.2 4.2-4.7" fill="none" stroke="#fff" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>',
};
const icon = (name, tone) => `<svg class="ico ${tone || ''}" viewBox="0 0 16 16" aria-hidden="true">${ICONS[name]}</svg>`;
const CHEVRON = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M6 3.5 10.5 8 6 12.5" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>';
const STATES = {
  active: {label: 'Computing', icon: 'dot', tone: 'accent'},
  reserved: {label: 'VRAM only', icon: 'half', tone: 'accent'},
  idle: {label: 'Idle', icon: 'ring', tone: 'neutral'},
  unreachable: {label: 'Unreachable', icon: 'x', tone: 'critical'},
  pending: {label: 'Waiting for probe', icon: 'warn', tone: 'warning'},
};

const num = (v, fallback = 0) => { const n = Number(v); return v === null || v === undefined || v === '' || !Number.isFinite(n) ? fallback : n; };
const known = v => v !== null && v !== undefined && v !== '' && Number.isFinite(Number(v));
const fmtInt = v => Math.round(num(v)).toLocaleString('en-US');
const fmtGiB = mib => { const g = num(mib) / 1024; return g >= 100 ? fmtInt(g) : g.toFixed(1); };
const fmtBytes = bytes => { let v = num(bytes), i = 0; const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB', 'PiB']; while (v >= 1024 && i < units.length - 1) { v /= 1024; i += 1; } return `${v >= 100 || i === 0 ? Math.round(v) : v.toFixed(1)} ${units[i]}`; };
const fmtPower = watts => watts >= 1000 ? `${(watts / 1000).toFixed(1)} kW` : `${Math.round(watts)} W`;
const fmtAge = seconds => { const s = Math.max(0, seconds); if (s < 90) return `${Math.round(s)} s`; if (s < 3600) return `${Math.round(s / 60)} min`; return `${Math.floor(s / 3600)} h ${Math.round((s % 3600) / 60)} min`; };
const fmtMoment = unix => new Date(num(unix) * 1000).toLocaleString([], {month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit', hour12: false});
const fmtClock = ms => new Date(ms).toLocaleTimeString([], {hour: '2-digit', minute: '2-digit', hour12: false});
const parseUtc = stamp => { const m = /^(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})Z$/.exec(stamp || ''); return m ? Date.UTC(+m[1], +m[2] - 1, +m[3], +m[4], +m[5], +m[6]) : NaN; };
const plural = (count, word) => `${count} ${word}${count === 1 ? '' : 's'}`;

const hcuNodes = () => (snapshot.lingchu && snapshot.lingchu.nodes) || [];
const gpuEnabled = () => !snapshot.direct_gpu || snapshot.direct_gpu.enabled !== false;
const gpuNodes = () => (snapshot.direct_gpu && snapshot.direct_gpu.nodes) || [];
const westlake = () => snapshot.westlake || {};
const cardState = card => num(card.utilization_percent) >= 10 ? 'active' : (num(card.memory_used_mib) > 32 ? 'reserved' : 'idle');
const utilStep = u => u < 10 ? 0 : u < 30 ? 1 : u < 50 ? 2 : u < 70 ? 3 : u < 90 ? 4 : 5;
const vramPercent = card => Math.max(0, Math.min(100, known(card.memory_total_mib) && num(card.memory_total_mib) > 0 ? 100 * num(card.memory_used_mib) / num(card.memory_total_mib) : num(card.vram_percent)));
const isKept = n => Boolean(n.reachable && n.kept);
const isSlow = n => Boolean(n.reachable) && !n.kept && !known(n.keep_last_seconds) && (num(n.probe_seconds) >= SLOW_PROBE_SECONDS || num(n.stale_seconds) >= SLOW_PROBE_SECONDS);
function nodeState(n) {
  if (!n.reachable) return n.pending ? 'pending' : 'unreachable';
  const cards = n.cards || [];
  if (cards.some(card => num(card.utilization_percent) >= 10)) return 'active';
  if ((n.device_processes || []).length || cards.some(card => num(card.memory_used_mib) > 32)) return 'reserved';
  return 'idle';
}
function cardCounts(nodes) {
  const counts = {active: 0, reserved: 0, idle: 0, total: 0, used: 0, capacity: 0};
  for (const n of nodes) {
    if (!n.reachable) continue;
    for (const card of n.cards || []) { counts[cardState(card)] += 1; counts.total += 1; counts.used += num(card.memory_used_mib); counts.capacity += num(card.memory_total_mib); }
  }
  return counts;
}
function lastLine(text, limit) {
  const line = String(text || '').split('\n').map(part => part.trim()).filter(Boolean).pop() || 'No error text reported';
  return line.length > limit ? `${line.slice(0, limit - 1)}…` : line.replace(/[.\s]+$/, '');
}
function shortError(error) {
  const text = String(error || '').trim();
  let m;
  if ((m = /timed out after (\d+) seconds/.exec(text))) return `Probe timed out after ${m[1]} s`;
  if (/Permission denied/i.test(text)) return 'Permission denied (SSH key not accepted)';
  if (/Host key verification failed/i.test(text)) return 'Host key verification failed';
  if (/Connection refused/i.test(text)) return 'Connection refused';
  if (/Connection reset|kex_exchange_identification/i.test(text)) return 'Connection reset during SSH handshake';
  if (/No route to host|Network is unreachable/i.test(text)) return 'Network unreachable';
  if (/timed out/i.test(text)) return 'Connection timed out';
  if (/No result returned by hub probe/i.test(text)) return 'No result from the hub probe';
  const line = text.split('\n').map(part => part.trim()).filter(Boolean).pop() || 'No error text reported';
  return line.length > 96 ? `${line.slice(0, 93)}…` : line;
}

function failureText(n) {
  const brief = shortError(n.error);
  if (n.pending || !(num(n.attempts) > 1)) return brief;
  const spent = known(n.probe_seconds) ? ` over ${Math.round(num(n.probe_seconds))} s` : '';
  return `${brief.replace(/ after \d+ s$/, '')} · ${num(n.attempts)} attempts${spent}`;
}
const lastSeenText = n => known(n.last_seen_unix) ? `No reading since ${fmtMoment(n.last_seen_unix)}` : '';

const ui = {filter: 'all', query: '', open: new Set(), history: []};
const live = {mode: location.protocol === 'file:' ? 'static' : 'connecting', status: null, failures: 0, everOk: false, refreshing: false, timer: 0};
const nodeIndex = new Map();
const sparkIndex = new Map();
try { ui.filter = sessionStorage.getItem('nodeFilter') || 'all'; ui.query = sessionStorage.getItem('nodeSearch') || ''; } catch (error) {}

/* ---------- summary tiles ---------- */
function setKpi(name, body, hidden = false) {
  const slot = $(`[data-kpi="${name}"]`);
  if (!slot) return;
  slot.innerHTML = body;
  slot.closest('.metric').hidden = hidden;
}
function fleetKpi(name, nodes, hidden) {
  const total = nodes.length, up = nodes.filter(n => n.reachable).length;
  const down = nodes.filter(n => !n.reachable && !n.pending).length;
  const slow = nodes.filter(n => (!n.reachable && n.pending) || isSlow(n)).length;
  const note = !total ? `${icon('ring', 'neutral')}none configured`
    : down ? `${icon('x', 'critical')}<b>${down}</b> unreachable${slow ? ` · ${slow} slow` : ''}`
    : slow ? `${icon('warn', 'warning')}<b>${slow}</b> slow to respond`
    : nodes.some(isKept) ? `${icon('ring', 'neutral')}<b>${nodes.filter(isKept).length}</b> on last reading`
    : `${icon('check', 'good')}all reachable`;
  setKpi(name, `<strong>${up}<em>/${total}</em></strong><small><span class="key">${note}</span></small>`, hidden);
}
function partsKey(counts) {
  return [['active', 'computing'], ['reserved', 'VRAM only'], ['idle', 'idle']]
    .map(([part, label]) => `<span class="key"><i class="swatch p-${part}"></i><b>${counts[part]}</b> ${label}</span>`).join('');
}
function cardsKpi(name, counts, deviceLabel, sparkKey, hidden) {
  const parts = ['active', 'reserved', 'idle'].filter(part => counts[part] > 0);
  const bar = parts.length
    ? `<div class="seg" role="img" aria-label="${counts.active} computing, ${counts.reserved} VRAM only, ${counts.idle} idle">${parts.map(part => `<i class="p-${part}" style="flex:${counts[part]} 1 0"></i>`).join('')}</div>`
    : '<div class="seg none"></div>';
  setKpi(name, `<strong>${counts.active}<em> of ${counts.total}</em></strong>${bar}<small>${partsKey(counts)}</small>${sparkline(sparkKey, `${deviceLabel} devices computing`, point => point[`${sparkKey}_active`], point => point[`${sparkKey}_total`], v => `${Math.round(v)} computing`)}`, hidden);
}
function vramKpi(name, used, capacity, sparkKey, hidden) {
  if (!(capacity > 0)) { setKpi(name, '<strong>–</strong><small><span>no device reporting</span></small>', hidden); return; }
  const pct = 100 * used / capacity;
  setKpi(name, `<strong>${fmtGiB(used)}<em> / ${fmtGiB(capacity)} GiB</em></strong><div class="meter" role="img" aria-label="${Math.round(pct)}% of VRAM in use"><i style="width:${pct.toFixed(1)}%"></i></div><small><span><b>${Math.round(pct)}%</b> in use</span><span>${fmtGiB(capacity - used)} GiB free</span></small>${sparkline(`${sparkKey}_vram`, 'VRAM in use', point => point[`${sparkKey}_vram_used_mib`], point => point[`${sparkKey}_vram_total_mib`], v => `${fmtGiB(v)} GiB`)}`, hidden);
}
function storageKpi() {
  const list = ((snapshot.summary || {}).shared_filesystems || []).slice().sort((a, b) => num(b.used_percent) - num(a.used_percent));
  document.body.classList.toggle('storage-off', !list.length);
  if (!list.length) { setKpi('storage', '', true); return; }
  const fs = list[0], pct = num(fs.used_percent), level = pct >= 95 ? 'critical' : pct >= 85 ? 'warning' : '';
  const flag = level ? icon(level === 'critical' ? 'x' : 'warn', level) : '';
  setKpi('storage', `<strong>${pct}%<em> used</em></strong><div class="meter ${level}" role="img" aria-label="${pct}% of shared storage used"><i style="width:${Math.min(100, pct)}%"></i></div><small><span class="key">${flag}<b>${fmtBytes(fs.available_bytes)}</b> free of ${fmtBytes(fs.total_bytes)}</span>${list.length > 1 ? `<span>+${list.length - 1} more</span>` : ''}</small><small title="${esc(fs.mountpoint)}">${esc(fs.mountpoint)}</small>`);
}
function renderKpis() {
  const hcu = hcuNodes(), gpu = gpuNodes(), hideGpu = !gpuEnabled();
  const hcuCounts = cardCounts(hcu), gpuCounts = cardCounts(gpu);
  document.body.classList.toggle('gpu-off', hideGpu);
  fleetKpi('hcu-nodes', hcu, false);
  cardsKpi('hcu-cards', hcuCounts, 'HCU', 'hcu', false);
  vramKpi('hcu-vram', hcuCounts.used, hcuCounts.capacity, 'hcu', false);
  fleetKpi('gpu-nodes', gpu, hideGpu);
  cardsKpi('gpu-cards', gpuCounts, 'GPU', 'gpu', hideGpu);
  vramKpi('gpu-vram', gpuCounts.used, gpuCounts.capacity, 'gpu', hideGpu);
  storageKpi();
}

/* ---------- trend sparklines (needs /api/history) ---------- */
function historyPoints() {
  const points = ui.history.map(point => ({...point, ms: parseUtc(point.t)})).filter(point => Number.isFinite(point.ms)).sort((a, b) => a.ms - b.ms);
  if (!points.length) return points;
  const recent = points.filter(point => point.ms >= points[points.length - 1].ms - HISTORY_WINDOW_MS);
  const stride = Math.ceil(recent.length / 120);
  return recent.filter((point, i) => i === recent.length - 1 || i % stride === 0);
}
function sparkline(key, label, valueOf, capacityOf, format) {
  const points = historyPoints().filter(point => known(valueOf(point)));
  sparkIndex.delete(key);
  if (points.length < 3) return '';
  const W = 88, H = 22, pad = 4;
  const first = points[0].ms, span = Math.max(1, points[points.length - 1].ms - first);
  const top = Math.max(1, ...points.map(point => Math.max(num(capacityOf(point)), num(valueOf(point)))));
  const xy = points.map(point => [pad + (W - 2 * pad) * (point.ms - first) / span, H - pad - (H - 2 * pad) * num(valueOf(point)) / top]);
  const path = xy.map((q, i) => `${i ? 'L' : 'M'}${q[0].toFixed(1)} ${q[1].toFixed(1)}`).join('');
  const last = xy[xy.length - 1], minutes = Math.max(1, Math.round(span / 60000));
  sparkIndex.set(key, {points, xy, valueOf, format, label});
  return `<figure class="spark"><svg viewBox="0 0 ${W} ${H}" data-spark="${esc(key)}" role="img" aria-label="${esc(label)}, last ${minutes} min"><path class="trace" d="${path}"/><circle class="now" cx="${last[0].toFixed(1)}" cy="${last[1].toFixed(1)}" r="3.5"/><circle class="probe" r="3" hidden/></svg><figcaption>${minutes} min</figcaption></figure>`;
}

/* ---------- nodes and devices ---------- */
function cardLabel(card, deviceLabel) {
  const bits = [`${deviceLabel} ${card.id ?? ''}`.trim() + `: ${known(card.utilization_percent) ? Math.round(num(card.utilization_percent)) + '% utilization' : 'utilization unknown'}`];
  if (known(card.memory_total_mib)) bits.push(`VRAM ${fmtGiB(card.memory_used_mib)} of ${fmtGiB(card.memory_total_mib)} GiB`);
  if (known(card.temperature_c)) bits.push(`${Math.round(num(card.temperature_c))} °C`);
  if (known(card.power_w)) bits.push(`${Math.round(num(card.power_w))} W`);
  return bits.join(', ');
}
function shortHost(host) {
  if (host.length <= 22) return host;
  const kept = [];
  for (const token of host.split('-').reverse()) { if ([token, ...kept].join('-').length > 16 && kept.length) break; kept.unshift(token); }
  const tail = kept.join('-');
  return `…${tail.length > 20 ? tail.slice(-20) : tail}`;
}
function processName(p) { return p.task_name_available !== false ? (p.task_name || p.command || 'Unnamed process') : 'Task name unavailable'; }
function meterLevel(pct) { return pct >= 95 ? 'critical' : pct >= 85 ? 'warning' : ''; }
function detailHTML(n, deviceLabel, clusterLabel) {
  if (!n.reachable) return `<div><h3>${n.pending ? 'Probe status' : 'Probe error'}</h3><pre>${esc(n.error || 'No error text reported')}</pre></div><div><h3>Node</h3><p class="note">${esc(clusterLabel || 'Direct SSH probe')}${num(n.attempts) > 1 ? ` · ${num(n.attempts)} attempts` : ''}${!n.pending && known(n.probe_running_seconds) ? ' · retrying now' : ''}</p></div>`;
  const cards = n.cards || [], processes = n.device_processes || [], visibleTasks = n.visible_tasks || [];
  const pidLabel = processes.length && processes.every(p => p.pid_namespace === 'host') ? 'Host PID' : 'PID';
  const processCell = list => list.length ? list.map(p => `${esc(processName(p))}<span class="sub">${pidLabel} ${esc(p.pid)}${known(p.memory_used_mib) ? ` · ${fmtGiB(p.memory_used_mib)} GiB` : ''}</span>`).join('') : '<span class="sub">–</span>';
  const matched = new Set();
  const rows = cards.map(card => {
    const own = processes.filter(p => String(p.device_index) === String(card.id));
    own.forEach(p => matched.add(p));
    const u = num(card.utilization_percent);
    return `<tr><td class="num">${esc(card.id)}</td><td class="num"><div class="util-cell">${known(card.utilization_percent) ? Math.round(u) + '%' : '–'}<div class="meter"><i style="width:${Math.min(100, u)}%"></i></div></div></td><td class="num">${fmtGiB(card.memory_used_mib)}${known(card.memory_total_mib) ? ` / ${fmtGiB(card.memory_total_mib)}` : ''} GiB</td><td class="num">${known(card.temperature_c) ? Math.round(num(card.temperature_c)) + ' °C' : '–'}</td><td class="num">${known(card.power_w) ? Math.round(num(card.power_w)) + ' W' : '–'}</td><td class="wrap">${processCell(own)}</td></tr>`;
  }).join('');
  const rest = processes.filter(p => !matched.has(p));
  const restRow = rest.length ? `<tr><td class="num">–</td><td colspan="4"><span class="sub">Not matched to a listed device</span></td><td class="wrap">${processCell(rest)}</td></tr>` : '';
  const hidden = processes.some(p => p.task_name_available === false);
  const table = cards.length || rest.length
    ? `<div class="table-wrap"><table><thead><tr><th class="num">${esc(deviceLabel)}</th><th class="num">Utilization</th><th class="num">VRAM</th><th class="num">Temp</th><th class="num">Power</th><th>Process</th></tr></thead><tbody>${rows}${restRow}</tbody></table></div>${hidden ? '<p class="note">Task names not visible in this container</p>' : ''}`
    : '<p class="note">No device reported by the probe.</p>';
  const models = [...new Set(cards.map(card => card.name).filter(Boolean))];
  const load = (n.load_average || []).map(v => num(v).toFixed(2)).join(' / ');
  const keptNote = isKept(n) ? `<li>Last reading ${esc(fmtMoment(n.observed_at_unix))}, ${fmtAge(num(n.stale_seconds))} ago<small>${n.last_error ? `Latest probe: ${esc(shortError(n.last_error))}` : 'Latest probe still running'}${known(n.keep_last_seconds) ? ` · kept for up to ${fmtAge(num(n.keep_last_seconds))} without a new reading` : ''}</small></li>` : '';
  const host = `<ul class="plain-list">${keptNote}<li>${esc(n.hostname || n.ip)}<small>${esc(clusterLabel)}${clusterLabel && models.length ? ' · ' : ''}${esc(models.join(', '))}</small></li><li>CPU ${num(n.cpu_busy_percent).toFixed(1)}% busy<small>${known(n.cpu_cores) ? `${esc(n.cpu_cores)} cores` : ''}${load ? ` · load ${esc(load)}` : ''}</small></li><li>RAM ${num(n.ram_used_gib).toFixed(1)} / ${num(n.ram_total_gib).toFixed(1)} GiB</li></ul>`;
  const tasks = visibleTasks.length ? `<h3>Visible task names (${visibleTasks.length})</h3><ul class="plain-list">${visibleTasks.map(t => `<li>${esc(t.name)}<small>Local PID ${esc((t.pids || []).join(', '))}</small></li>`).join('')}</ul>${hidden ? '<p class="note">Names from local processes; unassigned VRAM remains separate.</p>' : ''}` : '';
  const filesystems = (n.filesystems || []).length ? `<h3>Filesystems</h3><ul class="plain-list">${n.filesystems.map(fs => { const pct = num(fs.used_percent); return `<li><div class="fs-row"><span>${esc(fs.mountpoint)}</span><span class="fig">${pct}% · ${fmtBytes(fs.available_bytes)} free</span><div class="meter ${meterLevel(pct)}"><i style="width:${Math.min(100, pct)}%"></i></div></div></li>`; }).join('')}</ul>` : '';
  const warnings = (n.errors || []).length ? `<h3>Probe warnings</h3><pre>${esc(n.errors.join('\n'))}</pre>` : '';
  return `<div><h3>Devices</h3>${table}</div><div><h3>Host</h3>${host}${filesystems}${tasks}${warnings}</div>`;
}
function nodeHTML(n, deviceLabel) {
  const state = nodeState(n), meta = STATES[state];
  const clusterLabel = [n.cluster, n.role].filter(Boolean).join(' · ');
  const key = `${deviceLabel}|${n.ip}`;
  nodeIndex.set(key, {n, deviceLabel});
  const open = ui.open.has(key);
  const host = n.hostname || '';
  const hostShort = shortHost(host);
  const slow = isSlow(n), lag = n.reachable && num(n.stale_seconds) >= 30 ? fmtAge(num(n.stale_seconds)) : '';
  const identity = `<div class="node-id"><div class="node-name">${icon(meta.icon, meta.tone)}<strong>${esc(n.ip)}</strong>${n.role ? `<span class="role">${esc(n.role)}</span>` : ''}${slow ? `<span class="lag" title="Slow to respond: the last probe took ${Math.round(num(n.probe_seconds))} s">${icon('warn', 'warning')}</span>` : ''}</div><div class="node-sub" title="${esc(clusterLabel)}${clusterLabel && host ? ' · ' : ''}${esc(host)}">${meta.label}${lag ? ` · ${n.kept ? 'last read' : 'read'} ${lag} ago` : ''}${hostShort ? ` · ${esc(hostShort)}` : ''}</div></div>`;
  const toggle = `<button class="node-toggle" type="button" aria-expanded="${open}" aria-label="Details for ${esc(n.ip)}">${CHEVRON}</button>`;
  const detail = open ? `<div class="node-detail">${detailHTML(n, deviceLabel, clusterLabel)}</div>` : '';
  if (!n.reachable) {
    const search = `${n.ip} ${clusterLabel} unreachable ${n.error || ''}`.toLowerCase();
    return `<article class="node" data-state="${state}" data-key="${esc(key)}" data-search="${esc(search)}"><div class="node-main">${identity}<div class="node-issue" title="${esc(n.error || '')}"><strong>${esc(failureText(n))}</strong><span>${esc(lastSeenText(n))}</span></div>${toggle}</div>${detail}</article>`;
  }
  const cards = n.cards || [];
  const processes = n.device_processes || [];
  const processCount = new Set(processes.map(p => p.pid)).size;
  const visibleTasks = n.visible_tasks || [];
  const workloads = [...new Set(processes.filter(p => p.task_name_available !== false).map(p => p.container && p.container !== 'host' ? p.container : p.task_name || p.command).filter(Boolean))];
  const fallback = visibleTasks.length ? visibleTasks.map(t => t.name) : (n.containers || []).map(c => c.name);
  const allTasks = [...new Set([...workloads, ...fallback])];
  const displayTasks = workloads.length ? workloads : fallback;
  const taskText = displayTasks.length > 2 ? `${displayTasks.slice(0, 2).join(', ')} +${displayTasks.length - 2} more` : displayTasks.join(', ');
  const taskLine = taskText || (n.process_probe_available === false ? 'Process details unavailable' : processes.length ? 'Task names unavailable' : 'No active workload');
  const processLabel = n.process_probe_available===false?'Unknown':processCount;
  const tiles = cards.map((card, i) => `<span class="tile s${known(card.utilization_percent) ? utilStep(num(card.utilization_percent)) : 0}" style="--v:${vramPercent(card).toFixed(0)}%" data-card="${i}" role="img" aria-label="${esc(cardLabel(card, deviceLabel))}"><b>${known(card.utilization_percent) ? Math.round(num(card.utilization_percent)) : '–'}</b><i></i></span>`).join('');
  const used = cards.reduce((sum, card) => sum + num(card.memory_used_mib), 0), capacity = cards.reduce((sum, card) => sum + num(card.memory_total_mib), 0);
  const pct = capacity > 0 ? 100 * used / capacity : (cards.length ? cards.reduce((sum, card) => sum + num(card.vram_percent), 0) / cards.length : 0);
  const vram = cards.length ? `<div class="row"><span class="fig">${fmtGiB(used)}<em>${capacity > 0 ? ` / ${fmtGiB(capacity)}` : ''} GiB</em></span><span class="fig">${Math.round(pct)}%</span></div><div class="meter" role="img" aria-label="${Math.round(pct)}% of VRAM in use"><i style="width:${Math.min(100, pct).toFixed(1)}%"></i></div>` : '<span class="fig"><em>–</em></span>';
  const temps = cards.filter(card => known(card.temperature_c)).map(card => num(card.temperature_c));
  const powered = cards.filter(card => known(card.power_w));
  const env = `<div>${temps.length ? `${Math.round(Math.max(...temps))} °C` : '–'}</div><div>${powered.length ? fmtPower(powered.reduce((sum, card) => sum + num(card.power_w), 0)) : ''}</div>`;
  const facts = `CPU ${num(n.cpu_busy_percent).toFixed(1)}% · RAM ${fmtInt(n.ram_used_gib)} / ${fmtInt(n.ram_total_gib)} GiB · ${processLabel} device process${processLabel === 1 ? '' : 'es'}`;
  const warning = (n.errors || []).length ? ` ${icon('warn', 'warning')}` : '';
  const search = `${n.ip} ${clusterLabel} ${n.hostname || ''} ${allTasks.join(' ')}`.toLowerCase();
  return `<article class="node" data-state="${state}"${isKept(n) ? ' data-kept' : ''} data-key="${esc(key)}" data-search="${esc(search)}"><div class="node-main">${identity}<div class="tiles" role="group" aria-label="${plural(cards.length, deviceLabel + ' device')}">${tiles || '<span class="fig"><em>No device reported</em></span>'}</div><div class="node-vram">${vram}</div><div class="node-env">${env}</div><div class="node-work"><div title="${esc(allTasks.join(', '))}">${esc(taskLine)}${warning}</div><div>${esc(facts)}</div></div>${toggle}</div>${detail}</article>`;
}
function fleetHTML(nodes, deviceLabel) {
  const columns = `<div class="fleet-cols" aria-hidden="true"><span>Node</span><span>${esc(deviceLabel)} devices</span><span>VRAM</span><span class="c-env">Temp · Power</span><span>Workload</span><span></span></div>`;
  const groups = (snapshot.lingchu && snapshot.lingchu.groups) || [];
  const blocks = [];
  for (const n of nodes) {
    const name = deviceLabel === 'HCU' ? (n.cluster || '') : '';
    if (!blocks.length || blocks[blocks.length - 1].name !== name) blocks.push({name, nodes: []});
    blocks[blocks.length - 1].nodes.push(n);
  }
  return columns + blocks.map(block => {
    let head = '';
    if (block.name) {
      const group = groups.find(g => g.name === block.name) || {};
      const cards = block.nodes.reduce((sum, n) => sum + (n.reachable ? (n.cards || []).length : 0), 0);
      const state = group.reachable === false ? `${icon('x', 'critical')}` : '';
      const error = group.reachable === false && group.error ? ` · ${esc(shortError(group.error))}` : '';
      head = `<div class="fleet-group">${state}${esc(block.name)} <span>· ${plural(block.nodes.length, 'node')} · ${cards} ${esc(deviceLabel)}${error}</span></div>`;
    }
    return `<div class="fleet-block">${head}${block.nodes.map(n => nodeHTML(n, deviceLabel)).join('')}</div>`;
  }).join('');
}
function renderFleet() {
  nodeIndex.clear();
  const hcu = hcuNodes(), gpu = gpuNodes();
  $('#node-grid').innerHTML = hcu.length ? fleetHTML(hcu, 'HCU') : '<div class="empty">No HCU node configured</div>';
  $('#gpu-node-grid').innerHTML = gpu.length ? fleetHTML(gpu, 'GPU') : '<div class="empty">No direct NVIDIA node configured</div>';
  $('#hcu-node-count').textContent = `${hcu.filter(n => n.reachable).length} of ${hcu.length} reachable`;
  $('#gpu-node-count').textContent = `${gpu.filter(n => n.reachable).length} of ${gpu.length} reachable`;
  $('#gpu-nodes-title').closest('section').hidden = !gpuEnabled();
  applyNodeFilters();
}
function applyNodeFilters() {
  const query = ui.query.trim().toLowerCase();
  const nodes = [...document.querySelectorAll('.node')];
  const counts = {all: nodes.length, active: 0, reserved: 0, idle: 0, unreachable: 0};
  const bucket = state => state === 'pending' ? 'unreachable' : state;
  let shown = 0;
  for (const node of nodes) {
    counts[bucket(node.dataset.state)] += 1;
    const visible = (ui.filter === 'all' || bucket(node.dataset.state) === ui.filter) && (!query || node.dataset.search.includes(query));
    node.hidden = !visible;
    if (visible) shown += 1;
  }
  for (const block of document.querySelectorAll('.fleet-block')) block.hidden = !block.querySelector('.node:not([hidden])');
  for (const button of document.querySelectorAll('.filter-button')) {
    const name = button.dataset.filter;
    button.setAttribute('aria-pressed', String(name === ui.filter));
    button.innerHTML = `${esc(name === 'all' ? 'All' : STATES[name].label)}<b>${counts[name]}</b>`;
  }
  $('#node-count').textContent = `${shown} of ${nodes.length} nodes shown`;
}

/* ---------- workloads and Slurm ---------- */
function renderTasks() {
  const tasks = snapshot.tasks || [];
  $('#task-scope').textContent = gpuEnabled() ? 'Distributed HCU and NVIDIA GPU workloads' : 'HCU workloads';
  $('#task-count').textContent = `${tasks.length} observed`;
  if (!tasks.length) { $('#task-grid').innerHTML = '<div class="empty">No device-backed task observed</div>'; return; }
  const rows = tasks.map(t => {
    const meta = t.status === 'computing' ? STATES.active : STATES.reserved;
    const kinds = (t.device_kinds || ['HCU']).join(' + ');
    const peak = num(t.max_utilization_percent);
    return `<tr><td><span class="state">${icon(meta.icon, meta.tone)}${meta.label}</span></td><td class="wrap">${esc(t.name)}</td><td class="wrap">${esc((t.nodes || []).join(', '))}</td><td class="num">${esc(t.active_device_cards ?? t.active_hcu_cards ?? 0)} ${esc(kinds)}</td><td class="num">${esc(t.device_processes ?? 0)}</td><td class="num">${fmtGiB(t.memory_used_mib)} GiB</td><td class="num"><div class="util-cell">${Math.round(peak)}%<div class="meter"><i style="width:${Math.min(100, peak)}%"></i></div></div></td></tr>`;
  }).join('');
  $('#task-grid').innerHTML = `<div class="table-wrap"><table class="task-table"><thead><tr><th>State</th><th>Task</th><th>Nodes</th><th class="num">Computing devices</th><th class="num">Processes</th><th class="num">VRAM</th><th class="num">Peak utilization</th></tr></thead><tbody>${rows}</tbody></table></div>`;
}
function renderWestlake() {
  const w = westlake();
  $('#westlake-title').closest('section').hidden = w.enabled === false;
  const byName = new Map();
  for (const node of w.nodes || []) byName.set(node.name, node);
  const nodes = [...byName.values()].sort((a, b) => String(a.name) < String(b.name) ? -1 : String(a.name) > String(b.name) ? 1 : 0);
  const jobs = w.jobs || [];
  $('#westlake-count').textContent = `${jobs.length} jobs · ${nodes.length} nodes`;
  if (!w.reachable) {
    $('#westlake-states').innerHTML = `<span class="state-chip">${icon('x', 'critical')} Slurm unavailable</span>`;
    $('#westlake-jobs').innerHTML = `<tr><td colspan="6" class="bad">Unreachable: ${esc(w.error || '')}</td></tr>`;
    $('#westlake-nodes').innerHTML = '<tr><td colspan="3" class="bad">Node data unavailable.</td></tr>';
    return;
  }
  const states = new Map();
  for (const node of nodes) { const state = String(node.state || '').replace(/[*~+#]+$/, ''); states.set(state, (states.get(state) || 0) + 1); }
  $('#westlake-states').innerHTML = [...states.entries()].sort().map(([state, count]) => `<span class="state-chip"><strong>${count}</strong> ${esc(state)}</span>`).join('');
  $('#westlake-jobs').innerHTML = jobs.map(job => `<tr><td><code>${esc(job.id)}</code> ${esc(job.name)}</td><td>${esc(job.user)}</td><td>${esc(job.state)}</td><td class="num">${esc(job.elapsed)}</td><td>${esc(job.nodes)}</td><td>${esc(job.gres)}</td></tr>`).join('') || '<tr><td colspan="6">No queued or running jobs observed.</td></tr>';
  $('#westlake-nodes').innerHTML = nodes.map(node => `<tr><td><code>${esc(node.name)}</code></td><td>${esc(node.state)}</td><td>${esc(node.gres)}</td></tr>`).join('') || '<tr><td colspan="3">No node records observed.</td></tr>';
}

/* ---------- live status and alerts ---------- */
const snapshotAge = () => { const ms = parseUtc(snapshot.collected_at_utc); return Number.isFinite(ms) ? (Date.now() - ms) / 1000 : NaN; };
function paintLive() {
  const status = live.status, age = snapshotAge();
  let tone = 'neutral', glyph = 'ring', text = 'Static snapshot', extra = '';
  if (live.mode === 'connecting') text = 'Connecting to live monitor…';
  else if (live.mode === 'offline') { tone = 'critical'; glyph = 'x'; text = 'Live service unavailable'; }
  else if (live.mode === 'live' && status) {
    let verb = 'updated';
    if (status.last_error) { tone = 'critical'; glyph = 'x'; text = 'Last sync failed'; verb = 'last update'; }
    else if (age > STALE_SECONDS) { tone = 'critical'; glyph = 'x'; text = 'Stale'; verb = 'last update'; }
    else if (age > DELAYED_SECONDS) { tone = 'warning'; glyph = 'warn'; text = 'Delayed'; }
    else { tone = 'good'; glyph = 'dot'; text = 'Live'; }
    if (Number.isFinite(age)) text += ` · ${verb} ${fmtAge(age)} ago`;
    extra = ` · ${status.collecting ? 'syncing now' : `every ${status.refresh_seconds} s`}${status.last_duration_seconds ? ` · probe ${Math.round(status.last_duration_seconds)} s` : ''}`;
  }
  $('#sync-status').innerHTML = `${icon(glyph, tone)}<span>${esc(text)}</span>`;
  $('#snapshot-time').textContent = `Snapshot ${snapshot.collected_at_local || ''}${extra}`;
}
function collectAlerts() {
  const alerts = [], status = live.status, age = snapshotAge();
  if (live.mode === 'offline') alerts.push(['critical', 'Live service unavailable', 'The page cannot reach the local monitor service. Figures below are from the last snapshot it loaded.']);
  if (live.mode === 'live' && status && status.last_error) alerts.push(['critical', 'Last sync failed', `${lastLine(status.last_error, 200)} — showing the last successful snapshot, ${snapshot.collected_at_local || 'time unknown'}.`]);
  else if (live.mode === 'live' && age > STALE_SECONDS) alerts.push(['critical', 'Data is stale', `No new snapshot since ${snapshot.collected_at_local || 'an unknown time'}.`]);
  const downGroups = new Set();
  for (const group of (snapshot.lingchu && snapshot.lingchu.groups) || []) {
    if (group.reachable === false) { downGroups.add(group.name); alerts.push(['critical', `${group.name} unreachable`, shortError(group.error)]); }
  }
  const nodes = [...hcuNodes(), ...(gpuEnabled() ? gpuNodes() : [])];
  for (const n of nodes) {
    if (!n.reachable && n.pending) alerts.push(['warning', `${n.ip} not read yet`, shortError(n.error)]);
    else if (!n.reachable) { if (!downGroups.has(n.cluster)) alerts.push(['critical', `${n.ip} unreachable`, [failureText(n), lastSeenText(n)].filter(Boolean).join(' · ')]); }
    else if (isSlow(n)) alerts.push(['warning', `${n.ip} slow to respond`, `Its last probe took ${Math.round(num(n.probe_seconds))} s, so its readings lag behind the other nodes.`]);
    else if ((n.errors || []).length) alerts.push(['warning', `${n.ip} partial probe`, `${plural(n.errors.length, 'warning')}: ${lastLine(n.errors[0], 140)}`]);
  }
  for (const fs of (snapshot.summary || {}).shared_filesystems || []) {
    const pct = num(fs.used_percent);
    if (pct >= 85) alerts.push([pct >= 95 ? 'critical' : 'warning', `Shared storage ${pct}% used`, `${fs.mountpoint}: ${fmtBytes(fs.available_bytes)} available.`]);
  }
  const w = westlake();
  if (w.enabled !== false && w.reachable === false) alerts.push(['warning', 'Westlake Slurm unreachable', shortError(w.error)]);
  return alerts;
}
let alertsMarkup = null;
function renderAlerts() {
  const alerts = collectAlerts(), limit = 6;
  const rows = alerts.slice(0, limit).map(([level, title, detail]) => `<div class="alert ${level}">${icon(level === 'critical' ? 'x' : 'warn', level)}<div><strong>${esc(title)}</strong> <span>${esc(detail)}</span></div></div>`);
  if (alerts.length > limit) rows.push(`<div class="alert warning">${icon('warn', 'warning')}<div><strong>${alerts.length - limit} more</strong> <span>See the node list below.</span></div></div>`);
  const markup = rows.join('');
  if (markup === alertsMarkup) return;
  alertsMarkup = markup;
  const box = $('#alerts');
  box.innerHTML = markup;
  box.classList.toggle('warning', !alerts.some(([level]) => level === 'critical'));
  box.hidden = !markup;
}
function render() {
  renderKpis();
  renderFleet();
  renderTasks();
  renderWestlake();
  paintLive();
  renderAlerts();
}
async function loadHistory() {
  if (live.mode !== 'live') return;
  try {
    const response = await fetch('/api/history', {cache: 'no-store'});
    if (!response.ok) return;
    const body = await response.json();
    if (Array.isArray(body.points)) { ui.history = body.points; renderKpis(); }
  } catch (error) {}
}
async function refresh() {
  live.refreshing = true;
  try {
    const response = await fetch('/api/latest', {cache: 'no-store'});
    if (!response.ok) return;
    const next = await response.json();
    if (next && next.collected_at_utc) { snapshot = next; render(); loadHistory(); }
  } catch (error) {} finally { live.refreshing = false; }
}
async function poll() {
  try {
    const response = await fetch('/api/status', {cache: 'no-store'});
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const status = await response.json();
    if (!status || typeof status !== 'object' || !('revision' in status)) throw new Error('Unexpected status');
    if (status.template && status.template !== TEMPLATE_VERSION) {
      let reloaded = '';
      try { reloaded = sessionStorage.getItem('srm-reloaded') || ''; sessionStorage.setItem('srm-reloaded', status.template); } catch (error) {}
      if (reloaded !== status.template) { location.reload(); return; }
    }
    const first = !live.everOk;
    live.status = status; live.failures = 0; live.everOk = true; live.mode = 'live';
    $('#usage-link').hidden = !status.usage;
    if (first) loadHistory();
    if (status.revision && status.revision !== snapshot.collected_at_utc && !live.refreshing) await refresh();
  } catch (error) {
    live.failures += 1;
    if (!live.everOk && live.failures >= 2) { live.mode = 'static'; clearInterval(live.timer); }
    else if (live.everOk && live.failures >= 3) live.mode = 'offline';
  }
  paintLive();
  renderAlerts();
}

/* ---------- interaction ---------- */
const tip = $('#tip');
function showTip(markup, x, y) {
  tip.innerHTML = markup;
  tip.hidden = false;
  const box = tip.getBoundingClientRect();
  tip.style.left = `${Math.max(8, Math.min(window.innerWidth - box.width - 8, x + 14))}px`;
  tip.style.top = `${Math.max(8, y + 16 + box.height > window.innerHeight ? y - box.height - 12 : y + 16)}px`;
}
const hideTip = () => { tip.hidden = true; };
function tileTip(tile) {
  const entry = nodeIndex.get(tile.closest('.node').dataset.key);
  if (!entry) return '';
  const card = (entry.n.cards || [])[Number(tile.dataset.card)];
  if (!card) return '';
  const processes = (entry.n.device_processes || []).filter(p => String(p.device_index) === String(card.id));
  const rows = [['Utilization', known(card.utilization_percent) ? `${Math.round(num(card.utilization_percent))}%` : '–'], ['VRAM', `${fmtGiB(card.memory_used_mib)}${known(card.memory_total_mib) ? ` / ${fmtGiB(card.memory_total_mib)}` : ''} GiB`]];
  if (known(card.temperature_c)) rows.push(['Temperature', `${Math.round(num(card.temperature_c))} °C`]);
  if (known(card.power_w)) rows.push(['Power', `${Math.round(num(card.power_w))} W`]);
  if (num(entry.n.stale_seconds) >= 30) rows.push(['Read', `${fmtAge(num(entry.n.stale_seconds))} ago`]);
  const names = [...new Set(processes.map(processName))];
  return `<h4>${esc(entry.n.ip)} · ${esc(entry.deviceLabel)} ${esc(card.id)}</h4><dl>${rows.map(([label, value]) => `<dt>${label}</dt><dd>${esc(value)}</dd>`).join('')}</dl>${names.length ? `<p>${esc(names.slice(0, 3).join(', '))}${names.length > 3 ? ` +${names.length - 3} more` : ''}</p>` : ''}`;
}
document.addEventListener('pointermove', event => {
  const target = event.target instanceof Element ? event.target : null;
  const tile = target && target.closest('.tile');
  if (tile) { const markup = tileTip(tile); if (markup) showTip(markup, event.clientX, event.clientY); return; }
  const chart = target && target.closest('svg[data-spark]');
  if (chart) {
    const data = sparkIndex.get(chart.dataset.spark);
    if (!data) return;
    const box = chart.getBoundingClientRect(), x = (event.clientX - box.left) * 88 / box.width;
    let best = 0;
    data.xy.forEach((q, i) => { if (Math.abs(q[0] - x) < Math.abs(data.xy[best][0] - x)) best = i; });
    const probe = $('.probe', chart);
    probe.setAttribute('cx', data.xy[best][0].toFixed(1)); probe.setAttribute('cy', data.xy[best][1].toFixed(1)); probe.removeAttribute('hidden');
    showTip(`<h4>${esc(data.label)}</h4><dl><dt>${esc(fmtClock(data.points[best].ms))}</dt><dd>${esc(data.format(num(data.valueOf(data.points[best]))))}</dd></dl>`, event.clientX, event.clientY);
    return;
  }
  if (!tip.hidden) { hideTip(); for (const probe of document.querySelectorAll('.spark .probe')) probe.setAttribute('hidden', ''); }
});
document.documentElement.addEventListener('mouseleave', hideTip);
window.addEventListener('scroll', hideTip, {passive: true});
document.addEventListener('click', event => {
  const target = event.target instanceof Element ? event.target : null;
  const filter = target && target.closest('.filter-button');
  if (filter) { ui.filter = filter.dataset.filter; try { sessionStorage.setItem('nodeFilter', ui.filter); } catch (error) {} applyNodeFilters(); return; }
  const main = target && target.closest('.node-main');
  if (main && !window.getSelection().toString()) {
    const key = main.closest('.node').dataset.key;
    if (ui.open.has(key)) ui.open.delete(key); else ui.open.add(key);
    renderFleet();
    const toggle = [...document.querySelectorAll('.node')].find(node => node.dataset.key === key);
    if (toggle && target.closest('.node-toggle')) $('.node-toggle', toggle).focus();
  }
});
const searchInput = $('#node-search');
searchInput.value = ui.query;
searchInput.addEventListener('input', () => { ui.query = searchInput.value; try { sessionStorage.setItem('nodeSearch', ui.query); } catch (error) {} applyNodeFilters(); });
for (const slot of document.querySelectorAll('[data-legend-state]')) { const meta = STATES[slot.dataset.legendState]; slot.innerHTML = `${icon(meta.icon, meta.tone)}${meta.label}`; }
const themeButton = $('#theme-toggle');
function applyTheme(choice) {
  const resolved = choice === 'auto' ? (matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark') : choice;
  document.documentElement.dataset.theme = resolved === 'light' ? 'light' : 'dark';
  themeButton.textContent = `Theme: ${choice === 'auto' ? 'Auto' : choice === 'light' ? 'Light' : 'Dark'}`;
  themeButton.dataset.choice = choice;
}
let themeChoice = 'dark';
try { themeChoice = localStorage.getItem('srm-theme') || 'dark'; } catch (error) {}
if (!['dark', 'light', 'auto'].includes(themeChoice)) themeChoice = 'dark';
applyTheme(themeChoice);
themeButton.addEventListener('click', () => {
  themeChoice = {dark: 'light', light: 'auto', auto: 'dark'}[themeChoice];
  try { localStorage.setItem('srm-theme', themeChoice); } catch (error) {}
  applyTheme(themeChoice);
});
matchMedia('(prefers-color-scheme: light)').addEventListener('change', () => { if (themeChoice === 'auto') applyTheme('auto'); });

render();
if (live.mode !== 'static') { poll(); live.timer = setInterval(poll, 2000); }
setInterval(() => { paintLive(); renderAlerts(); }, 1000);
})();
</script></body></html>'''


def render_html(snapshot: dict[str, Any]) -> str:
    gpu_hidden = " hidden" if not snapshot.get("direct_gpu", {}).get("enabled", True) else ""
    westlake_hidden = " hidden" if not snapshot["westlake"].get("enabled", True) else ""
    payload = json.dumps(snapshot, ensure_ascii=False).replace("</", "<\\/").replace("<!--", "<\\u0021--")
    return (
        DASHBOARD_TEMPLATE.replace("__TEMPLATE_VERSION__", DASHBOARD_TEMPLATE_VERSION)
        .replace("__GPU_HIDDEN__", gpu_hidden)
        .replace("__WESTLAKE_HIDDEN__", westlake_hidden)
        .replace("__SNAPSHOT_JSON__", payload)
    )


def history_point(snapshot: dict[str, Any]) -> dict[str, Any]:
    """Compact per-snapshot figures behind the dashboard trend sparklines."""

    def fleet(nodes: Sequence[dict[str, Any]]) -> dict[str, Any]:
        reachable = [node for node in nodes if node.get("reachable")]
        cards = [card for node in reachable for card in node.get("cards", [])]
        return {
            "nodes": len(nodes),
            "reachable": len(reachable),
            "total": len(cards),
            "active": sum((card.get("utilization_percent") or 0) >= 10 for card in cards),
            "vram_used_mib": sum(card.get("memory_used_mib") or 0 for card in cards),
            "vram_total_mib": sum(card.get("memory_total_mib") or 0 for card in cards),
        }

    point: dict[str, Any] = {"t": snapshot.get("collected_at_utc", "")}
    for prefix, source in (("hcu", "lingchu"), ("gpu", "direct_gpu")):
        for key, value in fleet((snapshot.get(source) or {}).get("nodes", [])).items():
            point[f"{prefix}_{key}"] = value
    return point


def write_reports(
    snapshot: dict[str, Any],
    output_dir: Path,
    *,
    max_snapshots: int = 720,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = snapshot["collected_at_utc"].replace(":", "").replace("-", "").replace("+0000", "Z")
    paths = {
        "json": output_dir / "snapshots" / f"{stamp}.json",
        "markdown": output_dir / "latest.md",
        "html": output_dir / "latest.html",
    }
    paths["json"].parent.mkdir(parents=True, exist_ok=True)
    paths["json"].write_text(json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    snapshots = sorted(paths["json"].parent.glob("*.json"))
    for expired in snapshots[: -max(1, max_snapshots)]:
        expired.unlink(missing_ok=True)
    paths["markdown"].write_text(render_markdown(snapshot), encoding="utf-8")
    paths["html"].write_text(render_html(snapshot), encoding="utf-8")
    return paths


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if not config.get("lingchu", {}).get("nodes"):
        raise ValueError("lingchu.nodes must not be empty")
    return config


def collect_snapshot(config: dict[str, Any]) -> dict[str, Any]:
    now = datetime.now(timezone.utc)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        lingchu_future = pool.submit(collect_hcu_clusters, config)
        westlake_future = pool.submit(collect_westlake, config["westlake"])
        direct_gpu_future = pool.submit(collect_direct_gpu, config.get("direct_gpu", {}))
        lingchu = lingchu_future.result()
        westlake = westlake_future.result()
        direct_gpu = direct_gpu_future.result()
    snapshot = {
        "schema_version": SCHEMA_VERSION,
        "collected_at_utc": now.strftime("%Y%m%dT%H%M%SZ"),
        "collected_at_local": now.astimezone(LOCAL_TIMEZONE).strftime("%Y-%m-%d %H:%M:%S %Z"),
        "lingchu": lingchu,
        "direct_gpu": direct_gpu,
        "westlake": westlake,
    }
    snapshot["summary"] = summarize(snapshot)
    snapshot["tasks"] = aggregate_tasks(snapshot)
    return snapshot


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("temp/server-resource-monitor/config.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/server-resource-monitor"))
    parser.add_argument("--input-snapshot", type=Path, help="Render an existing raw snapshot without SSH")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.input_snapshot:
        snapshot = json.loads(args.input_snapshot.read_text(encoding="utf-8"))
    else:
        config = load_config(args.config)
        snapshot = collect_snapshot(config)
    snapshot["summary"] = summarize(snapshot)
    snapshot["tasks"] = aggregate_tasks(snapshot)
    paths = write_reports(snapshot, args.output_dir)
    print(render_markdown(snapshot), end="")
    print(f"HTML dashboard: {paths['html'].resolve()}")
    print(f"Raw snapshot: {paths['json'].resolve()}")
    return 0 if snapshot["summary"]["reachable_lingchu_nodes"] else 2


if __name__ == "__main__":
    sys.exit(main())
