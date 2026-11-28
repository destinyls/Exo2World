#!/bin/bash
set -euo pipefail

label="com.destinyls.geniedrive.server-resource-monitor"
uid="$(id -u)"
repo_root="$(cd "$(dirname "$0")/../.." && pwd)"
python_bin="$(command -v python3)"
launch_agents_dir="$HOME/Library/LaunchAgents"
plist_path="$launch_agents_dir/$label.plist"
runtime_dir="$HOME/Library/Application Support/GenieDrive/server-resource-monitor"
output_dir="$runtime_dir/output"
log_dir="$runtime_dir/logs"

mkdir -p "$launch_agents_dir" "$runtime_dir" "$output_dir" "$log_dir"

if [[ -f "$plist_path" ]]; then
    backup_path="$plist_path.backup.$(date +%Y%m%dT%H%M%S)"
    cp "$plist_path" "$backup_path"
    printf 'Backed up existing configuration: %s\n' "$backup_path"
fi

launchctl bootout "gui/$uid/$label" >/dev/null 2>&1 || true
sleep 1

existing_pids="$(pgrep -f "$runtime_dir/server_resource_dashboard.py" || true)"
if [[ -n "$existing_pids" ]]; then
    for pid in $existing_pids; do
        kill "$pid" >/dev/null 2>&1 || true
    done
    sleep 1
fi

install -m 755 "$repo_root/scripts/server_resource_dashboard.py" "$runtime_dir/server_resource_dashboard.py"
install -m 644 "$repo_root/scripts/server_resource_monitor.py" "$runtime_dir/server_resource_monitor.py"
install -m 644 "$repo_root/scripts/server_resource_usage.py" "$runtime_dir/server_resource_usage.py"
install -m 600 "$repo_root/temp/server-resource-monitor/config.json" "$runtime_dir/config.json"

"$python_bin" - "$plist_path" "$label" "$runtime_dir" "$python_bin" "$output_dir" "$log_dir" <<'PY'
from __future__ import annotations

import plistlib
import sys
from pathlib import Path


plist_path, label, runtime_dir, python_bin, output_dir, log_dir = sys.argv[1:]
payload = {
    "Label": label,
    "ProgramArguments": [
        python_bin,
        str(Path(runtime_dir) / "server_resource_dashboard.py"),
        "--config",
        str(Path(runtime_dir) / "config.json"),
        "--output-dir",
        output_dir,
        "--host",
        "127.0.0.1",
        "--port",
        "8765",
        "--refresh-seconds",
        "20",
    ],
    "WorkingDirectory": runtime_dir,
    "RunAtLoad": True,
    "KeepAlive": True,
    "ProcessType": "Background",
    "ThrottleInterval": 10,
    "EnvironmentVariables": {
        "PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin",
        "PYTHONPYCACHEPREFIX": "/tmp/geniedrive-server-resource-monitor-pycache",
        "PYTHONUNBUFFERED": "1",
    },
    "StandardOutPath": str(Path(log_dir) / "dashboard.stdout.log"),
    "StandardErrorPath": str(Path(log_dir) / "dashboard.stderr.log"),
}
with Path(plist_path).open("wb") as handle:
    plistlib.dump(payload, handle, fmt=plistlib.FMT_XML, sort_keys=False)
PY

plutil -lint "$plist_path"
launchctl enable "gui/$uid/$label"
launchctl bootstrap "gui/$uid" "$plist_path"

printf 'Installed and started %s\n' "$label"
printf 'Dashboard: http://127.0.0.1:8765\n'
