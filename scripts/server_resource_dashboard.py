#!/usr/bin/env python3
"""Serve a live local dashboard backed by periodic read-only SSH probes."""

from __future__ import annotations

import argparse
import collections
import json
import threading
import time
import urllib.parse
from datetime import date
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import server_resource_monitor as monitor

try:
    import server_resource_usage as usage
except ImportError:  # Monitoring keeps working if the usage add-on is not installed next to it.
    usage = None

HISTORY_LIMIT = 240
READINGS_FILE = "direct-gpu-readings.json"


def monitored_servers(config: dict[str, Any]) -> list[tuple[str, str, str, dict[str, Any]]]:
    """(name, kind, group, settings) of every server this configuration monitors, named as in a snapshot."""
    found: list[tuple[str, str, str, dict[str, Any]]] = []
    clusters = [cluster for cluster in [config.get("lingchu") or {"enabled": False},
                                        *config.get("additional_hcu_clusters", [])]
                if cluster.get("enabled", True)]
    for index, cluster in enumerate(clusters):  # same names as monitor.collect_hcu_clusters gives the rows
        name = cluster.get("name", "Lingchu" if index == 0 else f"HCU cluster {index}")
        found.extend((str(ip), "HCU", name, cluster) for ip in cluster.get("nodes", []))
    direct = config.get("direct_gpu") or {}
    if direct.get("enabled", True):
        found.extend((f"{node['host']}:{int(node['port'])}", "GPU", usage.DIRECT_GROUP, node)
                     for node in direct.get("nodes", []))
    return found


def usage_servers(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The servers the usage figures cover: the monitored ones, minus those marked "usage_exclude".

    An optional "usage_since" on a cluster or on a direct node leaves out what was recorded before it.
    """
    return {
        name: {"kind": kind, "cluster": group,
               "since": usage.parse_since(settings.get("usage_since"), monitor.LOCAL_TIMEZONE)}
        for name, kind, group, settings in monitored_servers(config) if not settings.get("usage_exclude")
    }


def usage_excluded(config: dict[str, Any]) -> list[str]:
    """Monitored servers that are kept out of the usage figures on purpose."""
    return [name for name, _, _, settings in monitored_servers(config) if settings.get("usage_exclude")]


class MonitorState:
    def __init__(self, config: dict[str, Any], output_dir: Path, refresh_seconds: int) -> None:
        self.config = config
        self.output_dir = output_dir
        self.refresh_seconds = refresh_seconds
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.collecting = False
        self.last_error = ""
        self.last_attempt_started = ""
        self.last_attempt_finished = ""
        self.last_duration_seconds = 0.0
        self.history: collections.deque[dict[str, Any]] = collections.deque(maxlen=HISTORY_LIMIT)
        self.snapshot = self._load_latest_snapshot()
        self._load_history()
        self._restore_readings()
        self.usage_store: Any = None
        self.usage_logs: Any = None
        self.usage_error = ""
        self.pdf_browser: str | None = (config.get("usage") or {}).get("pdf_browser") or None
        self.usage_pdf = ""  # the browser that prints PDF reports, once one is found
        self.usage_pdf_error = ""
        self._start_usage()

    def _load_latest_snapshot(self) -> dict[str, Any] | None:
        snapshots = sorted((self.output_dir / "snapshots").glob("*.json"))
        if not snapshots:
            return None
        try:
            return json.loads(snapshots[-1].read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def _load_history(self) -> None:
        for path in sorted((self.output_dir / "snapshots").glob("*.json"))[-HISTORY_LIMIT:]:
            try:
                snapshot = json.loads(path.read_text(encoding="utf-8"))
                self.history.append(monitor.history_point(snapshot))
                monitor.remember_direct_gpu_snapshot(snapshot)
            except (OSError, ValueError, TypeError, AttributeError):
                continue

    def _restore_readings(self) -> None:
        """Pick up the last reading of each direct node, so a restart does not forget a kept one."""
        try:
            saved = json.loads((self.output_dir / READINGS_FILE).read_text(encoding="utf-8"))
            for row in saved.values():
                monitor.remember_direct_gpu_reading(row)
        except (OSError, ValueError, TypeError, AttributeError):
            return

    def _start_usage(self) -> None:
        """Open the usage ledger; on its first run, fill it from the snapshots already on disk."""
        if usage is None:
            return
        try:
            excluded = usage_excluded(self.config)
            servers = usage_servers(self.config) or (None if not excluded else {})  # no list: leave nothing out
            store = usage.UsageStore(self.output_dir / "usage.sqlite3", monitor.LOCAL_TIMEZONE, servers, excluded)
            if store.is_empty():
                for path in sorted((self.output_dir / "snapshots").glob("*.json")):
                    try:
                        store.record_snapshot(json.loads(path.read_text(encoding="utf-8")))
                    except (OSError, ValueError, TypeError, AttributeError, KeyError):
                        continue
            logs = usage.UsageLogWriter(store, self.output_dir / "usage")
            logs.catch_up()
            self.usage_store, self.usage_logs = store, logs
            self.usage_pdf = Path(usage.find_pdf_browser(self.pdf_browser) or "").name
        except Exception as exc:  # A broken ledger must not stop the monitor.
            self.usage_error = f"{type(exc).__name__}: {exc}"

    def _record_usage(self, snapshot: dict[str, Any]) -> None:
        if self.usage_store is None:
            return
        try:
            self.usage_store.record_snapshot(snapshot)
            self.usage_logs.write_if_due()
            self.usage_error = ""
        except Exception as exc:
            self.usage_error = f"{type(exc).__name__}: {exc}"

    def _save_readings(self) -> None:
        target = self.output_dir / READINGS_FILE
        temporary = target.with_name(target.name + ".tmp")
        try:
            temporary.write_text(json.dumps(monitor.direct_gpu_readings(), ensure_ascii=False), encoding="utf-8")
            temporary.replace(target)
        except (OSError, TypeError, ValueError):
            return

    def history_points(self) -> list[dict[str, Any]]:
        with self.lock:
            return list(self.history)

    def status(self) -> dict[str, Any]:
        with self.lock:
            return {
                "revision": self.snapshot.get("collected_at_utc", "") if self.snapshot else "",
                "collecting": self.collecting,
                "last_error": self.last_error,
                "last_attempt_started": self.last_attempt_started,
                "last_attempt_finished": self.last_attempt_finished,
                "last_duration_seconds": self.last_duration_seconds,
                "refresh_seconds": self.refresh_seconds,
                "template": monitor.DASHBOARD_TEMPLATE_VERSION,
                "usage": self.usage_store is not None,
                "usage_error": self.usage_error,
                "usage_pdf": self.usage_pdf,
                "usage_pdf_error": self.usage_pdf_error,
            }

    def latest_snapshot(self) -> dict[str, Any] | None:
        with self.lock:
            return self.snapshot

    def collect_once(self) -> None:
        started = time.monotonic()
        with self.lock:
            self.collecting = True
            self.last_attempt_started = monitor.datetime.now(monitor.timezone.utc).isoformat()
        error = ""
        snapshot: dict[str, Any] | None = None
        try:
            candidate = monitor.collect_snapshot(self.config)
            self._save_readings()
            self._record_usage(candidate)
            if candidate["summary"]["reachable_lingchu_nodes"] == 0:
                error = candidate["lingchu"].get("error") or "No Lingchu node was reachable"
            else:
                monitor.write_reports(candidate, self.output_dir)
                snapshot = candidate
        except Exception as exc:  # The daemon must retain the last successful snapshot.
            error = f"{type(exc).__name__}: {exc}"
        with self.lock:
            if snapshot is not None:
                self.snapshot = snapshot
                self.history.append(monitor.history_point(snapshot))
            self.last_error = error
            self.collecting = False
            self.last_duration_seconds = round(time.monotonic() - started, 2)
            self.last_attempt_finished = monitor.datetime.now(monitor.timezone.utc).isoformat()

    def collection_loop(self) -> None:
        while not self.stop_event.is_set():
            started = time.monotonic()
            self.collect_once()
            delay = max(1.0, self.refresh_seconds - (time.monotonic() - started))
            self.stop_event.wait(delay)


class DashboardHandler(BaseHTTPRequestHandler):
    state: MonitorState

    def log_message(self, message: str, *args: object) -> None:
        return

    def send_bytes(
        self, content: bytes, content_type: str, status: HTTPStatus = HTTPStatus.OK, filename: str = ""
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(content)

    def send_json(self, value: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        self.send_bytes(
            json.dumps(value, ensure_ascii=False).encode("utf-8"),
            "application/json; charset=utf-8",
            status,
        )

    def serve_usage(self, path: str, query: dict[str, list[str]]) -> None:
        store = self.state.usage_store
        if store is None:
            detail = self.state.usage_error or "The usage add-on is not installed"
            self.send_json({"error": f"Usage statistics unavailable: {detail}"}, HTTPStatus.SERVICE_UNAVAILABLE)
            return
        if path == "/usage":
            self.send_bytes(usage.USAGE_PAGE.encode("utf-8"), "text/html; charset=utf-8")
            return
        period = (query.get("period") or ["day"])[0]
        try:
            day = date.fromisoformat((query.get("date") or [""])[0])
        except ValueError:
            day = monitor.datetime.now(monitor.LOCAL_TIMEZONE).date()
        kind = (query.get("format") or ["csv"])[0]
        try:
            if path == "/api/usage":
                self.send_json(store.report(period, day))
            elif path == "/usage/report":
                notice = ""
                if (query.get("fallback") or [""])[0] == "1":
                    notice = "没能直接生成 PDF 文件。请点右边的按钮，在打印对话框里选择“存储为 PDF”。"
                document = usage.report_html(store.report(period, day), (query.get("print") or [""])[0] == "1", notice)
                self.send_bytes(document.encode("utf-8"), "text/html; charset=utf-8")
            else:
                name, content_type, body = usage.export(store, period, day, kind, self.state.pdf_browser)
                if kind == "pdf":
                    self.state.usage_pdf = Path(usage.find_pdf_browser(self.state.pdf_browser) or "").name
                    self.state.usage_pdf_error = ""
                self.send_bytes(body, content_type, filename=name)
        except usage.PdfUnavailable as exc:  # the printable report still gets the reader a PDF
            self.state.usage_pdf_error = str(exc)
            self.send_response(HTTPStatus.SEE_OTHER)
            self.send_header("Location", f"/usage/report?period={period}&date={day.isoformat()}&print=1&fallback=1")
            self.send_header("Content-Length", "0")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
        except ValueError as exc:
            self.send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)

    def do_GET(self) -> None:  # noqa: N802 - required by BaseHTTPRequestHandler
        parts = urllib.parse.urlsplit(self.path)
        if parts.path in {"/usage", "/api/usage", "/usage/report", "/usage/export"}:
            self.serve_usage(parts.path, urllib.parse.parse_qs(parts.query))
            return
        if self.path in {"/", "/index.html", "/latest.html"}:
            snapshot = self.state.latest_snapshot()
            if snapshot is not None:
                try:  # Render from memory so a new page design shows without waiting for a snapshot.
                    page = monitor.render_html(snapshot).encode("utf-8")
                except Exception:  # An incomplete snapshot falls back to the report on disk.
                    page = b""
                if page:
                    self.send_bytes(page, "text/html; charset=utf-8")
                    return
            dashboard = self.state.output_dir / "latest.html"
            if not dashboard.is_file():
                self.send_bytes(b"Dashboard is waiting for its first successful snapshot.\n", "text/plain", HTTPStatus.SERVICE_UNAVAILABLE)
                return
            self.send_bytes(dashboard.read_bytes(), "text/html; charset=utf-8")
            return
        if self.path == "/api/status":
            self.send_json(self.state.status())
            return
        if self.path == "/api/history":
            self.send_json({"points": self.state.history_points()})
            return
        if self.path == "/api/latest":
            snapshot = self.state.latest_snapshot()
            if snapshot is None:
                self.send_json({"error": "No successful snapshot yet"}, HTTPStatus.SERVICE_UNAVAILABLE)
            else:
                self.send_json(snapshot)
            return
        if self.path == "/latest.md":
            report = self.state.output_dir / "latest.md"
            if report.is_file():
                self.send_bytes(report.read_bytes(), "text/markdown; charset=utf-8")
            else:
                self.send_bytes(b"Report unavailable.\n", "text/plain", HTTPStatus.NOT_FOUND)
            return
        self.send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("temp/server-resource-monitor/config.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/server-resource-monitor"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--refresh-seconds", type=int, default=20)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.refresh_seconds < 15:
        raise SystemExit("--refresh-seconds must be at least 15")
    state = MonitorState(monitor.load_config(args.config), args.output_dir, args.refresh_seconds)
    DashboardHandler.state = state
    server = ThreadingHTTPServer((args.host, args.port), DashboardHandler)
    collector = threading.Thread(target=state.collection_loop, name="resource-collector", daemon=True)
    collector.start()
    print(f"Live dashboard: http://{args.host}:{args.port}", flush=True)
    print(f"Read-only collection interval: {args.refresh_seconds}s", flush=True)
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        state.stop_event.set()
        server.server_close()
        collector.join(timeout=5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
