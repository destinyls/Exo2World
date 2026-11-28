from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from datetime import date
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
MONITOR_SCRIPT = SCRIPTS / "server_resource_monitor.py"
DASHBOARD_SCRIPT = SCRIPTS / "server_resource_dashboard.py"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


MONITOR = load_module("server_resource_monitor", MONITOR_SCRIPT)
USAGE = load_module("server_resource_usage", SCRIPTS / "server_resource_usage.py")
DASHBOARD = load_module("server_resource_dashboard", DASHBOARD_SCRIPT)


class ServerResourceDashboardTest(unittest.TestCase):
    def test_loads_latest_existing_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            snapshots = output_dir / "snapshots"
            snapshots.mkdir()
            older = {"collected_at_utc": "20260917T010000Z"}
            newer = {"collected_at_utc": "20260917T020000Z"}
            (snapshots / "20260917T010000Z.json").write_text(json.dumps(older), encoding="utf-8")
            (snapshots / "20260917T020000Z.json").write_text(json.dumps(newer), encoding="utf-8")

            state = DASHBOARD.MonitorState({}, output_dir, 60)

            self.assertEqual(state.status()["revision"], newer["collected_at_utc"])

    def test_failed_collection_retains_last_successful_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            snapshots = output_dir / "snapshots"
            snapshots.mkdir()
            previous = {"collected_at_utc": "20260917T020000Z"}
            (snapshots / "20260917T020000Z.json").write_text(json.dumps(previous), encoding="utf-8")
            failed = {
                "summary": {"reachable_lingchu_nodes": 0},
                "lingchu": {"error": "SSH timeout"},
            }
            state = DASHBOARD.MonitorState({}, output_dir, 60)

            with mock.patch.object(MONITOR, "collect_snapshot", return_value=failed):
                state.collect_once()

            self.assertEqual(state.latest_snapshot(), previous)
            self.assertEqual(state.status()["last_error"], "SSH timeout")
            self.assertFalse(state.status()["collecting"])


def full_snapshot(stamp: str) -> dict:
    snapshot = {
        "collected_at_utc": stamp,
        "collected_at_local": stamp,
        "lingchu": {
            "reachable": True,
            "nodes": [
                {
                    "ip": "192.0.2.1",
                    "reachable": True,
                    "cards": [
                        {"id": 0, "utilization_percent": 90.0, "memory_used_mib": 4096, "memory_total_mib": 8192}
                    ],
                },
            ],
        },
        "direct_gpu": {"enabled": False, "reachable": False, "nodes": []},
        "westlake": {"enabled": False, "reachable": False, "jobs": [], "nodes": []},
    }
    snapshot["summary"] = MONITOR.summarize(snapshot)
    snapshot["tasks"] = MONITOR.aggregate_tasks(snapshot)
    return snapshot


def write_snapshot(output_dir: Path, snapshot: dict) -> None:
    (output_dir / "snapshots").mkdir(exist_ok=True)
    path = output_dir / "snapshots" / f"{snapshot['collected_at_utc']}.json"
    path.write_text(json.dumps(snapshot), encoding="utf-8")


class DashboardLiveFeaturesTest(unittest.TestCase):
    def test_history_is_loaded_from_snapshots_and_extended_by_new_ones(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            write_snapshot(output_dir, full_snapshot("20260917T010000Z"))
            write_snapshot(output_dir, {"collected_at_utc": "20260917T020000Z"})
            (output_dir / "snapshots" / "20260917T030000Z.json").write_text("not json", encoding="utf-8")
            state = DASHBOARD.MonitorState({}, output_dir, 60)
            self.assertEqual([point["t"] for point in state.history_points()], ["20260917T010000Z", "20260917T020000Z"])
            self.assertEqual(state.history_points()[0]["hcu_active"], 1)

            fresh = full_snapshot("20260917T040000Z")
            with mock.patch.object(MONITOR, "collect_snapshot", return_value=fresh):
                with mock.patch.object(MONITOR, "write_reports"):
                    state.collect_once()
            self.assertEqual(state.history_points()[-1]["t"], "20260917T040000Z")

    def test_error_stays_visible_until_the_next_attempt_finishes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            state = DASHBOARD.MonitorState({}, Path(temporary_directory), 60)
            failed = {"summary": {"reachable_lingchu_nodes": 0}, "lingchu": {"error": "SSH timeout"}}
            with mock.patch.object(MONITOR, "collect_snapshot", return_value=failed):
                state.collect_once()
            seen_during_retry = {}

            def retry(_config: dict) -> dict:
                seen_during_retry.update(state.status())
                return full_snapshot("20260917T040000Z")

            with mock.patch.object(MONITOR, "collect_snapshot", side_effect=retry):
                with mock.patch.object(MONITOR, "write_reports"):
                    state.collect_once()
            self.assertTrue(seen_during_retry["collecting"])
            self.assertEqual(seen_during_retry["last_error"], "SSH timeout")
            self.assertEqual(state.status()["last_error"], "")

    def test_page_is_rendered_from_memory_with_report_file_as_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            write_snapshot(output_dir, full_snapshot("20260917T010000Z"))
            (output_dir / "latest.html").write_text("report written earlier", encoding="utf-8")
            state = DASHBOARD.MonitorState({}, output_dir, 60)
            handler = type("Handler", (DASHBOARD.DashboardHandler,), {"state": state})
            server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
            thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
            thread.start()

            def get(path: str) -> str:
                with urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}{path}", timeout=5) as response:
                    return response.read().decode("utf-8")

            try:
                page = get("/")
                self.assertIn("Compute operations", page)
                self.assertIn('"collected_at_utc": "20260917T010000Z"', page)
                self.assertEqual(json.loads(get("/api/status"))["template"], MONITOR.DASHBOARD_TEMPLATE_VERSION)
                points = json.loads(get("/api/history"))["points"]
                self.assertEqual([point["t"] for point in points], ["20260917T010000Z"])
                state.snapshot = {"collected_at_utc": "20260917T020000Z"}
                self.assertEqual(get("/"), "report written earlier")
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

    def test_direct_node_readings_survive_a_restart(self) -> None:
        MONITOR._DIRECT_LAST_GOOD.clear()
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            older = full_snapshot("20260917T010000Z")
            older["direct_gpu"] = {"reachable": True, "nodes": [
                {"endpoint": "192.0.2.60:22", "ip": "192.0.2.60:22", "reachable": True, "hostname": "from-snapshot"},
                {"endpoint": "192.0.2.61:22", "ip": "192.0.2.61:22", "reachable": True, "hostname": "older"},
            ]}
            write_snapshot(output_dir, older)
            saved = {"192.0.2.61:22": {"endpoint": "192.0.2.61:22", "ip": "192.0.2.61:22", "reachable": True,
                                       "hostname": "from-file", "observed_at_unix": 1789610400}}
            (output_dir / DASHBOARD.READINGS_FILE).write_text(json.dumps(saved), encoding="utf-8")

            state = DASHBOARD.MonitorState({}, output_dir, 60)
            held = MONITOR.direct_gpu_readings()
            self.assertEqual(held["192.0.2.60:22"]["hostname"], "from-snapshot")
            self.assertEqual(held["192.0.2.61:22"]["hostname"], "from-file")  # the newer of the two sources

            (output_dir / DASHBOARD.READINGS_FILE).unlink()
            with mock.patch.object(MONITOR, "collect_snapshot", return_value=full_snapshot("20260917T040000Z")):
                with mock.patch.object(MONITOR, "write_reports"):
                    state.collect_once()
            rewritten = json.loads((output_dir / DASHBOARD.READINGS_FILE).read_text(encoding="utf-8"))
            self.assertEqual(sorted(rewritten), ["192.0.2.60:22", "192.0.2.61:22"])
        MONITOR._DIRECT_LAST_GOOD.clear()

    def test_usage_is_backfilled_recorded_and_served(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            write_snapshot(output_dir, full_snapshot("20260917T010000Z"))
            write_snapshot(output_dir, full_snapshot("20260917T010020Z"))
            state = DASHBOARD.MonitorState({}, output_dir, 60)
            self.assertTrue(state.status()["usage"])
            backfilled = state.usage_store.report("day", date(2026, 9, 17))["fleet"]["totals"]
            self.assertEqual((backfilled["util"], backfilled["gpu_hours_observed"]), (90.0, round(40 / 3600, 2)))

            fresh = full_snapshot("20260917T010040Z")
            with mock.patch.object(MONITOR, "collect_snapshot", return_value=fresh):
                with mock.patch.object(MONITOR, "write_reports"):
                    state.collect_once()
            self.assertEqual(state.status()["usage_error"], "")
            self.assertTrue(any((output_dir / "usage" / "daily").glob("*.md")))

            handler = type("Handler", (DASHBOARD.DashboardHandler,), {"state": state})
            server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
            thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}"
            try:
                with urllib.request.urlopen(f"{base}/usage", timeout=5) as response:
                    self.assertIn("服务器用量统计", response.read().decode("utf-8"))
                with urllib.request.urlopen(f"{base}/api/usage?period=day&date=2026-09-17", timeout=5) as response:
                    report = json.loads(response.read().decode("utf-8"))
                self.assertEqual((report["key"], report["groups"][0]["nodes"][0]["node"]), ("2026-09-17", "192.0.2.1"))
                self.assertEqual(report["fleet"]["totals"]["gpu_hours_observed"], round(60 / 3600, 2))
                url = f"{base}/usage/export?period=week&date=2026-09-17&format=csv"
                with urllib.request.urlopen(url, timeout=5) as response:
                    disposition = response.headers["Content-Disposition"]
                    self.assertEqual(disposition, 'attachment; filename="gpu-usage-2026-W38.csv"')
                    self.assertTrue(response.read().startswith(b"\xef\xbb\xbf"))
                with self.assertRaises(urllib.error.HTTPError) as bad:
                    urllib.request.urlopen(f"{base}/api/usage?period=year", timeout=5)
                self.assertEqual(bad.exception.code, 400)
                state.usage_store = None
                with self.assertRaises(urllib.error.HTTPError) as off:
                    urllib.request.urlopen(f"{base}/usage", timeout=5)
                self.assertEqual(off.exception.code, 503)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

    def test_usage_covers_only_the_configured_servers(self) -> None:
        config = {
            "lingchu": {"enabled": False, "name": "Old HCU", "nodes": ["192.0.2.7"]},
            "additional_hcu_clusters": [
                {"name": "New HCU", "nodes": ["192.0.2.1"], "usage_since": "2026-09-17T12:00:00+08:00"},
                {"nodes": ["192.0.2.2"]},
                {"enabled": False, "nodes": ["192.0.2.8"]},
            ],
            "direct_gpu": {"nodes": [{"host": "192.0.2.9", "port": "22"},
                                     {"host": "192.0.2.10", "port": 22, "usage_exclude": True}]},
        }
        servers = DASHBOARD.usage_servers(config)
        self.assertEqual(sorted(servers), ["192.0.2.1", "192.0.2.2", "192.0.2.9:22"])
        self.assertEqual(DASHBOARD.usage_excluded(config), ["192.0.2.10:22"])  # monitored, but kept out of usage
        self.assertEqual(servers["192.0.2.1"], {"kind": "HCU", "cluster": "New HCU", "since": 1789617600.0})
        self.assertEqual((servers["192.0.2.2"]["cluster"], servers["192.0.2.2"]["since"]), ("HCU cluster 1", 0.0))
        self.assertEqual(servers["192.0.2.9:22"]["cluster"], "Direct NVIDIA")
        self.assertEqual(DASHBOARD.usage_servers({"direct_gpu": {"enabled": False, "nodes": [{"host": "x", "port": 1}]}}), {})

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            write_snapshot(output_dir, full_snapshot("20260917T030000Z"))  # 11:00 local: before "usage_since"
            gone = full_snapshot("20260917T050000Z")
            gone["lingchu"]["nodes"].append(dict(gone["lingchu"]["nodes"][0], ip="192.0.2.7"))
            gone["direct_gpu"]["nodes"].append(dict(gone["lingchu"]["nodes"][0], ip="192.0.2.10:22"))
            write_snapshot(output_dir, gone)
            state = DASHBOARD.MonitorState(config, output_dir, 60)
            self.assertEqual(state.status()["usage_error"], "")
            report = state.usage_store.report("day", date(2026, 9, 17))
            self.assertEqual(report["excluded"], ["192.0.2.10:22"])
            self.assertIn("按配置不计入统计的服务器：192.0.2.10:22。", USAGE.report_markdown(report))
            self.assertIn("按配置不计入统计的服务器：192.0.2.10:22。", USAGE.report_html(report))
            listed = {item["node"]: item for group in report["groups"] for item in group["nodes"]}
            self.assertEqual(sorted(listed), ["192.0.2.1", "192.0.2.2", "192.0.2.9:22"])
            self.assertEqual([group["name"] for group in report["groups"]],
                             ["HCU cluster 1", "New HCU", "Direct NVIDIA"])
            self.assertEqual(listed["192.0.2.1"]["totals"]["gpu_hours_observed"], round(20 / 3600, 2))
            self.assertEqual(listed["192.0.2.1"]["buckets"][10], None)  # 10:59:40–11:00 local: before the start
            self.assertEqual(report["fleet"]["totals"]["gpu_hours_observed"], round(20 / 3600, 2))

            only = {"direct_gpu": {"nodes": [{"host": "192.0.2.10", "port": 22, "usage_exclude": True}]}}
            nothing = DASHBOARD.MonitorState(only, output_dir, 60)  # every monitored server is kept out
            self.assertEqual(nothing.usage_store.servers, {})
            self.assertEqual(nothing.usage_store.report("day", date(2026, 9, 17))["groups"], [])

    def test_usage_report_is_served_as_pdf_or_as_a_printable_page(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            write_snapshot(output_dir, full_snapshot("20260917T010000Z"))
            browser = output_dir / "fake-browser"
            browser.write_text("#!/usr/bin/env python3\nimport sys\nfrom pathlib import Path\n"
                               "target = [a.split('=', 1)[1] for a in sys.argv if a.startswith('--print-to-pdf=')][0]\n"
                               "Path(target).write_bytes(b'%PDF-1.7 fake')\n", encoding="utf-8")
            browser.chmod(0o755)
            state = DASHBOARD.MonitorState({"usage": {"pdf_browser": str(browser)}}, output_dir, 60)
            self.assertEqual(state.status()["usage_pdf"], "fake-browser")
            handler = type("Handler", (DASHBOARD.DashboardHandler,), {"state": state})
            server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
            thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}"
            try:
                with urllib.request.urlopen(f"{base}/usage/report?period=day&date=2026-09-17", timeout=5) as response:
                    page = response.read().decode("utf-8")
                self.assertIn("<h1>显卡用量日报</h1>", page)
                self.assertNotIn("<script", page)
                url = f"{base}/usage/export?period=day&date=2026-09-17&format=pdf"
                with urllib.request.urlopen(url, timeout=10) as response:
                    self.assertEqual(response.headers["Content-Type"], "application/pdf")
                    self.assertEqual(response.headers["Content-Disposition"], 'attachment; filename="gpu-usage-2026-09-17.pdf"')
                    self.assertEqual(response.read(), b"%PDF-1.7 fake")
                self.assertEqual(state.status()["usage_pdf_error"], "")

                state.pdf_browser = str(output_dir / "missing")  # no browser: the printable report is offered instead
                with urllib.request.urlopen(url, timeout=10) as response:
                    self.assertTrue(response.url.endswith("/usage/report?period=day&date=2026-09-17&print=1&fallback=1"))
                    fallback = response.read().decode("utf-8")
                self.assertIn("没能直接生成 PDF 文件", fallback)
                self.assertIn("print()", fallback)
                self.assertIn("no Chromium-family browser", state.status()["usage_pdf_error"])
                with self.assertRaises(urllib.error.HTTPError) as bad:
                    urllib.request.urlopen(f"{base}/usage/export?period=year&format=pdf", timeout=5)
                self.assertEqual(bad.exception.code, 400)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

    def test_a_broken_usage_ledger_does_not_stop_collection(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            state = DASHBOARD.MonitorState({}, Path(temporary_directory), 60)
            fresh = full_snapshot("20260917T010040Z")
            with mock.patch.object(state.usage_store, "record_snapshot", side_effect=RuntimeError("disk full")):
                with mock.patch.object(MONITOR, "collect_snapshot", return_value=fresh):
                    with mock.patch.object(MONITOR, "write_reports"):
                        state.collect_once()
            self.assertEqual(state.latest_snapshot(), fresh)
            status = state.status()
            self.assertEqual((status["last_error"], status["usage_error"]), ("", "RuntimeError: disk full"))


if __name__ == "__main__":
    unittest.main()
