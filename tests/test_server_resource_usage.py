from __future__ import annotations

import csv
import importlib.util
import io
import os
import sqlite3
import stat
import sys
import tempfile
import unittest
from datetime import date, datetime, timezone
from pathlib import Path
from unittest import mock

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "server_resource_usage.py"
SPEC = importlib.util.spec_from_file_location("server_resource_usage", SCRIPT)
assert SPEC and SPEC.loader
USAGE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = USAGE
SPEC.loader.exec_module(USAGE)


def unix(stamp: str) -> float:
    return datetime.strptime(stamp, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc).timestamp()


def node(ip: str, utilization: list[float], memory: list[float] | None = None, **extra) -> dict:
    """A reachable node; unless `memory` says otherwise every device holds a program's memory."""
    cards = [
        {"id": index, "utilization_percent": value, "memory_total_mib": 8192,
         "memory_used_mib": 4096 if memory is None else memory[index]}
        for index, value in enumerate(utilization)
    ]
    return {"ip": ip, "reachable": True, "hostname": f"host-{ip}", "cards": cards, **extra}


def snapshot(stamp: str, hcu: list[dict] | None = None, gpu: list[dict] | None = None) -> dict:
    return {"collected_at_utc": stamp, "lingchu": {"nodes": hcu or []}, "direct_gpu": {"nodes": gpu or []}}


class UsageStoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.store = USAGE.UsageStore(self.root / "usage.sqlite3")

    def hourly(self) -> dict[tuple[str, str], sqlite3.Row]:
        db = sqlite3.connect(str(self.store.path))
        db.row_factory = sqlite3.Row
        try:
            rows = db.execute("SELECT * FROM usage_hourly").fetchall()
        finally:
            db.close()
        hours = [datetime.fromtimestamp(row["hour_utc"], timezone.utc).strftime("%H") for row in rows]
        return {(row["node"], hour): row for row, hour in zip(rows, hours)}

    def test_readings_are_weighted_by_the_time_they_stand_for(self) -> None:
        readings = [
            snapshot("20260917T020000Z", [node("192.0.2.1", [100, 0])]),  # first reading: a nominal 20 s
            snapshot("20260917T020020Z", [node("192.0.2.1", [100, 100])]),  # 20 s since the last one
            snapshot("20260917T023020Z", [node("192.0.2.1", [0, 0])]),  # after a 30 min silence: nominal 20 s
        ]
        self.assertTrue(self.store.is_empty())
        self.assertEqual([self.store.record_snapshot(item) for item in readings], [1, 1, 1])
        self.assertEqual([self.store.record_snapshot(item) for item in readings], [0, 0, 0])  # nothing counted twice

        rows = self.hourly()
        first = rows[("192.0.2.1", "01")]
        self.assertEqual((first["observed_seconds"], first["card_seconds"], first["busy_card_seconds"]), (20, 40, 20))
        self.assertEqual((first["util_card_seconds"], first["used_card_seconds"], first["samples"]), (20, 40, 1))
        second = rows[("192.0.2.1", "02")]
        self.assertEqual((second["observed_seconds"], second["card_seconds"]), (40, 80))
        self.assertEqual((second["busy_card_seconds"], second["util_card_seconds"], second["samples"]), (40, 40, 2))
        self.assertEqual(second["vram_used_mib_seconds"] * 2, second["vram_total_mib_seconds"])

    def test_a_device_running_a_program_is_in_use_whatever_its_load(self) -> None:
        # One node through a day's hour: a training job holds every device but mostly waits on data.
        for stamp in ("20260917T020100Z", "20260917T020120Z", "20260917T020140Z"):
            waiting = node("192.0.2.1", [0, 1, 1, 34], memory=[65046, 65096, 65220, 64802])
            mixed = node("192.0.2.2", [0, 0, 100, 0], memory=[60000, 4, 20, 0])  # held, idle, computing, idle
            self.store.record_snapshot(snapshot(stamp, [waiting, mixed]))
        report = self.store.report("day", date(2026, 9, 17), now_unix=unix("20260917T030000Z"))
        nodes = {item["node"]: item["totals"] for item in report["groups"][0]["nodes"]}
        self.assertEqual((nodes["192.0.2.1"]["usage"], nodes["192.0.2.1"]["util"]), (100.0, 9.0))
        self.assertEqual(nodes["192.0.2.1"]["gpu_hours_used"], nodes["192.0.2.1"]["gpu_hours_observed"])
        self.assertEqual((nodes["192.0.2.2"]["usage"], nodes["192.0.2.2"]["util"], nodes["192.0.2.2"]["busy"]),
                         (50.0, 25.0, 25.0))
        self.assertEqual(report["fleet"]["totals"]["usage"], 75.0)
        self.assertEqual(report["fleet"]["buckets"][10]["usage"], 75.0)
        self.assertFalse(report["estimated"])
        self.assertNotIn("估算", USAGE.report_markdown(report))

    def test_a_ledger_from_before_in_use_time_was_recorded_is_estimated(self) -> None:
        db = sqlite3.connect(str(self.store.path))
        try:  # the ledger as the first version made it: no in-use column, one hour with half the devices computing
            db.executescript("DROP TABLE usage_hourly; DROP TABLE usage_retired; CREATE TABLE usage_hourly ("
                             "node TEXT NOT NULL, hour_utc INTEGER NOT NULL, kind TEXT NOT NULL, cluster TEXT NOT NULL, "
                             "observed_seconds REAL NOT NULL DEFAULT 0, card_seconds REAL NOT NULL DEFAULT 0, "
                             "busy_card_seconds REAL NOT NULL DEFAULT 0, util_card_seconds REAL NOT NULL DEFAULT 0, "
                             "vram_used_mib_seconds REAL NOT NULL DEFAULT 0, vram_total_mib_seconds REAL NOT NULL DEFAULT 0, "
                             "samples INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (node, hour_utc));")
            rows = ((unix("20260917T010000Z"), 3600, 1800, 3, 4),  # half computing, three quarters of memory held
                    (unix("20260917T000000Z"), 5400, 2700, 1, 4))  # three quarters computing, little memory held
            db.executemany("INSERT INTO usage_hourly VALUES ('192.0.2.1', ?, 'HCU', 'HCU', 3600, 7200, ?, ?, ?, ?, 180)",
                           [(int(hour), *rest) for hour, *rest in rows])
            db.execute("INSERT INTO usage_nodes VALUES ('192.0.2.1', 'HCU', 'HCU', 'host-192.0.2.1', ?)",
                       (unix("20260917T015940Z"),))
            db.commit()
        finally:
            db.close()
        store = USAGE.UsageStore(self.store.path)  # opening it adds the column; old rows stay unknown
        now = unix("20260917T040000Z")
        old = store.report("day", date(2026, 9, 17), now_unix=now)
        hours = old["groups"][0]["nodes"][0]["buckets"]
        self.assertEqual((hours[9]["usage"], hours[9]["busy"]), (75.0, 50.0))  # at least the memory share was in use
        self.assertEqual((hours[8]["usage"], hours[8]["busy"]), (75.0, 75.0))  # at least what computed was in use
        self.assertTrue(old["estimated"])
        self.assertIn("使用率可能偏低", USAGE.report_markdown(old))
        self.assertIn("使用率可能偏低", USAGE.report_html(old))

        for stamp in ("20260917T030100Z", "20260917T030120Z"):
            store.record_snapshot(snapshot(stamp, [node("192.0.2.1", [0, 0])]))  # programs loaded, not computing
        mixed = store.report("day", date(2026, 9, 17), now_unix=now)
        buckets = mixed["groups"][0]["nodes"][0]["buckets"]
        self.assertEqual((buckets[9]["usage"], buckets[9]["estimated"]), (75.0, True))
        self.assertEqual((buckets[11]["usage"], buckets[11]["estimated"]), (100.0, False))
        self.assertTrue(mixed["estimated"])
        tomorrow = store.report("day", date(2026, 9, 18), now_unix=now)
        self.assertFalse(tomorrow["estimated"])

    def test_a_reading_across_the_hour_is_split_between_both_hours(self) -> None:
        self.store.record_snapshot(snapshot("20260917T025950Z", [node("192.0.2.1", [50])]))
        self.store.record_snapshot(snapshot("20260917T030010Z", [node("192.0.2.1", [50])]))
        rows = self.hourly()
        self.assertEqual(rows[("192.0.2.1", "02")]["observed_seconds"], 30)  # 20 s nominal + 10 s up to the hour
        self.assertEqual((rows[("192.0.2.1", "03")]["observed_seconds"], rows[("192.0.2.1", "03")]["samples"]), (10, 1))

    def test_only_real_readings_are_counted(self) -> None:
        skipped = [
            node("192.0.2.2", [90], kept=True, stale_seconds=600),
            node("192.0.2.3", [90], stale_seconds=40),
            {"ip": "192.0.2.4", "reachable": False, "error": "timeout"},
            {"ip": "192.0.2.5", "reachable": True, "cards": []},
        ]
        direct = node("192.0.2.9:22", [80], endpoint="192.0.2.9:22", observed_at_unix=unix("20260917T020005Z"))
        stored = self.store.record_snapshot(snapshot("20260917T020000Z", [node("192.0.2.1", [10])], skipped + [direct]))
        self.assertEqual(stored, 2)
        self.assertEqual(sorted({name for name, _ in self.hourly()}), ["192.0.2.1", "192.0.2.9:22"])
        self.assertEqual(self.store.record_snapshot({"collected_at_utc": "not a time"}), 0)
        samples = USAGE.snapshot_samples(snapshot("20260917T020000Z", gpu=[direct]))
        self.assertEqual(samples[0]["cluster"], "Direct NVIDIA")
        self.assertEqual(samples[0]["observed_unix"], unix("20260917T020005Z"))

    def test_only_servers_monitored_now_are_reported(self) -> None:
        old = {"cluster": "HCU"}
        for stamp in ("20260917T010000Z", "20260917T010020Z", "20260917T050000Z", "20260917T050020Z"):
            hcu = [node(ip, [100], **old) for ip in ("192.0.2.1", "192.0.2.2", "192.0.2.7")]
            self.store.record_snapshot(snapshot(stamp, hcu, [node("192.0.2.9:22", [50])]))
        everything = self.store.report("day", date(2026, 9, 17))
        self.assertEqual(sum(len(group["nodes"]) for group in everything["groups"]), 4)

        servers = {  # 192.0.2.7 and 192.0.2.9:22 are no longer monitored; 192.0.2.3 has not been read yet
            "192.0.2.1": {"kind": "HCU", "cluster": "New HCU", "since": 0},
            "192.0.2.2": {"kind": "HCU", "cluster": "New HCU", "since": unix("20260917T040000Z")},
            "192.0.2.3": {"kind": "HCU", "cluster": "New HCU", "since": 0},
        }
        current = USAGE.UsageStore(self.store.path, servers=servers)
        report = current.report("day", date(2026, 9, 17))
        self.assertEqual([group["name"] for group in report["groups"]], ["New HCU"])
        nodes = {item["node"]: item for item in report["groups"][0]["nodes"]}
        self.assertEqual(sorted(nodes), ["192.0.2.1", "192.0.2.2", "192.0.2.3"])
        self.assertEqual(nodes["192.0.2.1"]["totals"]["gpu_hours_observed"], round(80 / 3600, 2))
        self.assertEqual(nodes["192.0.2.2"]["totals"]["gpu_hours_observed"], round(40 / 3600, 2))  # since 12:00 local
        self.assertIsNone(nodes["192.0.2.2"]["buckets"][9])
        self.assertIsNotNone(nodes["192.0.2.1"]["buckets"][9])
        self.assertIsNone(nodes["192.0.2.3"]["totals"])
        self.assertEqual(report["fleet"]["totals"]["gpu_hours_observed"], round(120 / 3600, 2))
        self.assertNotIn("192.0.2.7", USAGE.report_csv(report))
        self.assertIn("| 服务器 | 192.0.2.3 | – |", USAGE.report_markdown(report))

        later = [node("192.0.2.1", [100]), node("192.0.2.7", [100])]
        self.assertEqual(current.record_snapshot(snapshot("20260917T050040Z", later, [node("192.0.2.9:22", [50])])), 1)
        early = USAGE.UsageStore(self.store.path, servers={"192.0.2.2": dict(servers["192.0.2.2"])})
        self.assertEqual(early.record_snapshot(snapshot("20260917T030000Z", [node("192.0.2.2", [100])])), 0)
        self.assertEqual(early.day_range(), (date(2026, 9, 17), date(2026, 9, 17)))
        nobody = USAGE.UsageStore(self.store.path, servers={"192.0.2.3": servers["192.0.2.3"]})
        self.assertEqual(nobody.day_range(), (None, None))
        self.assertEqual(nobody.report("day", date(2026, 9, 17))["groups"], [])
        self.assertEqual(USAGE.parse_since("2026-09-17T12:00:00+08:00"), unix("20260917T040000Z"))
        self.assertEqual(USAGE.parse_since("2026-09-17 12:00"), unix("20260917T040000Z"))
        self.assertEqual(USAGE.parse_since(None), 0.0)

    def test_another_machine_at_the_same_address_starts_afresh(self) -> None:
        for stamp in ("20260917T010100Z", "20260917T010120Z"):
            self.store.record_snapshot(snapshot(stamp, [node("192.0.2.1", [100], hostname="job-a-worker-0")]))
        self.store.record_snapshot(snapshot("20260917T010140Z", [node("192.0.2.1", [100], hostname="")]))
        self.assertEqual(self.hourly()[("192.0.2.1", "01")]["observed_seconds"], 60)  # no name given: same machine

        for stamp in ("20260917T012000Z", "20260917T012020Z"):
            self.store.record_snapshot(snapshot(stamp, [node("192.0.2.1", [0], hostname="job-b-worker-3")]))
        row = self.hourly()[("192.0.2.1", "01")]
        self.assertEqual((row["observed_seconds"], row["util_card_seconds"]), (40, 0))
        db = sqlite3.connect(str(self.store.path))
        try:
            retired = db.execute("SELECT node, hostname, observed_seconds FROM usage_retired").fetchall()
        finally:
            db.close()
        self.assertEqual(retired, [("192.0.2.1", "job-a-worker-0", 60.0)])
        report = self.store.report("day", date(2026, 9, 17))
        self.assertEqual(report["fleet"]["totals"]["util"], 0.0)
        self.assertEqual(report["groups"][0]["nodes"][0]["hostname"], "job-b-worker-3")

    def test_day_report_uses_local_days_and_reports_coverage(self) -> None:
        cluster = {"cluster": "New HCU"}
        readings = (("20260916T155950Z", [100, 100]), ("20260916T160010Z", [100, 0]), ("20260916T160030Z", [100, 0]))
        for stamp, values in readings:
            hcu = [node("192.0.2.1", values, **cluster), node("192.0.2.2", [0, 0], memory=[0, 0], **cluster)]
            self.store.record_snapshot(snapshot(stamp, hcu, [node("192.0.2.9:22", [50])]))
        report = self.store.report("day", date(2026, 9, 17), now_unix=unix("20260916T170000Z"))  # 01:00 local
        self.assertEqual((report["key"], report["title"]), ("2026-09-17", "2026 年 9 月 17 日（周四）"))
        self.assertEqual((report["previous"], report["next"], report["complete"]), ("2026-09-16", None, False))
        self.assertEqual((len(report["bucket_labels"]), report["bucket_elapsed"][:2]), (24, [3600, 0]))
        self.assertEqual([group["name"] for group in report["groups"]], ["New HCU", "Direct NVIDIA"])

        first = report["groups"][0]["nodes"][0]
        midnight = first["buckets"][0]  # 00:00-01:00 local holds 10 s + 20 s of readings at [100, 0]
        self.assertEqual((midnight["util"], midnight["busy"], midnight["cards"]), (50.0, 50.0, 2.0))
        self.assertEqual(midnight["usage"], 100.0)  # the second device computes nothing but still holds a program
        self.assertEqual((midnight["vram"], midnight["coverage"]), (50.0, round(100 * 30 / 3600, 1)))
        self.assertIsNone(first["buckets"][1])
        group = report["groups"][0]["totals"]
        self.assertEqual((group["usage"], group["util"], group["busy"], group["cards"]), (50.0, 25.0, 25.0, 4.0))
        self.assertEqual(report["fleet"]["totals"]["cards"], 5.0)
        self.assertEqual(report["fleet"]["totals"]["usage"], 60.0)  # 3 of 5 devices hold a program
        self.assertEqual(report["fleet"]["totals"]["gpu_hours_used"], round((60 + 30) / 3600, 2))

        yesterday = self.store.report("day", date(2026, 9, 16), now_unix=unix("20260916T170000Z"))
        self.assertTrue(yesterday["complete"])
        self.assertEqual(yesterday["next"], "2026-09-17")
        # 23:59:30-23:59:50 at [100, 100], then the 10 s before midnight of the next reading at [100, 0]
        self.assertEqual(yesterday["groups"][0]["nodes"][0]["buckets"][23]["util"], 83.3)

    def test_week_and_month_reports_use_daily_buckets(self) -> None:
        self.store.record_snapshot(snapshot("20260917T020000Z", [node("192.0.2.1", [60])]))
        now = unix("20260917T040000Z")
        week = self.store.report("week", date(2026, 9, 17), now_unix=now)
        self.assertEqual((week["key"], week["start"], week["end"]), ("2026-W38", "2026-09-14", "2026-09-20"))
        self.assertEqual(week["bucket_labels"], ["周一", "周二", "周三", "周四", "周五", "周六", "周日"])
        self.assertEqual([index for index, bucket in enumerate(week["fleet"]["buckets"]) if bucket], [3])
        self.assertEqual((week["previous"], week["next"]), ("2026-09-07", None))
        month = self.store.report("month", date(2026, 9, 17), now_unix=now)
        self.assertEqual((month["key"], len(month["bucket_labels"]), month["previous"]), ("2026-09", 30, "2026-08-01"))
        self.assertEqual(month["fleet"]["buckets"][16]["util"], 60.0)
        self.assertEqual(self.store.report("month", date(2026, 8, 3), now_unix=now)["next"], "2026-09-01")
        with self.assertRaises(ValueError):
            self.store.report("year", date(2026, 9, 17))
        self.assertEqual(self.store.day_range(), (date(2026, 9, 17), date(2026, 9, 17)))

    def test_logs_are_written_as_csv_and_markdown(self) -> None:
        self.store.record_snapshot(snapshot("20260917T020000Z", [node("192.0.2.1", [60, 20], cluster="New HCU")]))
        now = unix("20260917T040000Z")
        stem = USAGE.write_report_files(self.store, self.root / "usage", "day", date(2026, 9, 17), now)
        self.assertEqual(stem, self.root / "usage" / "daily" / "2026-09-17")
        raw = stem.with_suffix(".csv").read_bytes()
        self.assertTrue(raw.startswith(b"\xef\xbb\xbf"))  # spreadsheet programs need the mark to read Chinese
        table = list(csv.reader(io.StringIO(raw.decode("utf-8-sig"))))
        self.assertEqual(table[0][:6], ["统计周期", "范围类型", "名称", "小时", "显卡数", "使用率(%)"])
        self.assertEqual(table[0][8:10], ["平均负载(%)", "计算中占比(%)"])
        self.assertEqual(len(table), 1 + 3 * 25)  # fleet, cluster and server: a whole-day line plus 24 hours each
        self.assertEqual(table[1][:6], ["2026-09-17", "合计", "全部服务器", "全部", "2.0", "100.0"])
        hour = next(row for row in table if row[1] == "服务器" and row[3] == "09:00–10:00")
        self.assertEqual((hour[2], hour[5], hour[8], hour[9]), ("192.0.2.1", "100.0", "40.0", "100.0"))
        text = stem.with_suffix(".md").read_text(encoding="utf-8")
        self.assertIn("# 服务器用量日志：2026 年 9 月 17 日（周四）", text)
        self.assertIn("统计周期尚未结束", text)
        self.assertIn("| 服务器 | 192.0.2.1 | 2 | 100.0% | 0.0 | 0.0 | 40.0% |", text)
        self.assertIn("## 每小时使用率（%）", text)
        self.assertIn("程序全天都在跑，使用率就是 100%", text)

        name, content_type, body = USAGE.export(self.store, "week", date(2026, 9, 17), "md")
        self.assertEqual((name, content_type), ("gpu-usage-2026-W38.md", "text/markdown; charset=utf-8"))
        self.assertIn("服务器用量周报", body.decode("utf-8"))
        self.assertEqual(USAGE.export(self.store, "month", date(2026, 9, 17), "csv")[0], "gpu-usage-2026-09.csv")
        with self.assertRaises(ValueError):
            USAGE.export(self.store, "day", date(2026, 9, 17), "docx")

    def fake_browser(self, body: str) -> str:
        """A stand-in for a headless browser: a script that gets the same command line."""
        path = self.root / "fake-browser"
        path.write_text("#!/usr/bin/env python3\nimport sys\nfrom pathlib import Path\n"
                        "args = sys.argv[1:]\n"
                        "target = [a.split('=', 1)[1] for a in args if a.startswith('--print-to-pdf=')][0]\n"
                        "source = Path(args[-1][len('file://'):]).read_text(encoding='utf-8')\n" + body + "\n",
                        encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
        return str(path)

    def test_report_document_is_laid_out_for_paper(self) -> None:
        cluster = {"cluster": "New HCU"}
        for stamp in ("20260917T020100Z", "20260917T020120Z", "20260917T030100Z", "20260917T030120Z"):
            busy = [node("192.0.2.1", [100, 100], hostname="job<b>-worker-0", **cluster),
                    node("192.0.2.2", [0, 20], memory=[0, 4096], **cluster)]
            self.store.record_snapshot(snapshot(stamp, busy, [node("192.0.2.9:22", [50])]))
        servers = {name: {"kind": "HCU", "cluster": "New HCU", "since": 0} for name in ("192.0.2.1", "192.0.2.2", "192.0.2.3")}
        store = USAGE.UsageStore(self.store.path, servers=servers)
        report = store.report("day", date(2026, 9, 17), now_unix=unix("20260917T160000Z"))
        document = USAGE.report_html(report)
        self.assertTrue(document.startswith("<!doctype html>"))
        self.assertIn("<h1>显卡用量日报</h1>", document)
        self.assertIn("2026 年 9 月 17 日（周四）", document)
        self.assertIn("3 台服务器 · 4 张显卡", document)
        self.assertIn("size:A4 landscape", document)
        self.assertIn('<td class="c s5">100</td>', document)
        self.assertIn('<td class="c s3">50</td>', document)
        self.assertIn("<span>使用率</span><strong>75.0%</strong>", document)
        self.assertIn("<span>平均负载（参考）</span><strong>55.0%</strong>", document)
        self.assertIn('<td class="c none">–</td>', document)
        self.assertIn("job&lt;b&gt;-worker-0", document)
        self.assertNotIn("job<b>", document)
        self.assertIn('192.0.2.3</td><td class="quiet" colspan="7">这段时间没有数据</td>', document)
        self.assertNotIn("192.0.2.9", document)
        self.assertNotIn("<script", document)
        self.assertNotIn("http", document)  # nothing is fetched from anywhere
        self.assertIn("<script>", USAGE.report_html(report, auto_print=True))
        self.assertIn('<span class="notice">请用打印</span>', USAGE.report_html(report, notice="请用打印"))

        points = USAGE.report_points(report)
        self.assertEqual(points[0], "使用率最高的服务器是 192.0.2.1（100.0%），最低的是 192.0.2.2（50.0%）。")
        self.assertIn("全部 3 台服务器的数据覆盖都不到一半", points[-1])
        week = USAGE.report_html(store.report("week", date(2026, 9, 17)))
        self.assertIn("<h1>显卡用量周报</h1>", week)
        self.assertIn("<th>周四</th>", week)
        empty = USAGE.report_html(store.report("day", date(2026, 9, 1)))
        self.assertIn("这段时间没有采集到数据。", empty)
        self.assertEqual(USAGE.report_points(store.report("day", date(2026, 9, 1))), [])

    def test_pdf_is_printed_by_a_browser_on_this_machine(self) -> None:
        self.store.record_snapshot(snapshot("20260917T020100Z", [node("192.0.2.1", [100])]))
        good = self.fake_browser("assert '显卡用量周报' in source and '--headless' in args\n"
                                 "Path(target).write_bytes(b'%PDF-1.7 fake')")
        self.assertEqual(USAGE.find_pdf_browser(good), good)
        self.assertIsNone(USAGE.find_pdf_browser(str(self.root / "missing")))
        name, content_type, body = USAGE.export(self.store, "week", date(2026, 9, 17), "pdf", good)
        self.assertEqual((name, content_type, body), ("gpu-usage-2026-W38.pdf", "application/pdf", b"%PDF-1.7 fake"))
        self.assertEqual(list(Path(tempfile.gettempdir()).glob("gpu-usage-report-*")), [])

        broken = self.fake_browser("sys.stderr.write('cannot open display\\n'); sys.exit(3)")
        with self.assertRaises(USAGE.PdfUnavailable) as failure:
            USAGE.html_to_pdf("<p>x</p>", broken)
        self.assertEqual(str(failure.exception), "fake-browser exited 3: cannot open display")
        slow = self.fake_browser("import time; time.sleep(5)")
        with self.assertRaises(USAGE.PdfUnavailable) as failure:
            USAGE.html_to_pdf("<p>x</p>", slow, timeout=0.5)
        self.assertIn("did not finish", str(failure.exception))
        with mock.patch.object(USAGE, "find_pdf_browser", return_value=None):
            with self.assertRaises(USAGE.PdfUnavailable):
                USAGE.export(self.store, "day", date(2026, 9, 17), "pdf")

    def test_log_writer_catches_up_and_closes_each_day(self) -> None:
        for stamp in ("20260915T020000Z", "20260916T020000Z", "20260917T020000Z"):
            self.store.record_snapshot(snapshot(stamp, [node("192.0.2.1", [60])]))
        writer = USAGE.UsageLogWriter(self.store, self.root / "usage", interval_seconds=600)
        now = unix("20260917T040000Z")
        self.assertEqual(writer.catch_up(now), 2)
        self.assertEqual(writer.catch_up(now), 0)
        daily = self.root / "usage" / "daily"
        os.utime(daily / "2026-09-16.md", (unix("20260916T155000Z"),) * 2)  # written at 23:50, a day still open
        self.assertEqual(writer.catch_up(now), 1)
        self.assertEqual(writer.catch_up(now), 0)
        self.assertEqual(sorted(path.name for path in daily.glob("*.md")), ["2026-09-15.md", "2026-09-16.md"])
        self.assertTrue((self.root / "usage" / "weekly" / "2026-W38.csv").is_file())
        self.assertTrue((self.root / "usage" / "monthly" / "2026-09.md").is_file())

        self.assertTrue(writer.write_if_due(now))
        self.assertTrue((daily / "2026-09-17.md").is_file())
        self.assertFalse(writer.write_if_due(now + 300))
        self.assertTrue(writer.write_if_due(now + 601))
        (daily / "2026-09-17.md").unlink()
        self.assertTrue(writer.write_if_due(unix("20260917T160500Z")))  # 00:05 on the 18th: yesterday is closed
        self.assertIn("生成时间 2026-09-18 00:05:00", (daily / "2026-09-17.md").read_text(encoding="utf-8"))
        self.assertTrue((daily / "2026-09-18.md").is_file())

    def test_page_template_is_self_contained(self) -> None:
        self.assertIn("服务器用量统计", USAGE.USAGE_PAGE)
        self.assertIn("/api/usage", USAGE.USAGE_PAGE)
        self.assertNotIn("__", USAGE.USAGE_PAGE.replace("__proto__", ""))


if __name__ == "__main__":
    unittest.main()
