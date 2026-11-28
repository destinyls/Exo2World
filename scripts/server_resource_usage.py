#!/usr/bin/env python3
"""Usage accounting for the resource monitor: an hourly SQLite ledger, period reports and logs."""

from __future__ import annotations

import calendar
import csv
import io
import os
import shutil
import sqlite3
import subprocess
import tempfile
import threading
import time
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from html import escape
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

LOCAL_TIMEZONE = ZoneInfo("Asia/Singapore")
# One reading stands for the time since the previous reading of that node. After a silence longer
# than the gap limit (or for a node's first reading) it stands for a nominal interval only: the
# silence is time the node was not observed, and it is left out of every average.
MAX_SAMPLE_GAP_SECONDS = 120.0
FIRST_SAMPLE_SECONDS = 20.0
BUSY_UTILIZATION_PERCENT = 10.0
# A device is in use while a program holds it: its memory is taken, or it is computing. How hard the
# program drives the device at that moment does not matter; the live page draws the same line.
USED_MEMORY_MIB = 32.0
DIRECT_GROUP = "Direct NVIDIA"
PERIODS = {"day": "daily", "week": "weekly", "month": "monthly"}
WEEKDAYS = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")
SUMS = (
    "observed_seconds",
    "card_seconds",
    "used_card_seconds",
    "busy_card_seconds",
    "util_card_seconds",
    "vram_used_mib_seconds",
    "vram_total_mib_seconds",
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS usage_hourly (
    node TEXT NOT NULL,
    hour_utc INTEGER NOT NULL,
    kind TEXT NOT NULL,
    cluster TEXT NOT NULL,
    observed_seconds REAL NOT NULL DEFAULT 0,
    card_seconds REAL NOT NULL DEFAULT 0,
    used_card_seconds REAL,
    busy_card_seconds REAL NOT NULL DEFAULT 0,
    util_card_seconds REAL NOT NULL DEFAULT 0,
    vram_used_mib_seconds REAL NOT NULL DEFAULT 0,
    vram_total_mib_seconds REAL NOT NULL DEFAULT 0,
    samples INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (node, hour_utc)
);
CREATE INDEX IF NOT EXISTS usage_hourly_by_hour ON usage_hourly (hour_utc);
CREATE TABLE IF NOT EXISTS usage_nodes (
    node TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    cluster TEXT NOT NULL,
    hostname TEXT NOT NULL DEFAULT '',
    last_observed_unix REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS usage_retired (
    node TEXT NOT NULL,
    hostname TEXT NOT NULL,
    hour_utc INTEGER NOT NULL,
    kind TEXT NOT NULL,
    cluster TEXT NOT NULL,
    observed_seconds REAL NOT NULL DEFAULT 0,
    card_seconds REAL NOT NULL DEFAULT 0,
    used_card_seconds REAL,
    busy_card_seconds REAL NOT NULL DEFAULT 0,
    util_card_seconds REAL NOT NULL DEFAULT 0,
    vram_used_mib_seconds REAL NOT NULL DEFAULT 0,
    vram_total_mib_seconds REAL NOT NULL DEFAULT 0,
    samples INTEGER NOT NULL DEFAULT 0,
    retired_unix REAL NOT NULL,
    PRIMARY KEY (node, hostname, hour_utc)
);
"""


def parse_since(value: Any, tz: ZoneInfo = LOCAL_TIMEZONE) -> float:
    """A configured "count from here" moment as Unix time; empty means no limit."""
    if value in (None, ""):
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    moment = datetime.fromisoformat(str(value))
    return (moment if moment.tzinfo else moment.replace(tzinfo=tz)).timestamp()


def snapshot_samples(snapshot: dict[str, Any]) -> list[dict[str, Any]]:
    """One sample per node that was actually read in this snapshot; kept or stale readings are skipped."""
    try:
        taken = datetime.strptime(snapshot.get("collected_at_utc", ""), "%Y%m%dT%H%M%SZ")
    except (TypeError, ValueError):
        return []
    taken_unix = taken.replace(tzinfo=timezone.utc).timestamp()
    samples = []
    sources = (("HCU", (snapshot.get("lingchu") or {}).get("nodes", [])),
               ("GPU", (snapshot.get("direct_gpu") or {}).get("nodes", [])))
    for kind, rows in sources:
        for row in rows:
            cards = row.get("cards") or []
            real = row.get("reachable") and not row.get("kept") and not row.get("stale_seconds")
            if not real or not cards or not row.get("ip"):
                continue
            utilization = [float(card.get("utilization_percent") or 0) for card in cards]
            samples.append({
                "node": str(row["ip"]),
                "kind": kind,
                "cluster": str(row.get("cluster") or (DIRECT_GROUP if kind == "GPU" else "HCU")),
                "hostname": str(row.get("hostname") or ""),
                "observed_unix": float(row.get("observed_at_unix") or taken_unix),
                "cards": len(cards),
                "used": sum(value >= BUSY_UTILIZATION_PERCENT or float(card.get("memory_used_mib") or 0) > USED_MEMORY_MIB
                            for value, card in zip(utilization, cards)),
                "busy": sum(value >= BUSY_UTILIZATION_PERCENT for value in utilization),
                "utilization": sum(min(100.0, max(0.0, value)) for value in utilization) / 100.0,
                "vram_used_mib": sum(float(card.get("memory_used_mib") or 0) for card in cards),
                "vram_total_mib": sum(float(card.get("memory_total_mib") or 0) for card in cards),
            })
    return samples


def split_by_hour(start: float, end: float) -> list[tuple[int, float]]:
    pieces = []
    cursor = start
    while cursor < end:
        hour = int(cursor // 3600) * 3600
        stop = min(end, hour + 3600)
        pieces.append((hour, stop - cursor))
        cursor = stop
    return pieces


def metrics(sums: dict[str, float] | None, span_seconds: float, nodes: int = 1) -> dict[str, Any] | None:
    if not sums or sums["card_seconds"] <= 0 or sums["observed_seconds"] <= 0:
        return None
    total = sums["vram_total_mib_seconds"]
    capacity = span_seconds * max(1, nodes)
    return {
        "usage": round(100 * sums["used_card_seconds"] / sums["card_seconds"], 1),
        "util": round(100 * sums["util_card_seconds"] / sums["card_seconds"], 1),
        "busy": round(100 * sums["busy_card_seconds"] / sums["card_seconds"], 1),
        "gpu_hours_used": round(sums["used_card_seconds"] / 3600, 2),
        "gpu_hours_observed": round(sums["card_seconds"] / 3600, 2),
        "estimated": sums.get("estimated_card_seconds", 0.0) > 0,
        "vram": round(100 * sums["vram_used_mib_seconds"] / total, 1) if total > 0 else None,
        "coverage": round(min(100.0, 100 * sums["observed_seconds"] / capacity), 1) if capacity > 0 else None,
        "cards": round(sums["card_seconds"] / sums["observed_seconds"], 1),
    }


def row_sums(row: Any) -> dict[str, float]:
    """A ledger row as sums. A row from before in-use time was recorded gets an estimate that cannot be too high.

    Devices that computed were in use, and so was at least the share of memory that was taken; the larger
    of the two is the least the row's in-use time can have been.
    """
    sums = {key: float(row[key] or 0) for key in SUMS}
    sums["estimated_card_seconds"] = 0.0
    if row["used_card_seconds"] is None:
        total = sums["vram_total_mib_seconds"]
        held = min(1.0, sums["vram_used_mib_seconds"] / total) if total > 0 else 0.0
        sums["used_card_seconds"] = max(sums["busy_card_seconds"], held * sums["card_seconds"])
        sums["estimated_card_seconds"] = sums["card_seconds"]
    return sums


def add_sums(target: dict[str, float], source: dict[str, float]) -> None:
    for key in (*SUMS, "estimated_card_seconds"):
        target[key] = target.get(key, 0.0) + float(source.get(key, 0.0))


class UsageStore:
    """The ledger. With `servers` given, only those servers are recorded and reported.

    `servers` maps a node name to {"kind", "cluster", "since"}: the servers monitored now. Rows of any
    other node, and rows of a listed node from before its "since", stay in the file but are left out.
    `excluded` names the monitored servers that are left out on purpose, so a report can say so.
    """

    def __init__(self, path: Path, tz: ZoneInfo = LOCAL_TIMEZONE,
                 servers: dict[str, dict[str, Any]] | None = None, excluded: list[str] | None = None) -> None:
        self.path = Path(path)
        self.tz = tz
        self.servers = servers
        self.excluded = list(excluded or [])
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db, db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)
            for table in ("usage_hourly", "usage_retired"):  # ledgers made before in-use time was recorded
                if "used_card_seconds" not in {row["name"] for row in db.execute(f"PRAGMA table_info({table})")}:
                    db.execute(f"ALTER TABLE {table} ADD COLUMN used_card_seconds REAL")

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(str(self.path), timeout=10)
        db.row_factory = sqlite3.Row
        return db

    def is_empty(self) -> bool:
        with closing(self._connect()) as db:
            return db.execute("SELECT 1 FROM usage_hourly LIMIT 1").fetchone() is None

    def record_snapshot(self, snapshot: dict[str, Any]) -> int:
        """Add the snapshot's real readings to the ledger; a reading already counted is ignored."""
        samples = snapshot_samples(snapshot)
        if not samples:
            return 0
        stored = 0
        with closing(self._connect()) as db, db:
            seen = {row["node"]: (row["last_observed_unix"], row["hostname"])
                    for row in db.execute("SELECT * FROM usage_nodes")}
            for sample in samples:
                since = self._since(sample["node"])
                observed = sample["observed_unix"]
                if since is None or observed < since:
                    continue
                previous, known_host = seen.get(sample["node"], (None, ""))
                if previous is not None and observed <= previous:
                    continue
                if known_host and sample["hostname"] and sample["hostname"] != known_host:
                    # Another machine now answers at this address: what the earlier one did is not its usage.
                    self._retire(db, sample["node"], known_host, observed)
                    previous = None
                sample["hostname"] = sample["hostname"] or known_host
                gap = FIRST_SAMPLE_SECONDS if previous is None else observed - previous
                if gap > MAX_SAMPLE_GAP_SECONDS:
                    gap = FIRST_SAMPLE_SECONDS
                pieces = split_by_hour(observed - gap, observed)
                for index, (hour, seconds) in enumerate(pieces):
                    db.execute(
                        """INSERT INTO usage_hourly (node, hour_utc, kind, cluster, observed_seconds, card_seconds,
                               used_card_seconds, busy_card_seconds, util_card_seconds, vram_used_mib_seconds,
                               vram_total_mib_seconds, samples)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                           ON CONFLICT (node, hour_utc) DO UPDATE SET
                               kind = excluded.kind, cluster = excluded.cluster,
                               observed_seconds = observed_seconds + excluded.observed_seconds,
                               card_seconds = card_seconds + excluded.card_seconds,
                               used_card_seconds = used_card_seconds + excluded.used_card_seconds,
                               busy_card_seconds = busy_card_seconds + excluded.busy_card_seconds,
                               util_card_seconds = util_card_seconds + excluded.util_card_seconds,
                               vram_used_mib_seconds = vram_used_mib_seconds + excluded.vram_used_mib_seconds,
                               vram_total_mib_seconds = vram_total_mib_seconds + excluded.vram_total_mib_seconds,
                               samples = samples + excluded.samples""",
                        (sample["node"], hour, sample["kind"], sample["cluster"], seconds,
                         sample["cards"] * seconds, sample["used"] * seconds, sample["busy"] * seconds,
                         sample["utilization"] * seconds,
                         sample["vram_used_mib"] * seconds, sample["vram_total_mib"] * seconds,
                         1 if index == len(pieces) - 1 else 0),
                    )
                db.execute(
                    """INSERT INTO usage_nodes (node, kind, cluster, hostname, last_observed_unix)
                       VALUES (?, ?, ?, ?, ?)
                       ON CONFLICT (node) DO UPDATE SET kind = excluded.kind, cluster = excluded.cluster,
                           hostname = excluded.hostname, last_observed_unix = excluded.last_observed_unix""",
                    (sample["node"], sample["kind"], sample["cluster"], sample["hostname"], observed),
                )
                seen[sample["node"]] = (observed, sample["hostname"])
                stored += 1
        return stored

    def _since(self, node: str) -> float | None:
        """From when this node's rows count; None when it is not one of the servers monitored now."""
        if self.servers is None:
            return 0.0
        server = self.servers.get(node)
        return None if server is None else float(server.get("since") or 0)

    @staticmethod
    def _retire(db: sqlite3.Connection, node: str, hostname: str, now: float) -> None:
        """Move a node's rows aside under the hostname that produced them."""
        columns = ", ".join(SUMS)
        adding = ", ".join(f"{key} = {key} + excluded.{key}" for key in (*SUMS, "samples"))
        db.execute(
            f"""INSERT INTO usage_retired (node, hostname, hour_utc, kind, cluster, {columns}, samples, retired_unix)
                SELECT node, ?, hour_utc, kind, cluster, {columns}, samples, ? FROM usage_hourly WHERE node = ?
                ON CONFLICT (node, hostname, hour_utc) DO UPDATE SET {adding}, retired_unix = excluded.retired_unix""",
            (hostname, now, node),
        )
        db.execute("DELETE FROM usage_hourly WHERE node = ?", (node,))

    def day_range(self) -> tuple[date | None, date | None]:
        """First and last local day with rows that count."""
        with closing(self._connect()) as db:
            if self.servers is None:
                found = [db.execute("SELECT MIN(hour_utc) AS first, MAX(hour_utc) AS last FROM usage_hourly").fetchone()]
            else:
                found = [db.execute(
                    "SELECT MIN(hour_utc) AS first, MAX(hour_utc) AS last FROM usage_hourly"
                    " WHERE node = ? AND hour_utc >= ?", (node, self._since(node))).fetchone()
                    for node in self.servers]
        firsts = [row["first"] for row in found if row is not None and row["first"] is not None]
        if not firsts:
            return None, None
        last = max(row["last"] for row in found if row is not None and row["last"] is not None)
        return (datetime.fromtimestamp(min(firsts), self.tz).date(),
                datetime.fromtimestamp(last, self.tz).date())

    def _bounds(self, period: str, day: date) -> tuple[date, date, str, str]:
        if period == "week":
            start = day - timedelta(days=day.weekday())
            end = start + timedelta(days=7)
            year, week, _ = start.isocalendar()
            title = f"{year} 年第 {week} 周（{start:%m-%d} 至 {end - timedelta(days=1):%m-%d}）"
            return start, end, f"{year}-W{week:02d}", title
        if period == "month":
            start = day.replace(day=1)
            end = start + timedelta(days=calendar.monthrange(start.year, start.month)[1])
            return start, end, f"{start:%Y-%m}", f"{start.year} 年 {start.month} 月"
        title = f"{day.year} 年 {day.month} 月 {day.day} 日（{WEEKDAYS[day.weekday()]}）"
        return day, day + timedelta(days=1), day.isoformat(), title

    def _epoch(self, day: date) -> float:
        return datetime(day.year, day.month, day.day, tzinfo=self.tz).timestamp()

    def report(self, period: str, day: date, now_unix: float | None = None) -> dict[str, Any]:
        """Figures for one day (24 hourly buckets), one ISO week or one month (daily buckets)."""
        if period not in PERIODS:
            raise ValueError(f"Unknown period: {period}")
        now = time.time() if now_unix is None else now_unix
        start, end, key, title = self._bounds(period, day)
        start_unix, end_unix = self._epoch(start), self._epoch(end)
        if period == "day":
            edges = [start_unix + 3600 * index for index in range(25)]
            labels = [f"{index:02d}" for index in range(24)]
            titles = [f"{index:02d}:00–{index + 1:02d}:00" for index in range(24)]
        else:
            days = [start + timedelta(days=index) for index in range((end - start).days)]
            edges = [self._epoch(item) for item in days] + [end_unix]
            labels = [f"{item.day}" if period == "month" else WEEKDAYS[item.weekday()] for item in days]
            titles = [f"{item:%m-%d}（{WEEKDAYS[item.weekday()]}）" for item in days]
        spans = [max(0.0, min(edges[index + 1], now) - edges[index]) for index in range(len(labels))]
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT * FROM usage_hourly WHERE hour_utc >= ? AND hour_utc < ? ORDER BY hour_utc",
                (start_unix, end_unix),
            ).fetchall()
            names = {row["node"]: row["hostname"] for row in db.execute("SELECT node, hostname FROM usage_nodes")}
        per_node: dict[str, dict[str, Any]] = {}
        for row in rows:
            since = self._since(row["node"])
            if since is None or row["hour_utc"] < since:
                continue
            index = max(0, min(len(labels) - 1, sum(row["hour_utc"] >= edge for edge in edges[1:-1])))
            node = per_node.setdefault(row["node"], {"kind": row["kind"], "cluster": row["cluster"],
                                                     "total": {}, "buckets": [dict() for _ in labels]})
            node["kind"], node["cluster"] = row["kind"], row["cluster"]
            sums = row_sums(row)
            add_sums(node["total"], sums)
            add_sums(node["buckets"][index], sums)
        if self.servers is not None and per_node:
            # Every server monitored now is listed, under its current cluster, also when it gave no data.
            for name, server in self.servers.items():
                node = per_node.setdefault(name, {"total": {}, "buckets": [dict() for _ in labels]})
                node["kind"], node["cluster"] = str(server["kind"]), str(server["cluster"])
        total_span = sum(spans)

        def combined(parts: list[dict[str, float]], span: float, nodes: int) -> dict[str, Any] | None:
            total: dict[str, float] = {}
            for part in parts:
                if part:
                    add_sums(total, part)
            figures = metrics(total, span, nodes)
            if figures:  # a group's device count is the sum of its nodes' averages, not a time-weighted mix
                figures["cards"] = round(sum(part["card_seconds"] / part["observed_seconds"]
                                             for part in parts if part and part["observed_seconds"] > 0), 1)
            return figures

        def summarize(members: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, list[dict[str, Any] | None]]:
            totals = combined([member["total"] for member in members], total_span, len(members))
            buckets = [combined([member["buckets"][index] for member in members], spans[index], len(members))
                       for index in range(len(labels))]
            return totals, buckets

        def node_order(name: str) -> tuple:
            return tuple(int(part) if part.isdigit() else 0 for part in name.replace(":", ".").split("."))

        groups = []
        clusters = sorted({(node["kind"] != "HCU", node["cluster"]) for node in per_node.values()})
        for _, cluster in clusters:
            members = sorted((name for name, node in per_node.items() if node["cluster"] == cluster), key=node_order)
            totals, buckets = summarize([per_node[name] for name in members])
            groups.append({
                "name": cluster,
                "kind": per_node[members[0]]["kind"],
                "totals": totals,
                "buckets": buckets,
                "nodes": [{
                    "node": name,
                    "hostname": names.get(name, ""),
                    "kind": per_node[name]["kind"],
                    "totals": metrics(per_node[name]["total"], total_span),
                    "buckets": [metrics(bucket, spans[index]) if bucket else None
                                for index, bucket in enumerate(per_node[name]["buckets"])],
                } for name in members],
            })
        fleet_totals, fleet_buckets = summarize(list(per_node.values()))
        first, last = self.day_range()
        today = datetime.fromtimestamp(now, self.tz).date()
        step = {"day": timedelta(days=1), "week": timedelta(days=7)}.get(period)
        previous = (start - step) if step else (start - timedelta(days=1)).replace(day=1)
        following = (start + step) if step else end
        return {
            "period": period,
            "key": key,
            "title": title,
            "start": start.isoformat(),
            "end": (end - timedelta(days=1)).isoformat(),
            "previous": previous.isoformat(),
            "next": following.isoformat() if following <= today else None,
            "today": today.isoformat(),
            "complete": end_unix <= now,
            "timezone": str(self.tz),
            "generated_at": datetime.fromtimestamp(now, self.tz).strftime("%Y-%m-%d %H:%M:%S"),
            "first_day": first.isoformat() if first else None,
            "last_day": last.isoformat() if last else None,
            "bucket_labels": labels,
            "bucket_titles": titles,
            "bucket_elapsed": [round(span) for span in spans],
            "fleet": {"name": "全部服务器", "totals": fleet_totals, "buckets": fleet_buckets},
            "groups": groups,
            "excluded": list(self.excluded),
            "estimated": bool(fleet_totals and fleet_totals["estimated"]),
        }


def figure(value: Any, suffix: str = "", digits: int = 1) -> str:
    return "–" if value is None else f"{value:.{digits}f}{suffix}"


def report_rows(report: dict[str, Any]) -> list[tuple[str, str, dict[str, Any] | None, list[Any]]]:
    """(scope, name, totals, buckets) for the fleet, each group and each node, in display order."""
    rows = [("合计", report["fleet"]["name"], report["fleet"]["totals"], report["fleet"]["buckets"])]
    for group in report["groups"]:
        rows.append(("集群", group["name"], group["totals"], group["buckets"]))
        rows.extend(("服务器", node["node"], node["totals"], node["buckets"]) for node in group["nodes"])
    return rows


def report_notes(report: dict[str, Any]) -> list[str]:
    """What the figures mean, in the words every form of the report uses."""
    notes = [
        "使用率：显卡上有程序在运行就算在用，不看它那一刻算得快不快。在用的显卡数乘以时间，除以全部显卡数乘以时间，"
        "就是使用率；程序全天都在跑，使用率就是 100%。",
        f"在用的判断：这张卡的显存被程序占用（超过 {USED_MEMORY_MIB:.0f} MiB），"
        f"或者利用率达到 {BUSY_UTILIZATION_PERCENT:.0f}%。",
        "已用 GPU 小时：在用的显卡数乘以时间。有数据的 GPU 小时：读到数据的显卡数乘以时间。",
        "平均负载：显卡自己报告的瞬时利用率的平均值。程序在读数据、做评估或等待时它会偏低，所以只作参考，不计入使用率。",
        "数据覆盖：这段时间里实际读到数据的时间占比。没读到数据的时段不计入以上各项；实时监控页上保留显示的旧读数也不计入。",
        "只统计监控名单里现有的服务器。已经从名单里移除的服务器，以及同一地址上之前的旧机器，数据都不计入。",
    ]
    if report.get("excluded"):
        notes.append(f"按配置不计入统计的服务器：{'、'.join(report['excluded'])}。")
    if report.get("estimated"):
        notes.append("这个周期里有一部分是改用“使用率”之前的记录，当时没有逐张卡保存是否在用，"
                     "这部分按当时的利用率和显存占用估算，使用率可能偏低。")
    return notes


def report_csv(report: dict[str, Any]) -> str:
    """Long-format table: one line per scope and bucket, plus one whole-period line per scope."""
    unit = "小时" if report["period"] == "day" else "日期"
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["统计周期", "范围类型", "名称", unit, "显卡数", "使用率(%)", "已用GPU小时", "有数据的GPU小时",
                     "平均负载(%)", "计算中占比(%)", "平均显存占用(%)", "数据覆盖(%)"])

    def line(scope: str, name: str, bucket: str, figures: dict[str, Any] | None) -> None:
        values = [""] * 8 if figures is None else [
            figures["cards"], figures["usage"], figures["gpu_hours_used"], figures["gpu_hours_observed"],
            figures["util"], figures["busy"], "" if figures["vram"] is None else figures["vram"],
            "" if figures["coverage"] is None else figures["coverage"]]
        writer.writerow([report["key"], scope, name, bucket, *values])

    for scope, name, totals, buckets in report_rows(report):
        line(scope, name, "全部", totals)
        for title, figures in zip(report["bucket_titles"], buckets):
            line(scope, name, title, figures)
    return output.getvalue()


def report_markdown(report: dict[str, Any]) -> str:
    kind = {"day": "日志", "week": "周报", "month": "月报"}[report["period"]]
    unit = "每小时" if report["period"] == "day" else "每天"
    state = "" if report["complete"] else "（统计周期尚未结束，以下为截至生成时的数字）"
    lines = [
        f"# 服务器用量{kind}：{report['title']}",
        "",
        f"生成时间 {report['generated_at']}，时区 {report['timezone']}{state}。",
        "",
        "## 汇总",
        "",
        "| 范围 | 名称 | 显卡数 | 使用率 | 已用 GPU 小时 | 有数据的 GPU 小时 | 平均负载 | 平均显存占用 | 数据覆盖 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    rows = report_rows(report)
    for scope, name, totals, _ in rows:
        if totals is None:
            lines.append(f"| {scope} | {name} | – | – | – | – | – | – | – |")
            continue
        lines.append(
            f"| {scope} | {name} | {figure(totals['cards'], digits=0)} | {figure(totals['usage'], '%')} | "
            f"{figure(totals['gpu_hours_used'])} | {figure(totals['gpu_hours_observed'])} | "
            f"{figure(totals['util'], '%')} | {figure(totals['vram'], '%')} | {figure(totals['coverage'], '%')} |"
        )
    if not report["groups"]:
        lines += ["", "这段时间没有采集到数据。"]
    lines += ["", f"## {unit}使用率（%）", "",
              "| 名称 | " + " | ".join(report["bucket_labels"]) + " |",
              "| --- | " + " | ".join("---:" for _ in report["bucket_labels"]) + " |"]
    for _, name, _, buckets in rows:
        cells = ["–" if bucket is None else str(int(bucket["usage"] + 0.5)) for bucket in buckets]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "## 说明", "", *(f"- {note}" for note in report_notes(report)), "- “–” 表示该时段没有数据。", ""]
    return "\n".join(lines)


def write_report_files(store: UsageStore, base: Path, period: str, day: date, now_unix: float | None = None) -> Path:
    report = store.report(period, day, now_unix)
    folder = Path(base) / PERIODS[period]
    folder.mkdir(parents=True, exist_ok=True)
    stem = folder / report["key"]
    stem.with_suffix(".csv").write_text(report_csv(report), encoding="utf-8-sig")
    stem.with_suffix(".md").write_text(report_markdown(report), encoding="utf-8")
    return stem


class UsageLogWriter:
    """Keeps the log files current: the running day, week and month, and each period once it closes."""

    def __init__(self, store: UsageStore, base: Path, interval_seconds: float = 600.0) -> None:
        self.store = store
        self.base = Path(base)
        self.interval_seconds = interval_seconds
        self.last_written = 0.0
        self.last_day: date | None = None

    def catch_up(self, now_unix: float | None = None, limit_days: int = 62) -> int:
        """Write the logs of past days that have no file yet, or one written before that day had closed."""
        now = time.time() if now_unix is None else now_unix
        first, _ = self.store.day_range()
        today = datetime.fromtimestamp(now, self.store.tz).date()
        if first is None:
            return 0
        written = 0
        day = max(first, today - timedelta(days=limit_days))
        while day < today:
            log = self.base / "daily" / f"{day.isoformat()}.md"
            if not log.is_file() or log.stat().st_mtime < self.store._epoch(day + timedelta(days=1)):
                for period in PERIODS:
                    write_report_files(self.store, self.base, period, day, now)
                written += 1
            day += timedelta(days=1)
        return written

    def write_if_due(self, now_unix: float | None = None) -> bool:
        now = time.time() if now_unix is None else now_unix
        today = datetime.fromtimestamp(now, self.store.tz).date()
        rolled = self.last_day is not None and today != self.last_day
        if not rolled and now - self.last_written < self.interval_seconds:
            return False
        if rolled:  # close the day that just ended, together with its week and month
            for period in PERIODS:
                write_report_files(self.store, self.base, period, self.last_day, now)
        for period in PERIODS:
            write_report_files(self.store, self.base, period, today, now)
        self.last_written, self.last_day = now, today
        return True



REPORT_KINDS = {"day": "日报", "week": "周报", "month": "月报"}
# A static document for paper: light, A4 landscape, no script needed to read it.
REPORT_CSS = """
@page{size:A4 landscape;margin:11mm 12mm 13mm;@bottom-left{content:"GenieDrive 服务器监控 · 显卡用量报告";font-size:8px;color:#666}@bottom-right{content:counter(page) " / " counter(pages);font-size:8px;color:#666}}
*{box-sizing:border-box;-webkit-print-color-adjust:exact;print-color-adjust:exact}
html{background:#fff}
body{margin:0;color:#191919;font:10.5px/1.5 -apple-system,BlinkMacSystemFont,"PingFang SC","Hiragino Sans GB","Microsoft YaHei","Noto Sans CJK SC","Helvetica Neue",Arial,sans-serif;-webkit-font-smoothing:antialiased}
.sheet{width:273mm;margin:0 auto}
.toolbar{display:none}
.head{display:flex;justify-content:space-between;align-items:flex-end;gap:24px;padding-bottom:10px;border-bottom:2px solid #191919}
.kicker{margin:0;color:#666;font-size:9.5px;font-weight:600;letter-spacing:.04em}
h1{margin:2px 0 0;font-size:21px;line-height:1.2;font-weight:650}
.period{margin:3px 0 0;font-size:13px;font-weight:600}
.meta{display:grid;grid-template-columns:auto auto;gap:1px 14px;margin:0;font-size:9.5px}
.meta dt{color:#666}.meta dd{margin:0;text-align:right;font-variant-numeric:tabular-nums}
.metrics{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:8px;margin-top:12px}
.metric{border:1px solid #e7e7e7;border-radius:6px;padding:8px 10px 9px}
.metric span{display:block;color:#666;font-size:9.5px;font-weight:500}
.metric strong{display:block;margin-top:1px;font-size:20px;line-height:1.2;font-weight:650;font-variant-numeric:tabular-nums}
.metric strong em{font-style:normal;font-size:11px;font-weight:500;color:#666}
.metric small{display:block;margin-top:5px;color:#666;font-size:8.5px}
.meter{height:5px;margin-top:6px;border-radius:3px;background:#cce3fd;overflow:hidden}
.meter i{display:block;height:100%;border-radius:3px;background:#257de0}
td .meter{display:inline-block;width:54px;height:5px;margin:0 0 0 7px;vertical-align:middle}
section{margin-top:14px;break-inside:avoid}
.section-head{display:flex;justify-content:space-between;align-items:flex-end;gap:16px;margin-bottom:6px}
h2{margin:0;font-size:12.5px;line-height:1.3;font-weight:650}
.copy{margin:0;color:#666;font-size:9.5px}
.points{margin:0;padding:8px 12px 8px 26px;border:1px solid #e7e7e7;border-radius:6px;background:#f9f9f9}
.points li{margin:1px 0}
.legend{display:inline-flex;align-items:center;gap:5px;color:#666;font-size:9px}
.legend ol{display:inline-flex;gap:2px;list-style:none;margin:0;padding:0}
.legend li{min-width:30px;padding:1px 0;border-radius:3px;text-align:center;font-size:8.5px;font-variant-numeric:tabular-nums}
.legend .gap{min-width:auto;padding:0 6px;border:1px dashed #c2c2c2;color:#666;background:transparent}
table{width:100%;border-collapse:separate;border-spacing:0}
.heat{table-layout:fixed;border-spacing:1.5px;border:1px solid #e7e7e7;border-radius:6px;padding:4px 6px 6px}
.heat th{padding:2px 0 3px;color:#666;font-size:8.5px;font-weight:600;text-align:center;font-variant-numeric:tabular-nums}
.heat .name{width:44mm;padding:0 6px;text-align:left;white-space:nowrap;overflow:hidden;font-size:10px}
.heat tr.fleet .name,.heat tr.group .name{font-weight:650}
.heat tr.node .name{padding-left:16px;font-variant-numeric:tabular-nums}
.heat tr.gap td{height:3px;padding:0}
.heat td.c{height:19px;border-radius:3px;text-align:center;font-size:9px;font-weight:600;font-variant-numeric:tabular-nums}
.heat td.none{border:1px dashed #c2c2c2;color:#8a8a8a;font-weight:400}
.s0{background:#efefef;color:#666}.s1{background:#84b9f3;color:#0b0b0b}.s2{background:#519ced;color:#fff}.s3{background:#257de0;color:#fff}.s4{background:#1b64be;color:#fff}.s5{background:#0e3d7e;color:#fff}
.summary{border:1px solid #e7e7e7;border-radius:6px}
.summary th,.summary td{padding:5px 10px;text-align:left;border-bottom:1px solid #e7e7e7;white-space:nowrap}
.summary tr:last-child td{border-bottom:0}
.summary th{color:#666;font-size:9px;font-weight:600}
.summary .num{text-align:right;font-variant-numeric:tabular-nums}
.summary tr.fleet td,.summary tr.group td{font-weight:650}
.summary tr.fleet td{background:#f9f9f9}
.summary tr.node td:first-child{padding-left:24px;font-variant-numeric:tabular-nums}
.summary .sub{margin-left:8px;color:#666;font-size:9px;font-weight:400}
.summary .quiet{color:#666;font-weight:400}
.empty{margin-top:14px;padding:22px;border:1px dashed #c2c2c2;border-radius:6px;color:#666;text-align:center}
.notes{color:#666;font-size:9px}.notes h2{font-size:10px;color:#191919}.notes ul{margin:3px 0 0;padding-left:16px}
@media screen{
html{background:#ececec}
.sheet{width:297mm;max-width:100%;margin:14px auto 28px;padding:11mm 12mm 13mm;background:#fff;box-shadow:0 1px 3px rgba(11,11,11,.12)}
.toolbar{display:flex;align-items:center;gap:12px;position:sticky;top:0;z-index:5;padding:9px 16px;background:#191919;color:#fff;font-size:13px}
.toolbar a{color:#fff}.toolbar .notice{flex:1;color:#f1c96b}.toolbar .grow{flex:1}
.toolbar button{font:inherit;border:0;border-radius:6px;padding:6px 14px;background:#fff;color:#191919;font-weight:600;cursor:pointer}
}
"""


def report_points(report: dict[str, Any]) -> list[str]:
    """Plain statements worth reading first; each one only restates figures of the report."""
    nodes = [node for group in report["groups"] for node in group["nodes"]]
    read = [node for node in nodes if node["totals"]]
    points = []
    if len(read) >= 2:
        high = max(read, key=lambda node: node["totals"]["usage"])
        low = min(read, key=lambda node: node["totals"]["usage"])
        if high["totals"]["usage"] > low["totals"]["usage"]:
            points.append(f"使用率最高的服务器是 {high['node']}（{figure(high['totals']['usage'], '%')}），"
                          f"最低的是 {low['node']}（{figure(low['totals']['usage'], '%')}）。")
    buckets = [(title, bucket) for title, bucket in zip(report["bucket_titles"], report["fleet"]["buckets"]) if bucket]
    if len(buckets) >= 2:
        high = max(buckets, key=lambda item: item[1]["usage"])
        low = min(buckets, key=lambda item: item[1]["usage"])
        if high[1]["usage"] > low[1]["usage"]:
            unit = "时段" if report["period"] == "day" else "一天"
            points.append(f"整体使用率最高的{unit}是 {high[0]}（{figure(high[1]['usage'], '%')}），"
                          f"最低的是 {low[0]}（{figure(low[1]['usage'], '%')}）。")
    thin = [node for node in nodes if not node["totals"] or (node["totals"]["coverage"] or 0) < 50]
    fleet = report["fleet"]["totals"]
    if thin and len(thin) == len(nodes) and len(nodes) > 1 and fleet:
        points.append(f"全部 {len(nodes)} 台服务器的数据覆盖都不到一半（整体 {figure(fleet['coverage'], '%')}），"
                      "这份报告的数字只代表读到数据的那部分时间。")
    elif thin:
        names = "、".join(
            f"{node['node']}（{figure(node['totals']['coverage'], '%') if node['totals'] else '没有数据'}）" for node in thin)
        points.append(f"数据覆盖不到一半的服务器：{names}。这部分服务器的数字只代表读到数据的那部分时间。")
    return points


def report_html(report: dict[str, Any], auto_print: bool = False, notice: str = "") -> str:
    """The report as a self-contained document laid out for A4 landscape; this is what the PDF is made from."""
    def hours(value: Any) -> str:
        return "–" if value is None else f"{value:,.1f}"

    def meter(value: Any) -> str:
        return f'<span class="meter"><i style="width:{max(0.0, min(100.0, float(value or 0))):.1f}%"></i></span>'

    def step(util: float) -> int:
        return sum(util >= edge for edge in (10, 30, 50, 70, 90))

    kind = REPORT_KINDS[report["period"]]
    unit = "每小时" if report["period"] == "day" else "每天"
    rows = report_rows(report)
    classes = {"合计": "fleet", "集群": "group", "服务器": "node"}
    hostnames = {node["node"]: node["hostname"] for group in report["groups"] for node in group["nodes"]}
    servers = len(hostnames)
    fleet = report["fleet"]["totals"]
    scope = f"{servers} 台服务器" + (f" · {fleet['cards']:.0f} 张显卡" if fleet else "")
    state = "已结束" if report["complete"] else "尚未结束，以下为截至生成时的数字"
    back = f"/usage?period={report['period']}&date={report['start']}"
    parts = [
        '<!doctype html>\n<html lang="zh-CN"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1"><link rel="icon" href="data:,">',
        f"<title>显卡用量{kind} {escape(report['key'])}</title><style>{REPORT_CSS}</style></head><body>",
        f'<div class="toolbar"><a href="{back}">← 返回用量统计</a>'
        + (f'<span class="notice">{escape(notice)}</span>' if notice else '<span class="grow"></span>')
        + '<button type="button" onclick="window.print()">打印 / 存储为 PDF</button></div>',
        '<div class="sheet"><header class="head"><div><p class="kicker">GenieDrive · 服务器集群</p>',
        f'<h1>显卡用量{kind}</h1><p class="period">{escape(report["title"])}</p></div>',
        f'<dl class="meta"><dt>统计范围</dt><dd>{scope}</dd><dt>统计周期</dt><dd>{state}</dd>',
        f'<dt>统计时区</dt><dd>{escape(report["timezone"])}</dd>',
        f'<dt>生成时间</dt><dd>{escape(report["generated_at"])}</dd></dl></header>',
    ]
    if not report["groups"] or fleet is None:
        parts.append('<div class="empty">这段时间没有采集到数据。</div></div></body></html>')
        return "\n".join(parts)

    tiles = (
        ("使用率", figure(fleet["usage"], "%"), fleet["usage"], "有程序在运行的显卡 × 时间，占全部的比例"),
        ("已用 GPU 小时", f"{hours(fleet['gpu_hours_used'])}<em> / {hours(fleet['gpu_hours_observed'])}</em>",
         fleet["usage"], "在用的显卡 × 时间；斜杠后为读到数据的部分"),
        ("平均负载（参考）", figure(fleet["util"], "%"), fleet["util"], "显卡报告的瞬时利用率，不计入使用率"),
        ("平均显存占用", figure(fleet["vram"], "%"), fleet["vram"], "已用显存占总显存的比例"),
        ("数据覆盖", figure(fleet["coverage"], "%"), fleet["coverage"], "实际读到数据的时间占比"),
    )
    parts.append('<div class="metrics">' + "".join(
        f'<div class="metric"><span>{label}</span><strong>{value}</strong>'
        f'<div class="meter"><i style="width:{max(0.0, min(100.0, float(level or 0))):.1f}%"></i></div>'
        f"<small>{hint}</small></div>" for label, value, level, hint in tiles) + "</div>")

    points = report_points(report)
    if points:
        parts.append('<section><div class="section-head"><h2>要点</h2></div><ul class="points">'
                     + "".join(f"<li>{escape(point)}</li>" for point in points) + "</ul></section>")

    elapsed = report["bucket_elapsed"]
    head = "".join(f"<th>{escape(label)}</th>" for label in report["bucket_labels"])
    body = []
    for scope_name, name, _, buckets in rows:
        if scope_name == "集群":
            body.append(f'<tr class="gap"><td colspan="{len(buckets) + 1}"></td></tr>')
        cells = []
        for index, bucket in enumerate(buckets):
            if bucket:
                cells.append(f'<td class="c s{step(bucket["usage"])}">{int(bucket["usage"] + 0.5)}</td>')
            else:
                cells.append('<td class="c none">–</td>' if elapsed[index] > 0 else '<td class="c"></td>')
        body.append(f'<tr class="{classes[scope_name]}"><td class="name">{escape(name)}</td>{"".join(cells)}</tr>')
    legend = ('<span class="legend">使用率 %<ol><li class="s0">&lt;10</li><li class="s1">10+</li><li class="s2">30+</li>'
              '<li class="s3">50+</li><li class="s4">70+</li><li class="s5">90+</li><li class="gap">– 没有数据</li></ol></span>')
    copy = "每一格是一个小时，按统计时区的整点划分" if report["period"] == "day" else "每一格是一天"
    parts.append(f'<section><div class="section-head"><div><h2>{unit}使用率</h2><p class="copy">{copy}</p></div>{legend}</div>'
                 f'<table class="heat"><thead><tr><th class="name">服务器</th>{head}</tr></thead>'
                 f'<tbody>{"".join(body)}</tbody></table></section>')

    lines = []
    for scope_name, name, totals, _ in rows:
        label = escape(name)
        if scope_name == "服务器" and hostnames.get(name):
            label += f'<span class="sub">{escape(hostnames[name])}</span>'
        if totals is None:
            lines.append(f'<tr class="{classes[scope_name]}"><td>{label}</td>'
                         '<td class="quiet" colspan="7">这段时间没有数据</td></tr>')
            continue
        lines.append(
            f'<tr class="{classes[scope_name]}"><td>{label}</td><td class="num">{totals["cards"]:.0f}</td>'
            f'<td class="num">{figure(totals["usage"], "%")}{meter(totals["usage"])}</td>'
            f'<td class="num">{hours(totals["gpu_hours_used"])}</td><td class="num">{hours(totals["gpu_hours_observed"])}</td>'
            f'<td class="num">{figure(totals["util"], "%")}</td><td class="num">{figure(totals["vram"], "%")}</td>'
            f'<td class="num">{figure(totals["coverage"], "%")}</td></tr>')
    parts.append('<section><div class="section-head"><div><h2>各服务器汇总</h2><p class="copy">整个统计周期的数字</p></div></div>'
                 '<table class="summary"><thead><tr><th>服务器</th><th class="num">显卡数</th><th class="num">使用率</th>'
                 '<th class="num">已用 GPU 小时</th><th class="num">有数据的 GPU 小时</th><th class="num">平均负载</th>'
                 '<th class="num">平均显存占用</th><th class="num">数据覆盖</th></tr></thead>'
                 f'<tbody>{"".join(lines)}</tbody></table></section>')
    notes = report_notes(report)
    parts.append('<section class="notes"><h2>说明</h2><ul>' + "".join(f"<li>{escape(note)}</li>" for note in notes)
                 + "<li>“–” 表示该时段没有数据。</li></ul></section></div>")
    if auto_print:
        parts.append("<script>addEventListener('load',()=>setTimeout(()=>print(),300))</script>")
    parts.append("</body></html>")
    return "\n".join(parts)


class PdfUnavailable(RuntimeError):
    """No PDF could be made on this machine; the printable report is the way out."""


# A PDF is printed from the report by a Chromium-family browser already installed on this machine.
PDF_BROWSER_APPS = ("Google Chrome", "Microsoft Edge", "Chromium", "Brave Browser", "Google Chrome Beta",
                    "Google Chrome Canary")
PDF_BROWSER_COMMANDS = ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "microsoft-edge")
_PDF_LOCK = threading.Lock()


def find_pdf_browser(configured: str | None = None) -> str | None:
    """Path of a browser that can print to PDF without a window, or None."""
    if configured:
        return configured if os.access(configured, os.X_OK) else None
    for root in ("/Applications", str(Path.home() / "Applications")):
        for app in PDF_BROWSER_APPS:
            candidate = f"{root}/{app}.app/Contents/MacOS/{app}"
            if os.access(candidate, os.X_OK):
                return candidate
    for command in PDF_BROWSER_COMMANDS:
        found = shutil.which(command)
        if found:
            return found
    return None


def html_to_pdf(document: str, browser: str, timeout: float = 60.0) -> bytes:
    """Print an HTML document to PDF with a headless browser; raises PdfUnavailable when that fails."""
    scratch = tempfile.mkdtemp(prefix="gpu-usage-report-")
    try:
        source, target = Path(scratch) / "report.html", Path(scratch) / "report.pdf"
        source.write_text(document, encoding="utf-8")
        command = [
            browser, "--headless", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
            "--disable-extensions", "--disable-background-networking", "--disable-sync", "--disable-component-update",
            "--use-mock-keychain", "--hide-scrollbars", "--no-pdf-header-footer", "--print-to-pdf-no-header",
            f"--user-data-dir={Path(scratch) / 'profile'}", f"--print-to-pdf={target}", source.as_uri(),
        ]
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            command.insert(1, "--no-sandbox")  # a browser refuses to start sandboxed as root
        try:
            with _PDF_LOCK:
                result = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=timeout,
                                        check=False)
        except subprocess.TimeoutExpired as exc:
            raise PdfUnavailable(f"{Path(browser).name} did not finish within {timeout:.0f} seconds") from exc
        except OSError as exc:
            raise PdfUnavailable(f"{Path(browser).name}: {type(exc).__name__}: {exc}"[:300]) from exc
        content = target.read_bytes() if target.is_file() else b""
        if not content.startswith(b"%PDF"):
            detail = result.stderr.decode("utf-8", "replace").strip().splitlines()[-1:] or ["no PDF was written"]
            raise PdfUnavailable(f"{Path(browser).name} exited {result.returncode}: {detail[0]}"[:300])
        return content
    finally:  # the browser's helpers may still be closing files in its profile
        shutil.rmtree(scratch, ignore_errors=True)

# The usage page is a static shell; its script draws the figures it fetches from /api/usage.
USAGE_PAGE = r'''<!doctype html>
<html lang="zh-CN" data-theme="dark"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><link rel="icon" href="data:,">
<title>服务器用量统计</title>
<script>try{var t=localStorage.getItem('srm-theme')||'dark';if(t==='auto')t=matchMedia('(prefers-color-scheme: light)').matches?'light':'dark';document.documentElement.dataset.theme=t==='light'?'light':'dark'}catch(e){}</script>
<style>
:root{color-scheme:dark;--page:#0b0b0b;--surface:#191919;--surface-2:#222222;--line:#303030;--line-strong:#474747;--ring:rgba(255,255,255,.10);--text:#efefef;--text-2:#9c9c9c;--accent:#338ced;--meter-track:#12305c;--seq-0:#262626;--seq-0-ink:#9c9c9c;--seq-1:#1757ac;--seq-2:#2370cd;--seq-3:#338ced;--seq-4:#6aabf1;--seq-5:#9dc8f7;--seq-1-ink:#fff;--seq-2-ink:#fff;--seq-3-ink:#fff;--seq-4-ink:#0b0b0b;--seq-5-ink:#0b0b0b;--warning:#fbb315;--critical:#dc3c3d;--shadow:none}
:root[data-theme="light"]{color-scheme:light;--page:#f9f9f9;--surface:#ffffff;--surface-2:#f3f3f3;--line:#e7e7e7;--line-strong:#c2c2c2;--ring:rgba(11,11,11,.10);--text:#191919;--text-2:#666666;--accent:#257de0;--meter-track:#cce3fd;--seq-0:#efefef;--seq-0-ink:#666666;--seq-1:#84b9f3;--seq-2:#519ced;--seq-3:#257de0;--seq-4:#1b64be;--seq-5:#0e3d7e;--seq-1-ink:#0b0b0b;--seq-2-ink:#fff;--seq-3-ink:#fff;--seq-4-ink:#fff;--seq-5-ink:#fff;--shadow:0 1px 2px rgba(11,11,11,.05)}
*{box-sizing:border-box}html{background:var(--page)}body{margin:0;background:var(--page);color:var(--text);font:13px/1.5 system-ui,-apple-system,"PingFang SC","Microsoft YaHei","Segoe UI",sans-serif;-webkit-font-smoothing:antialiased}
button,a.ghost{font:inherit;color:inherit}[hidden]{display:none!important}
.topbar{position:sticky;top:0;z-index:20;background:color-mix(in srgb,var(--page) 88%,transparent);backdrop-filter:blur(8px);-webkit-backdrop-filter:blur(8px);border-bottom:1px solid var(--line)}
.topbar-inner{max-width:1720px;margin:auto;padding:12px 24px;display:flex;align-items:center;justify-content:space-between;gap:20px}
.kicker{margin:0;color:var(--text-2);font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.04em}h1{font-size:18px;line-height:1.25;margin:1px 0 0;font-weight:650}
.actions{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.ghost{display:inline-flex;align-items:center;border:1px solid var(--line);border-radius:6px;background:var(--surface);padding:5px 10px;cursor:pointer;color:var(--text-2);white-space:nowrap;text-decoration:none}.ghost:hover{color:var(--text);border-color:var(--line-strong)}.ghost[disabled]{opacity:.4;cursor:default}.ghost.primary{background:var(--text);border-color:var(--text);color:var(--page);font-weight:600}.ghost.primary:hover{color:var(--page);opacity:.86}
button:focus-visible,a:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
main{max-width:1720px;margin:auto;padding:16px 24px 48px}
.controls{display:flex;align-items:center;gap:10px 14px;flex-wrap:wrap;margin-bottom:6px}.segmented{display:inline-flex;padding:2px;border:1px solid var(--line);border-radius:7px;background:var(--surface)}.segmented button{border:0;border-radius:5px;padding:5px 14px;background:transparent;color:var(--text-2);cursor:pointer}.segmented button:hover{color:var(--text);background:var(--surface-2)}.segmented button[aria-pressed="true"]{background:var(--text);color:var(--page)}
.when{display:flex;align-items:center;gap:6px}.when strong{min-width:210px;text-align:center;font-size:14px;font-weight:650;font-variant-numeric:tabular-nums}.spacer{flex:1}
.note{margin:0 0 14px;color:var(--text-2);font-size:12px}
.metrics{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:10px}.metric{background:var(--surface);border:1px solid var(--ring);border-radius:8px;padding:12px 14px 13px;min-width:0;box-shadow:var(--shadow)}.metric>span{display:block;color:var(--text-2);font-size:12px;font-weight:500}.metric strong{display:block;margin-top:2px;font-size:26px;line-height:1.2;font-weight:650}.metric strong em{font-style:normal;font-size:14px;font-weight:500;color:var(--text-2)}.metric small{display:block;margin-top:7px;color:var(--text-2);font-size:11px}
.meter{height:8px;margin-top:9px;border-radius:4px;background:var(--meter-track);overflow:hidden}.meter i{display:block;height:100%;border-radius:4px;background:var(--accent)}td .meter{width:64px;height:6px;margin:0}
.section{margin-top:22px}.section-head{display:flex;align-items:flex-end;justify-content:space-between;gap:16px;flex-wrap:wrap;margin-bottom:9px}h2{font-size:15px;line-height:1.3;margin:0;font-weight:650}.section-copy{margin:1px 0 0;color:var(--text-2);font-size:12px}
.legend{display:inline-flex;align-items:center;gap:6px;color:var(--text-2);font-size:11px}.legend ol{display:inline-flex;gap:2px;list-style:none;margin:0;padding:0}.legend li{min-width:38px;padding:1px 0;border-radius:3px;text-align:center;font-size:10px;font-variant-numeric:tabular-nums}.legend .gap{min-width:auto;padding:1px 7px;border:1px dashed var(--line-strong);color:var(--text-2)}
.card{background:var(--surface);border:1px solid var(--ring);border-radius:8px;box-shadow:var(--shadow);overflow:auto}
table{width:100%;border-collapse:separate;border-spacing:0}th,td{padding:7px 12px;text-align:left;border-bottom:1px solid var(--line);white-space:nowrap}tr:last-child td{border-bottom:0}thead th{position:sticky;top:0;z-index:2;background:var(--surface);color:var(--text-2);font-size:11px;font-weight:600}td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
.heat th,.heat td{padding:3px 2px;border-bottom:0}.heat thead th{text-align:center;font-variant-numeric:tabular-nums;padding-bottom:6px;padding-top:9px}.heat .name{position:sticky;left:0;z-index:1;background:var(--surface);padding:3px 14px;min-width:190px;text-align:left}.heat thead .name{z-index:3}.heat tr.fleet .name,.heat tr.group .name{font-weight:650}.heat tr.node .name{padding-left:28px;font-variant-numeric:tabular-nums}.heat tr.group td{padding-top:10px}.heat tbody tr:last-child td{padding-bottom:10px}
.cell{min-width:34px;height:26px;border-radius:4px;text-align:center;font-size:12px;font-weight:600;font-variant-numeric:tabular-nums;background:var(--seq-0);color:var(--seq-0-ink);cursor:default}.cell.none{background:transparent;border:1px dashed var(--line-strong);color:var(--text-2);font-weight:400}.cell.future{background:transparent;border:0}.heat td.cellwrap{padding:2px 1px}.cell:hover{outline:2px solid var(--text);outline-offset:1px}.cell.future:hover{outline:0}
.s0{background:var(--seq-0);color:var(--seq-0-ink)}.s1{background:var(--seq-1);color:var(--seq-1-ink)}.s2{background:var(--seq-2);color:var(--seq-2-ink)}.s3{background:var(--seq-3);color:var(--seq-3-ink)}.s4{background:var(--seq-4);color:var(--seq-4-ink)}.s5{background:var(--seq-5);color:var(--seq-5-ink)}
.summary tr.fleet td,.summary tr.group td{font-weight:650}.summary tr.node td:first-child{padding-left:28px;font-variant-numeric:tabular-nums}.summary .sub{display:block;color:var(--text-2);font-size:11px;font-weight:400}.util-cell{display:flex;align-items:center;justify-content:flex-end;gap:8px}
.empty{padding:26px 18px;border:1px dashed var(--line-strong);border-radius:8px;color:var(--text-2);text-align:center}
.tip{position:fixed;z-index:50;pointer-events:none;max-width:300px;padding:9px 11px;border:1px solid var(--line-strong);border-radius:7px;background:var(--surface-2);color:var(--text);box-shadow:0 6px 24px rgba(0,0,0,.35);font-size:12px}.tip h4{margin:0 0 5px;font-size:11px;font-weight:600;color:var(--text-2)}.tip dl{display:grid;grid-template-columns:auto auto;gap:2px 14px;margin:0}.tip dt{color:var(--text-2)}.tip dd{margin:0;text-align:right;font-weight:600;font-variant-numeric:tabular-nums}
.foot{margin-top:22px;color:var(--text-2);font-size:12px}.foot ul{margin:6px 0 0;padding-left:18px}
@media(max-width:1100px){.metrics{grid-template-columns:repeat(3,minmax(0,1fr))}}
@media(max-width:640px){main{padding:14px 12px 36px}.topbar-inner{padding:10px 12px}.metrics{grid-template-columns:repeat(2,minmax(0,1fr))}.when strong{min-width:150px}.heat .name{min-width:140px}}
</style></head>
<body>
<header class="topbar"><div class="topbar-inner">
<div><p class="kicker">GenieDrive infrastructure</p><h1>服务器用量统计</h1></div>
<div class="actions"><a class="ghost" href="/">实时监控</a><button id="theme-toggle" class="ghost" type="button">主题</button></div>
</div></header>
<main>
<div class="controls">
<div class="segmented" role="group" aria-label="统计周期"><button type="button" data-period="day" aria-pressed="true">按日</button><button type="button" data-period="week" aria-pressed="false">按周</button><button type="button" data-period="month" aria-pressed="false">按月</button></div>
<div class="when"><button id="previous" class="ghost" type="button" aria-label="上一个周期">‹</button><strong id="title">…</strong><button id="next" class="ghost" type="button" aria-label="下一个周期">›</button></div>
<button id="today" class="ghost" type="button">回到当前</button>
<span class="spacer"></span>
<a id="pdf" class="ghost primary" href="#">下载报告（PDF）</a><a id="view" class="ghost" href="#">预览报告</a><a id="csv" class="ghost" href="#">下载表格（CSV）</a><a id="log" class="ghost" href="#">下载日志</a>
</div>
<p id="note" class="note"></p>
<section id="metrics" class="metrics" aria-label="合计"></section>
<section class="section" aria-labelledby="heat-title">
<div class="section-head"><div><h2 id="heat-title">使用率</h2><p id="heat-copy" class="section-copy"></p></div>
<span class="legend">使用率 %<ol><li class="s0">&lt;10</li><li class="s1">10+</li><li class="s2">30+</li><li class="s3">50+</li><li class="s4">70+</li><li class="s5">90+</li><li class="gap">– 没有数据</li></ol></span></div>
<div id="heat"></div>
</section>
<section class="section" aria-labelledby="summary-title">
<div class="section-head"><div><h2 id="summary-title">各服务器汇总</h2><p class="section-copy">整个统计周期的数字</p></div></div>
<div id="summary"></div>
</section>
<div class="foot">说明
<ul>
<li>使用率：显卡上有程序在运行就算在用，不看它那一刻算得快不快。在用的显卡数乘以时间，除以全部显卡数乘以时间，就是使用率；程序全天都在跑，使用率就是 100%。</li>
<li>在用的判断：这张卡的显存被程序占用（超过 32 MiB），或者利用率达到 10%。</li>
<li>已用 GPU 小时：在用的显卡数乘以时间。斜杠后面是读到数据的显卡数乘以时间。</li>
<li>平均负载：显卡自己报告的瞬时利用率的平均值。程序在读数据、做评估或等待时它会偏低，所以只作参考，不计入使用率。</li>
<li>数据覆盖：这段时间里实际读到数据的时间占比。没读到数据的时段不计入以上各项；实时监控页上保留显示的旧读数也不计入。</li>
<li>只统计监控名单里现有的服务器。已经从名单里移除的服务器，以及同一地址上之前的旧机器，数据都不计入。</li>
<li>“下载报告（PDF）”是排好版的日报、周报或月报，适合阅读、打印和转发；表格（CSV）和日志是同一份数字的原始形式。</li>
<li>每天的日志文件保存在监控服务输出目录的 usage 文件夹里，也可以用上面的按钮下载。</li>
</ul></div>
</main>
<div id="tip" class="tip" role="tooltip" hidden></div>
<script>
(() => {
'use strict';
const $ = (selector, root = document) => root.querySelector(selector);
const esc = v => String(v ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const state = {period: 'day', date: '', report: null, cells: new Map(), timer: 0};
const params = new URLSearchParams(location.search);
if (['day', 'week', 'month'].includes(params.get('period'))) state.period = params.get('period');
if (/^\d{4}-\d{2}-\d{2}$/.test(params.get('date') || '')) state.date = params.get('date');

const has = v => v !== null && v !== undefined;
const pct = (v, digits = 1) => has(v) ? `${Number(v).toFixed(digits)}%` : '–';
const hours = v => has(v) ? Number(v).toLocaleString('zh-CN', {minimumFractionDigits: 1, maximumFractionDigits: 1}) : '–';
const step = u => u < 10 ? 0 : u < 30 ? 1 : u < 50 ? 2 : u < 70 ? 3 : u < 90 ? 4 : 5;
const meter = v => `<div class="meter" role="img" aria-label="${pct(v, 0)}"><i style="width:${Math.max(0, Math.min(100, Number(v) || 0)).toFixed(1)}%"></i></div>`;
const UNIT = {day: '小时', week: '天', month: '天'};

function rows(report) {
  const out = [{kind: 'fleet', name: report.fleet.name, sub: '', totals: report.fleet.totals, buckets: report.fleet.buckets}];
  for (const group of report.groups) {
    out.push({kind: 'group', name: group.name, sub: `${group.nodes.length} 台服务器`, totals: group.totals, buckets: group.buckets});
    for (const node of group.nodes) out.push({kind: 'node', name: node.node, sub: node.hostname || '', totals: node.totals, buckets: node.buckets});
  }
  return out;
}
function renderMetrics(report) {
  const t = report.fleet.totals;
  if (!t) { $('#metrics').innerHTML = ''; return; }
  const tile = (label, value, extra) => `<article class="metric"><span>${label}</span><strong>${value}</strong>${extra}</article>`;
  $('#metrics').innerHTML = [
    tile('使用率', pct(t.usage), `${meter(t.usage)}<small>有程序在运行的显卡 × 时间，占全部的比例</small>`),
    tile('已用 GPU 小时', `${hours(t.gpu_hours_used)}<em> / ${hours(t.gpu_hours_observed)}</em>`, `${meter(t.usage)}<small>在用的显卡 × 时间；斜杠后为读到数据的部分</small>`),
    tile('平均负载（参考）', pct(t.util), `${meter(t.util)}<small>显卡报告的瞬时利用率，不计入使用率</small>`),
    tile('平均显存占用', pct(t.vram), `${meter(t.vram)}<small>已用显存占总显存的比例</small>`),
    tile('数据覆盖', pct(t.coverage), `${meter(t.coverage)}<small>实际读到数据的时间占比</small>`),
  ].join('');
}
function renderHeat(report, list) {
  state.cells.clear();
  const elapsed = report.bucket_elapsed || [];
  const head = `<tr><th class="name">服务器</th>${report.bucket_labels.map((label, i) => `<th title="${esc(report.bucket_titles[i])}">${esc(label)}</th>`).join('')}</tr>`;
  const body = list.map((row, r) => `<tr class="${row.kind}"><td class="name" title="${esc(row.sub)}">${esc(row.name)}</td>${row.buckets.map((bucket, c) => {
    if (!bucket) return `<td class="cellwrap"><div class="cell ${elapsed[c] > 0 ? 'none' : 'future'}">${elapsed[c] > 0 ? '–' : ''}</div></td>`;
    state.cells.set(`${r}:${c}`, {row, bucket, title: report.bucket_titles[c]});
    return `<td class="cellwrap"><div class="cell s${step(bucket.usage)}" data-cell="${r}:${c}">${Math.round(bucket.usage)}</div></td>`;
  }).join('')}</tr>`).join('');
  $('#heat').innerHTML = `<div class="card"><table class="heat"><thead>${head}</thead><tbody>${body}</tbody></table></div>`;
}
function renderSummary(list) {
  const body = list.map(row => {
    const t = row.totals;
    if (!t) return `<tr class="${row.kind}"><td>${esc(row.name)}</td><td colspan="6">这段时间没有数据</td></tr>`;
    return `<tr class="${row.kind}"><td>${esc(row.name)}${row.sub ? `<span class="sub">${esc(row.sub)}</span>` : ''}</td><td class="num">${Math.round(t.cards)}</td><td class="num"><div class="util-cell">${pct(t.usage)}${meter(t.usage)}</div></td><td class="num">${hours(t.gpu_hours_used)} / ${hours(t.gpu_hours_observed)}</td><td class="num">${pct(t.util)}</td><td class="num">${pct(t.vram)}</td><td class="num">${pct(t.coverage)}</td></tr>`;
  }).join('');
  $('#summary').innerHTML = `<div class="card"><table class="summary"><thead><tr><th>服务器</th><th class="num">显卡数</th><th class="num">使用率</th><th class="num">已用 / 有数据的 GPU 小时</th><th class="num">平均负载</th><th class="num">平均显存占用</th><th class="num">数据覆盖</th></tr></thead><tbody>${body}</tbody></table></div>`;
}
function render() {
  const report = state.report;
  $('#title').textContent = report.title;
  $('#next').disabled = !report.next;
  for (const button of document.querySelectorAll('[data-period]')) button.setAttribute('aria-pressed', String(button.dataset.period === report.period));
  const query = `period=${report.period}&date=${report.start}`;
  $('#pdf').href = `/usage/export?${query}&format=pdf`;
  $('#view').href = `/usage/report?${query}`;
  $('#csv').href = `/usage/export?${query}&format=csv`;
  $('#log').href = `/usage/export?${query}&format=md`;
  $('#note').textContent = `统计时区 ${report.timezone}，生成于 ${report.generated_at}。${report.complete ? '' : '这个周期还没有结束，数字会继续变化。'}${report.first_day ? `数据从 ${report.first_day} 开始记录。` : ''}${(report.excluded || []).length ? `不计入统计的服务器：${report.excluded.join('、')}。` : ''}${report.estimated ? '这个周期里有一部分是改用“使用率”之前的记录，按当时的利用率和显存占用估算，使用率可能偏低。' : ''}`;
  $('#heat-title').textContent = `每${UNIT[report.period]}使用率`;
  $('#heat-copy').textContent = report.period === 'day' ? '每一格是一个小时，按服务器所在时区的整点划分' : '每一格是一天';
  history.replaceState(null, '', `?${query}`);
  if (!report.groups.length) {
    $('#metrics').innerHTML = '';
    $('#heat').innerHTML = `<div class="empty">这段时间没有采集到数据。${report.first_day ? `数据从 ${esc(report.first_day)} 开始记录。` : '监控服务开始采集后，这里会出现数据。'}</div>`;
    $('#summary').innerHTML = '';
    return;
  }
  const list = rows(report);
  renderMetrics(report);
  renderHeat(report, list);
  renderSummary(list);
}
async function load() {
  const query = new URLSearchParams({period: state.period});
  if (state.date) query.set('date', state.date);
  try {
    const response = await fetch(`/api/usage?${query}`, {cache: 'no-store'});
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    state.report = await response.json();
    state.period = state.report.period;
    state.date = state.report.start;
    render();
  } catch (error) {
    $('#heat').innerHTML = '<div class="empty">读取用量数据失败，请确认监控服务正在运行。</div>';
  }
}
document.addEventListener('click', event => {
  const target = event.target instanceof Element ? event.target : null;
  const period = target && target.closest('[data-period]');
  if (period) {
    const report = state.report;
    if (report && report.today >= report.start && report.today <= report.end) state.date = '';
    state.period = period.dataset.period;
    load();
    return;
  }
  if (target && target.closest('#previous') && state.report) { state.date = state.report.previous; load(); }
  else if (target && target.closest('#next') && state.report && state.report.next) { state.date = state.report.next; load(); }
  else if (target && target.closest('#today')) { state.date = ''; load(); }
});
$('#pdf').addEventListener('click', event => {
  const link = event.currentTarget;
  link.textContent = '正在生成 PDF…';
  setTimeout(() => { link.textContent = '下载报告（PDF）'; }, 4000);
});
const tip = $('#tip');
document.addEventListener('pointermove', event => {
  const cell = event.target instanceof Element ? event.target.closest('[data-cell]') : null;
  const entry = cell && state.cells.get(cell.dataset.cell);
  if (!entry) { tip.hidden = true; return; }
  const b = entry.bucket;
  tip.innerHTML = `<h4>${esc(entry.row.name)} · ${esc(entry.title)}</h4><dl><dt>使用率</dt><dd>${pct(b.usage)}</dd><dt>已用 GPU 小时</dt><dd>${hours(b.gpu_hours_used)} / ${hours(b.gpu_hours_observed)}</dd><dt>平均负载</dt><dd>${pct(b.util)}</dd><dt>平均显存占用</dt><dd>${pct(b.vram)}</dd><dt>数据覆盖</dt><dd>${pct(b.coverage)}</dd></dl>`;
  tip.hidden = false;
  const box = tip.getBoundingClientRect();
  tip.style.left = `${Math.max(8, Math.min(window.innerWidth - box.width - 8, event.clientX + 14))}px`;
  tip.style.top = `${Math.max(8, event.clientY + 16 + box.height > window.innerHeight ? event.clientY - box.height - 12 : event.clientY + 16)}px`;
});
window.addEventListener('scroll', () => { tip.hidden = true; }, {passive: true});
const themeButton = $('#theme-toggle');
const THEME_NAMES = {dark: '深色', light: '浅色', auto: '跟随系统'};
let themeChoice = 'dark';
try { themeChoice = localStorage.getItem('srm-theme') || 'dark'; } catch (error) {}
if (!THEME_NAMES[themeChoice]) themeChoice = 'dark';
function applyTheme() {
  const resolved = themeChoice === 'auto' ? (matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark') : themeChoice;
  document.documentElement.dataset.theme = resolved;
  themeButton.textContent = `主题：${THEME_NAMES[themeChoice]}`;
}
themeButton.addEventListener('click', () => {
  themeChoice = {dark: 'light', light: 'auto', auto: 'dark'}[themeChoice];
  try { localStorage.setItem('srm-theme', themeChoice); } catch (error) {}
  applyTheme();
});
applyTheme();
load();
state.timer = setInterval(() => { if (state.report && !state.report.complete && !document.hidden) load(); }, 60000);
})();
</script></body></html>'''


def export(store: UsageStore, period: str, day: date, kind: str,
           pdf_browser: str | None = None) -> tuple[str, str, bytes]:
    """File name, content type and body of a report download."""
    report = store.report(period, day)
    if kind == "pdf":
        browser = find_pdf_browser(pdf_browser)
        if browser is None:
            raise PdfUnavailable("no Chromium-family browser (Chrome, Edge, Chromium, Brave) was found")
        return f"gpu-usage-{report['key']}.pdf", "application/pdf", html_to_pdf(report_html(report), browser)
    if kind == "csv":
        return f"gpu-usage-{report['key']}.csv", "text/csv; charset=utf-8", report_csv(report).encode("utf-8-sig")
    if kind == "md":
        body = report_markdown(report).encode("utf-8")
        return f"gpu-usage-{report['key']}.md", "text/markdown; charset=utf-8", body
    raise ValueError(f"Unknown export format: {kind}")
