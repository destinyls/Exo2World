from __future__ import annotations

import ast
import importlib.util
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "server_resource_monitor.py"
SPEC = importlib.util.spec_from_file_location("server_resource_monitor", SCRIPT)
assert SPEC and SPEC.loader
MONITOR = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MONITOR
SPEC.loader.exec_module(MONITOR)


def sample_snapshot() -> dict:
    return {
        "schema_version": 1,
        "collected_at_utc": "20260917T030000Z",
        "collected_at_local": "2026-09-17 11:00:00 +08",
        "lingchu": {
            "reachable": True,
            "nodes": [
                {
                    "ip": "192.0.2.1",
                    "reachable": True,
                    "hostname": "active",
                    "cpu_busy_percent": 8.0,
                    "ram_used_gib": 300.0,
                    "ram_total_gib": 500.0,
                    "cards": [
                        {"id": 0, "utilization_percent": 90.0, "vram_percent": 70.0, "memory_used_mib": 45000},
                        {"id": 1, "utilization_percent": 0.0, "vram_percent": 0.0, "memory_used_mib": 2},
                        {"id": 2, "utilization_percent": 0.0, "vram_percent": 8.0, "memory_used_mib": 5000},
                    ],
                    "device_processes": [{"container": "training", "pid": 42}],
                    "containers": [{"name": "training"}],
                    "filesystems": [
                        {
                            "filesystem": "shared",
                            "mountpoint": "/mnt/data/task",
                            "total_bytes": 1000,
                            "used_bytes": 990,
                            "available_bytes": 10,
                            "used_percent": 99,
                        }
                    ],
                },
                {"ip": "192.0.2.2", "reachable": False, "error": "timeout"},
            ],
        },
        "direct_gpu": {"reachable": False, "nodes": []},
        "westlake": {"reachable": False, "error": "timeout"},
    }


class ServerResourceMonitorTest(unittest.TestCase):
    def probe_helpers(self, source=None) -> dict:
        tree = ast.parse(source or MONITOR.REMOTE_NODE_PROBE)
        tree.body = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef))]
        namespace = {}
        exec(compile(tree, "probe_helpers", "exec"), namespace)
        return namespace

    def test_nvidia_external_pid_collision_does_not_assign_task_or_container(self) -> None:
        resolve = self.probe_helpers(MONITOR.NVIDIA_NODE_PROBE)["nvidia_process_identity"]
        task = {"pid": 42, "gpu_devices": [0], "task_name": "Unrelated training",
                "command": "train.py", "task_name_available": True}
        with tempfile.TemporaryDirectory() as directory:
            process = Path(directory) / "42"
            process.mkdir()
            (process / "comm").write_text("ffmpeg")
            (process / "cgroup").write_text("0::/docker/unrelated")
            for driver_name in ("[Not Found]", "ffmpeg", "python"):
                result = resolve(42, 0, driver_name, [task], True, directory)
                self.assertFalse(result["task_name_available"])
                self.assertEqual(result["pid_namespace"], "host")
                self.assertEqual(result["host_pid"], 42)
                self.assertEqual(result["cgroup"], "")
                self.assertEqual(result["task_name"], "Task name unavailable")
                self.assertNotIn("local_pids", result)

    def test_nvidia_local_task_requires_process_and_device(self) -> None:
        resolve = self.probe_helpers(MONITOR.NVIDIA_NODE_PROBE)["nvidia_process_identity"]
        task = {"pid": 42, "gpu_devices": [0], "task_name": "Model / train.py",
                "command": "train.py", "task_name_available": True}
        result = resolve(42, 0, "python", [task])
        self.assertEqual(result["task_name"], task["task_name"])
        self.assertEqual(result["local_pids"], [42])
        for pid, index, name in ((43, 0, "python"), (42, 1, "python"), (42, 0, "[Not Found]")):
            self.assertFalse(resolve(pid, index, name, [task])["task_name_available"])

    def test_nvidia_external_namespace_option_is_scoped_to_configured_node(self) -> None:
        config = {"nodes": [{"host": "192.0.2.1", "port": 22,
                             "nvml_pid_namespace": "host-external"}]}
        with mock.patch.object(MONITOR, "run_command", return_value=MONITOR.CommandResult(
                0, json.dumps({"cards": [], "filesystem_raw": ""}), "")) as command:
            MONITOR.collect_direct_gpu(config)
        self.assertEqual(command.call_args.kwargs["input_text"],
                         "NVML_HOST_PIDS_EXTERNAL = True\n" + MONITOR.NVIDIA_NODE_PROBE)

    def test_kfd_fallback_maps_devices_and_keeps_host_pids_unresolved(self) -> None:
        helpers = self.probe_helpers()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for node_id, gpu_id in ((2, 900), (3, 400)):
                node = root / "topology" / "nodes" / str(node_id)
                node.mkdir(parents=True)
                (node / "gpu_id").write_text(str(gpu_id))
            process = root / "proc" / "1908558"
            process.mkdir(parents=True)
            (process / "vram_900").write_text(str(32 * 2**30))
            (process / "vram_400").write_text(str(4 * 2**30))
            (process / "vramtbl_900").write_text(str(2**30))
            output = "HCU[0]: Node Id: 2\nHCU[1]: Node Id: 3"
            records = helpers["kfd_processes"](output, directory)
            self.assertEqual(len(records), 2)
            self.assertEqual({r["device_index"]: r["memory_used_mib"] for r in records}, {0: 32768, 1: 4096})
            self.assertTrue(all(r["pid"] == 1908558 and r["pid_namespace"] == "host" for r in records))
            self.assertTrue(all(r["task_name_available"] is False for r in records))
            (process / "pasid").write_text("32769")
            tasks = [{"pid": 99, "pasids": [32769], "task_name": "SSR / GT+Virtual",
                      "command": "formal.py", "task_name_available": True}]
            resolved = helpers["kfd_processes"](output, directory, task_processes=tasks)
            self.assertTrue(all(r["task_name"] == "SSR / GT+Virtual" and r["local_pids"] == [99] for r in resolved))
            self.assertEqual([r["memory_used_mib"] for r in resolved], [r["memory_used_mib"] for r in records])
            (process / "vram_123").write_text(str(2**30))
            with self.assertRaisesRegex(ValueError, "Unmapped KFD device"):
                helpers["kfd_processes"](output, directory)
            with self.assertRaisesRegex(ValueError, "No HCU-to-KFD"):
                helpers["kfd_processes"]("", directory)

    def test_task_label_does_not_publish_argument_secrets(self) -> None:
        helpers = self.probe_helpers()
        with tempfile.TemporaryDirectory() as directory:
            process = Path(directory) / "42"
            process.mkdir()
            (process / "comm").write_text("python\n")
            (process / "cmdline").write_bytes(b"python\0/work/train.py\0--token\0private-value\0")
            self.assertEqual(helpers["process_label"](42, directory), ("python train.py", True))
            (process / "cmdline").write_bytes(b"python\0-c\0private-value.py\0")
            self.assertEqual(helpers["process_label"](42, directory), ("python", True))

    def test_training_name_includes_model_and_arm_not_secrets(self) -> None:
        parse = self.probe_helpers()["task_from_args"]
        task = parse(["python", "-u", "/work/runner/formal.py", "train",
                      "--root", "/experiments/e2e/ssr", "--arm=gt_virtual",
                      "--token", "private-value", "--password=do-not-publish"], "/work/runtime/ssr")
        self.assertEqual(task["task_name"], "SSR / GT+Virtual")
        self.assertEqual(task["phase"], "train")
        self.assertNotIn("private-value", str(task))
        self.assertIsNone(parse(["python", "-c", "secret.py"]))
        distributed = parse(["python", "-m", "torch.distributed.run", "--nproc_per_node=8",
                             "/code/train.py", "--config", "/configs/bevformer.py"])
        self.assertIn("bevformer", distributed["task_name"])
        diffusion = parse(["python", "tools/train.py", "--config", "/configs/gt_only_stage1_seed0.py"],
                          "/runtime/diffusiondrive-r3")
        self.assertEqual(diffusion["task_name"], "DiffusionDrive / gt_only_stage1_seed0 / train.py")

    def test_pasid_mapping_requires_consistent_identity(self) -> None:
        match = self.probe_helpers()["match_pasid"]
        process = {"pid": 99, "pasids": [32769], "task_name": "SSR / GT-only",
                   "command": "formal.py", "task_name_available": True}
        result = match(32769, [process])
        self.assertEqual(result["local_pids"], [99])
        self.assertEqual(result["task_name_source"], "kfd-pasid")
        self.assertEqual(match(123, [process]), {})
        conflict = dict(process, pid=100, task_name="Other run")
        self.assertEqual(match(32769, [process, conflict]), {})
        inherited = dict(process, pid=101)
        self.assertEqual(match(32769, [process, inherited])["local_pids"], [99, 101])

    def test_visible_process_scan_reads_pasid_and_groups_ranks(self) -> None:
        helpers = self.probe_helpers()
        with tempfile.TemporaryDirectory() as directory:
            for pid in (99, 100):
                process = Path(directory) / str(pid)
                (process / "fd").mkdir(parents=True)
                (process / "fdinfo").mkdir()
                (process / "cmdline").write_bytes(b"python\0/code/formal.py\0train\0--root\0/runs/ssr\0--arm\0gt_only\0--token\0private\0")
                (process / "fd" / "4").symlink_to("/dev/dri/renderD128")
                (process / "fdinfo" / "4").write_text("pos: 0\npasid: 32769\n")
            processes = helpers["scan_task_processes"](directory)
            self.assertEqual(len(processes), 2)
            self.assertTrue(all(p["pasids"] == [32769] for p in processes))
            groups = helpers["visible_task_groups"](processes)
            self.assertEqual(len(groups), 1)
            self.assertEqual(groups[0]["name"], "SSR / GT-only")
            self.assertTrue(groups[0]["device_handles"])
            self.assertNotIn("private", str(groups))

    def test_node_names_fall_back_without_assigning_vram(self) -> None:
        node = {"device_processes": [{"pid": 42, "task_name_available": False, "memory_used_mib": 4000}],
                "visible_tasks": [{"name": "SSR / GT-only", "pids": [99]}]}
        self.assertEqual(MONITOR.node_task(node), "SSR / GT-only")
        snapshot = sample_snapshot()
        snapshot["lingchu"]["nodes"][0].update(node)
        task = MONITOR.aggregate_tasks(snapshot)[0]
        self.assertIn("Task names unavailable", task["name"])
        self.assertNotIn("SSR", task["name"])

    def test_disabled_fleets_are_not_collected_or_displayed(self) -> None:
        config = {
            "lingchu": {"enabled": False, "nodes": ["old"]},
            "additional_hcu_clusters": [{"name": "New HCU", "nodes": ["192.0.2.175"]}],
            "direct_gpu": {"enabled": False}, "westlake": {"enabled": False},
        }
        with mock.patch.object(MONITOR, "run_command") as command, mock.patch.object(
            MONITOR, "collect_lingchu", return_value={"reachable": True, "nodes": [{"ip": "192.0.2.175", "reachable": True}]}
        ) as hcu:
            snapshot = MONITOR.collect_snapshot(config)
        hcu.assert_called_once_with(config["additional_hcu_clusters"][0])
        command.assert_not_called()
        self.assertEqual(snapshot["summary"]["known_lingchu_nodes"], 1)
        report = MONITOR.render_html(snapshot)
        self.assertIn('aria-labelledby="westlake-title" hidden', report)
        self.assertIn('aria-labelledby="gpu-nodes-title" hidden', report)
        self.assertIn('<article class="metric" hidden><span>Direct GPU fleet', report)

    def test_multidevice_process_count_and_memory_are_not_duplicated(self) -> None:
        snapshot = sample_snapshot()
        snapshot["lingchu"]["nodes"][0]["device_processes"] = [
            {"pid": 42, "task_name": "python train.py", "device_index": 0, "memory_used_mib": 20000.5},
            {"pid": 42, "task_name": "python train.py", "device_index": 1, "memory_used_mib": 10000.25},
        ]
        task = MONITOR.aggregate_tasks(snapshot)[0]
        self.assertEqual(task["device_processes"], 1)
        self.assertEqual(task["memory_used_mib"], 30000.75)
        self.assertEqual(task["active_device_cards"], 1)

    def test_parse_filesystems(self) -> None:
        raw = "Filesystem 1-blocks Used Available Capacity Mounted on\nshared 1000 990 10 99% /mnt/data/task\n"
        self.assertEqual(MONITOR.parse_filesystems(raw)[0]["available_bytes"], 10)

    def test_summary_separates_active_resident_and_idle(self) -> None:
        snapshot = sample_snapshot()
        summary = MONITOR.summarize(snapshot)
        self.assertEqual(summary["observed_hcu_cards"], 3)
        self.assertEqual(summary["active_hcu_cards"], 1)
        self.assertEqual(summary["resident_hcu_cards"], 2)
        self.assertEqual(summary["reserved_only_hcu_cards"], 1)
        self.assertEqual(summary["idle_hcu_cards"], 1)
        self.assertEqual(summary["unreachable_lingchu_nodes"], 1)
        self.assertEqual(summary["observed_gpu_cards"], 0)
        self.assertEqual(len(summary["critical_shared_filesystems"]), 1)

    def test_reports_are_rendered(self) -> None:
        snapshot = sample_snapshot()
        snapshot["summary"] = MONITOR.summarize(snapshot)
        with tempfile.TemporaryDirectory() as temporary_directory:
            paths = MONITOR.write_reports(snapshot, Path(temporary_directory))
            self.assertTrue(paths["json"].is_file())
            html_report = paths["html"].read_text(encoding="utf-8")
            self.assertIn("Compute operations", html_report)
            self.assertIn('id="node-search"', html_report)
            self.assertIn('data-filter="active"', html_report)
            self.assertIn("Direct NVIDIA nodes", html_report)
            self.assertIn('id="gpu-node-grid"', html_report)
            self.assertIn(".westlake-grid>div{min-width:0}", html_report)
            markdown = paths["markdown"].read_text(encoding="utf-8")
            self.assertIn("CRITICAL storage", markdown)
            self.assertIn("192.0.2.2", markdown)

    def test_report_snapshots_are_pruned(self) -> None:
        snapshot = sample_snapshot()
        snapshot["summary"] = MONITOR.summarize(snapshot)
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            snapshots = output_dir / "snapshots"
            snapshots.mkdir()
            for stamp in ("20260917T000000Z", "20260917T010000Z", "20260917T020000Z"):
                (snapshots / f"{stamp}.json").write_text("{}\n", encoding="utf-8")

            MONITOR.write_reports(snapshot, output_dir, max_snapshots=2)

            remaining = sorted(path.name for path in snapshots.glob("*.json"))
            self.assertEqual(remaining, ["20260917T020000Z.json", "20260917T030000Z.json"])

    def test_node_classification(self) -> None:
        nodes = sample_snapshot()["lingchu"]["nodes"]
        self.assertEqual(MONITOR.classify_node(nodes[0]), "active")
        self.assertEqual(MONITOR.classify_node(nodes[1]), "unreachable")

    def test_hub_program_stringifies_ssh_port(self) -> None:
        program = MONITOR.make_hub_program(["192.0.2.107"], 36000, 1)
        self.assertIn('"-p", \'36000\'', program)

    def test_new_hub_uses_existing_key_and_known_hosts(self) -> None:
        options = ["-i", "/root/.ssh/id_rsa", "-o", "UserKnownHostsFile=/root/.ssh/monitor_hosts"]
        program = MONITOR.make_hub_program(
            ["192.0.2.1", "192.0.2.2"], 12345, 2,
            hub_ip="192.0.2.1", peer_ssh_options=options, filesystem_paths=["/", "/shared"],
        )
        compile(program, "hub_probe", "exec")
        self.assertIn("local_addresses = {'192.0.2.1'}", program)
        self.assertIn(repr(options), program)
        self.assertIn("StrictHostKeyChecking=yes", program)
        self.assertIn('"-p", \'12345\'', program)
        probe = ast.literal_eval(ast.parse(program).body[1].value)
        self.assertIn("filesystem_paths = ['/', '/shared']", probe)
        compile(probe, "node_probe", "exec")

    def test_new_cluster_shared_filesystem_is_summarized(self) -> None:
        snapshot = sample_snapshot()
        node = snapshot["lingchu"]["nodes"][0]
        node["shared_mountpoints"] = ["/shared"]
        node["filesystems"][0]["mountpoint"] = "/shared"
        summary = MONITOR.summarize(snapshot)
        self.assertEqual(summary["shared_filesystems"][0]["mountpoint"], "/shared")

    def test_multiple_hcu_clusters_keep_old_nodes_and_independent_errors(self) -> None:
        config = {
            "lingchu": {"nodes": ["192.0.2.1"]},
            "additional_hcu_clusters": [{
                "name": "New HCU", "master_ip": "192.0.2.2", "nodes": ["192.0.2.2", "192.0.2.3"],
            }],
        }
        def collect(cluster):
            ok = cluster is not config["lingchu"]
            return {"reachable": ok, "error": "" if ok else "old route unavailable",
                    "nodes": [{"ip": ip, "reachable": ok} for ip in cluster["nodes"]]}
        with mock.patch.object(MONITOR, "collect_lingchu", side_effect=collect):
            result = MONITOR.collect_hcu_clusters(config)
        self.assertTrue(result["reachable"])
        self.assertEqual(result["error"], "")
        self.assertEqual(len(result["nodes"]), 3)
        self.assertEqual(result["nodes"][0]["cluster"], "Lingchu")
        self.assertFalse(result["nodes"][0]["reachable"])
        self.assertEqual(result["groups"][0]["error"], "old route unavailable")
        self.assertEqual([row["role"] for row in result["nodes"][1:]], ["master", "worker"])

    def test_cluster_label_is_escaped_and_searchable(self) -> None:
        snapshot = sample_snapshot()
        snapshot["lingchu"]["nodes"][0].update(cluster="New HCU", role="master")
        snapshot["summary"] = MONITOR.summarize(snapshot)
        result = MONITOR.render_html(snapshot)
        self.assertIn("esc(clusterLabel)", result)
        self.assertIn("${clusterLabel} ${n.hostname", result)
        self.assertIn('"cluster": "New HCU"', result)
        self.assertIn("n.process_probe_available===false?'Unknown'", result)
        self.assertIn("Process details unavailable", result)

    def test_westlake_command_has_slurm_path_fallback(self) -> None:
        self.assertIn("/soft/slurm/bin/squeue", MONITOR.WESTLAKE_COMMAND)
        self.assertIn("/soft/slurm/bin/sinfo", MONITOR.WESTLAKE_COMMAND)

    def test_distributed_tasks_are_aggregated(self) -> None:
        snapshot = sample_snapshot()
        peer = dict(snapshot["lingchu"]["nodes"][0])
        peer["ip"] = "192.0.2.3"
        peer["device_processes"] = [
            {"container": "training-r1", "pid": 43, "device_index": "['0']", "memory_used_mib": 44000}
        ]
        snapshot["lingchu"]["nodes"][0]["device_processes"][0].update(
            container="training-r0", device_index="['0']", memory_used_mib=45000
        )
        snapshot["lingchu"]["nodes"].append(peer)
        tasks = MONITOR.aggregate_tasks(snapshot)
        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0]["name"], "training")
        self.assertEqual(tasks[0]["nodes"], ["192.0.2.1", "192.0.2.3"])
        self.assertEqual(tasks[0]["device_processes"], 2)

    def test_direct_gpu_nodes_are_collected_and_aggregated(self) -> None:
        payload = {
            "hostname": "gpu-node",
            "cards": [
                {
                    "id": 0,
                    "name": "NVIDIA H100 80GB HBM3",
                    "utilization_percent": 88.0,
                    "memory_used_mib": 70000,
                    "memory_total_mib": 81920,
                    "vram_percent": 85.4,
                }
            ],
            "device_processes": [
                {
                    "pid": 99,
                    "container": "gpu-training",
                    "device_index": 0,
                    "memory_used_mib": 70000,
                }
            ],
            "containers": [{"name": "gpu-training"}],
            "filesystem_raw": "Filesystem 1-blocks Used Available Capacity Mounted on\nroot 1000 100 900 10% /\n",
        }
        config = {
            "nodes": [{"host": "118.25.119.248", "port": 11281, "user": "root"}],
            "max_workers": 1,
        }
        with mock.patch.object(
            MONITOR,
            "run_command",
            return_value=MONITOR.CommandResult(0, json.dumps(payload), ""),
        ) as command:
            direct_gpu = MONITOR.collect_direct_gpu(config)

        self.assertTrue(direct_gpu["reachable"])
        self.assertEqual(direct_gpu["nodes"][0]["endpoint"], "118.25.119.248:11281")
        self.assertNotIn("-n", command.call_args.args[0])
        self.assertEqual(command.call_args.kwargs["input_text"], MONITOR.NVIDIA_NODE_PROBE)

        snapshot = sample_snapshot()
        snapshot["direct_gpu"] = direct_gpu
        summary = MONITOR.summarize(snapshot)
        tasks = MONITOR.aggregate_tasks(snapshot)
        self.assertEqual(summary["reachable_direct_gpu_nodes"], 1)
        self.assertEqual(summary["active_gpu_cards"], 1)
        self.assertEqual(tasks[0]["device_kinds"], ["GPU"])
        self.assertEqual(tasks[0]["active_device_cards"], 1)

    def test_cluster_sources_are_collected_concurrently(self) -> None:
        barrier = threading.Barrier(3)

        def collect_lingchu(_config: dict) -> dict:
            barrier.wait(timeout=1)
            return {"reachable": True, "nodes": []}

        def collect_westlake(_config: dict) -> dict:
            barrier.wait(timeout=1)
            return {"reachable": True, "jobs": [], "nodes": []}

        def collect_direct_gpu(_config: dict) -> dict:
            barrier.wait(timeout=1)
            return {"reachable": True, "nodes": []}

        config = {"lingchu": {}, "westlake": {}, "direct_gpu": {}}
        with (
            mock.patch.object(MONITOR, "collect_lingchu", side_effect=collect_lingchu),
            mock.patch.object(MONITOR, "collect_westlake", side_effect=collect_westlake),
            mock.patch.object(MONITOR, "collect_direct_gpu", side_effect=collect_direct_gpu),
        ):
            snapshot = MONITOR.collect_snapshot(config)

        self.assertTrue(snapshot["lingchu"]["reachable"])
        self.assertTrue(snapshot["westlake"]["reachable"])
        self.assertTrue(snapshot["direct_gpu"]["reachable"])


class DashboardPageTest(unittest.TestCase):
    def embedded_snapshot(self, report: str) -> dict:
        payload = report.split('<script id="snapshot-data" type="application/json">', 1)[1].split("</script>", 1)[0]
        return json.loads(payload)

    def test_page_embeds_the_whole_snapshot_and_fills_every_placeholder(self) -> None:
        snapshot = sample_snapshot()
        snapshot["summary"] = MONITOR.summarize(snapshot)
        snapshot["tasks"] = MONITOR.aggregate_tasks(snapshot)
        report = MONITOR.render_html(snapshot)
        self.assertEqual(self.embedded_snapshot(report), snapshot)
        self.assertIn(f"const TEMPLATE_VERSION = '{MONITOR.DASHBOARD_TEMPLATE_VERSION}'", report)
        for placeholder in ("__SNAPSHOT_JSON__", "__GPU_HIDDEN__", "__WESTLAKE_HIDDEN__", "__TEMPLATE_VERSION__"):
            self.assertNotIn(placeholder, report)

    def test_snapshot_text_cannot_close_the_data_block_or_be_rewritten(self) -> None:
        snapshot = sample_snapshot()
        hostile = "</script><script>alert(1)</script><!-- __GPU_HIDDEN__"
        snapshot["lingchu"]["nodes"][0]["hostname"] = hostile
        snapshot["summary"] = MONITOR.summarize(snapshot)
        report = MONITOR.render_html(snapshot)
        self.assertNotIn("</script><script>alert(1)", report)
        self.assertNotIn("<!--", report)
        self.assertEqual(self.embedded_snapshot(report)["lingchu"]["nodes"][0]["hostname"], hostile)

    def test_history_point_counts_only_reachable_devices(self) -> None:
        point = MONITOR.history_point(sample_snapshot())
        self.assertEqual(point["t"], "20260917T030000Z")
        self.assertEqual(
            (point["hcu_nodes"], point["hcu_reachable"], point["hcu_total"], point["hcu_active"]), (2, 1, 3, 1)
        )
        self.assertEqual(point["hcu_vram_used_mib"], 50002)
        self.assertEqual((point["gpu_nodes"], point["gpu_total"]), (0, 0))
        self.assertEqual(MONITOR.history_point({"collected_at_utc": "x"})["hcu_total"], 0)


class DirectGpuPatienceTest(unittest.TestCase):
    def setUp(self) -> None:
        MONITOR._DIRECT_PROBES.clear()
        MONITOR._DIRECT_LAST_RESULT.clear()
        MONITOR._DIRECT_LAST_GOOD.clear()

    @staticmethod
    def reading(hostname: str) -> MONITOR.CommandResult:
        return MONITOR.CommandResult(0, json.dumps({"hostname": hostname, "cards": [], "filesystem_raw": ""}), "")

    def test_node_options_set_ssh_patience_and_retry_inside_the_budget(self) -> None:
        results = [MONITOR.CommandResult(255, "", "Connection reset by peer"), self.reading("slow")]
        keepalive = ["-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=3"]
        node = {"host": "192.0.2.9", "port": 3396, "connect_timeout": 30, "timeout": 180, "retries": 2}
        config = {"nodes": [{**node, "ssh_options": keepalive}]}
        with mock.patch.object(MONITOR, "run_command", side_effect=results) as command:
            with mock.patch.object(MONITOR.time, "sleep") as sleep:
                node = MONITOR.collect_direct_gpu(config)["nodes"][0]
        self.assertTrue(node["reachable"])
        self.assertEqual(command.call_count, 2)
        self.assertIn("ConnectTimeout=30", command.call_args.args[0])
        sent = command.call_args.args[0]
        self.assertEqual(sent[sent.index("ServerAliveInterval=10") - 1 : sent.index("-p")], keepalive)
        self.assertEqual(sent[-2:], ["root@" + "192.0.2.9", "python3 -u -"])
        self.assertTrue(all(0 < call.kwargs["timeout"] <= 180 for call in command.call_args_list))
        sleep.assert_called_once()

    def test_defaults_keep_one_attempt_and_report_the_failure(self) -> None:
        failure = MONITOR.CommandResult(255, "", "Permission denied (publickey,password).")
        with mock.patch.object(MONITOR, "run_command", return_value=failure) as command:
            node = MONITOR.collect_direct_gpu({"nodes": [{"host": "192.0.2.9", "port": 22}]})["nodes"][0]
        self.assertEqual(command.call_count, 1)
        self.assertIn("ConnectTimeout=7", command.call_args.args[0])
        self.assertEqual(command.call_args.kwargs["timeout"], 75)
        self.assertEqual((node["reachable"], node["attempts"]), (False, 1))
        self.assertGreaterEqual(node["probe_seconds"], 0)
        self.assertIn("Permission denied", node["error"])

    def test_slow_node_does_not_hold_up_the_others_and_keeps_its_last_reading(self) -> None:
        release = threading.Event()
        calls = []

        def run(command, **_kwargs):
            target = command[-2]
            calls.append(target)
            if target.endswith("@192.0.2.20") and len([c for c in calls if c == target]) > 1:
                release.wait(timeout=10)
                return self.reading("slow-fresh")
            return self.reading("first" if target.endswith("@192.0.2.20") else "fast")

        config = {
            "wait_seconds": 0.2,
            "nodes": [{"host": "192.0.2.10", "port": 22}, {"host": "192.0.2.20", "port": 22, "timeout": 180}],
        }
        with mock.patch.object(MONITOR, "run_command", side_effect=run):
            first = MONITOR.collect_direct_gpu(config)
            self.assertEqual([node["hostname"] for node in first["nodes"]], ["fast", "first"])
            self.assertGreaterEqual(first["nodes"][0]["probe_seconds"], 0)

            started = time.monotonic()
            second = MONITOR.collect_direct_gpu(config)
            self.assertLess(time.monotonic() - started, 3)
            fast, slow = second["nodes"]
            self.assertNotIn("stale_seconds", fast)
            self.assertEqual((slow["reachable"], slow["hostname"]), (True, "first"))
            self.assertIn("stale_seconds", slow)
            self.assertIn("probe_running_seconds", slow)

            third = MONITOR.collect_direct_gpu(config)
            self.assertIn("stale_seconds", third["nodes"][1])
            self.assertEqual(calls.count("root@" + "192.0.2.20"), 2)  # the running probe is reused, not restarted

            release.set()
            MONITOR._DIRECT_PROBES["192.0.2.20:22"][1].result(timeout=10)
            fourth = MONITOR.collect_direct_gpu(config)
            self.assertEqual(fourth["nodes"][1]["hostname"], "slow-fresh")
            self.assertNotIn("stale_seconds", fourth["nodes"][1])

    def test_slow_node_without_a_recent_reading_is_reported_as_waiting(self) -> None:
        release = threading.Event()

        def run(_command, **_kwargs):
            release.wait(timeout=10)
            return MONITOR.CommandResult(255, "", "timed out")

        config = {"wait_seconds": 0.1, "nodes": [{"host": "192.0.2.30", "port": 22, "timeout": 180}]}
        try:
            with mock.patch.object(MONITOR, "run_command", side_effect=run):
                waiting = MONITOR.collect_direct_gpu(config)
                node = waiting["nodes"][0]
                self.assertEqual((node["reachable"], node["pending"]), (False, True))
                self.assertIn("limit 180 s", node["error"])
                self.assertFalse(waiting["reachable"])
                release.set()
                MONITOR._DIRECT_PROBES["192.0.2.30:22"][1].result(timeout=10)
                failed = MONITOR.collect_direct_gpu({**config, "wait_seconds": 5})["nodes"][0]
                self.assertEqual(failed["reachable"], False)
                self.assertNotIn("pending", failed)
        finally:
            release.set()

    def test_after_a_failure_a_slow_retry_keeps_showing_the_failure(self) -> None:
        release = threading.Event()
        config = {"wait_seconds": 0.1, "nodes": [{"host": "192.0.2.40", "port": 22}]}
        with mock.patch.object(MONITOR, "run_command", return_value=self.reading("ok")):
            MONITOR.collect_direct_gpu({**config, "wait_seconds": 5})
        with mock.patch.object(MONITOR, "run_command", return_value=MONITOR.CommandResult(255, "", "refused")):
            failed = MONITOR.collect_direct_gpu({**config, "wait_seconds": 5})["nodes"][0]
        self.assertFalse(failed["reachable"])

        def run(_command, **_kwargs):
            release.wait(timeout=10)
            return self.reading("back")

        try:
            with mock.patch.object(MONITOR, "run_command", side_effect=run):
                retrying = MONITOR.collect_direct_gpu(config)["nodes"][0]
                self.assertEqual((retrying["reachable"], retrying["error"]), (False, "refused"))
                self.assertNotIn("pending", retrying)
                self.assertNotIn("hostname", retrying)  # the reading from before the failure is gone
                release.set()
                MONITOR._DIRECT_PROBES["192.0.2.40:22"][1].result(timeout=10)
                recovered = MONITOR.collect_direct_gpu(config)["nodes"][0]
                self.assertEqual(recovered["hostname"], "back")
        finally:
            release.set()

    def test_kept_node_shows_its_last_reading_until_the_limit_then_the_failure(self) -> None:
        config = {"wait_seconds": 5, "nodes": [{"host": "192.0.2.50", "port": 22, "keep_last_seconds": 43200}]}
        failure = MONITOR.CommandResult(255, "", "timed out")
        with mock.patch.object(MONITOR.time, "time", return_value=1_000_000.0):
            with mock.patch.object(MONITOR, "run_command", return_value=self.reading("gpu-box")):
                fresh = MONITOR.collect_direct_gpu(config)["nodes"][0]
        self.assertEqual((fresh["observed_at_unix"], "kept" in fresh), (1_000_000, False))
        self.assertEqual(fresh["keep_last_seconds"], 43200)

        with mock.patch.object(MONITOR.time, "time", return_value=1_000_000.0 + 3 * 3600):
            with mock.patch.object(MONITOR, "run_command", return_value=failure):
                result = MONITOR.collect_direct_gpu(config)
        kept = result["nodes"][0]
        self.assertTrue(result["reachable"])
        self.assertEqual((kept["reachable"], kept["kept"], kept["hostname"]), (True, True, "gpu-box"))
        self.assertEqual((kept["stale_seconds"], kept["last_error"]), (3 * 3600, "timed out"))

        with mock.patch.object(MONITOR.time, "time", return_value=1_000_000.0 + 43201):
            with mock.patch.object(MONITOR, "run_command", return_value=failure):
                expired = MONITOR.collect_direct_gpu(config)["nodes"][0]
        self.assertEqual((expired["reachable"], expired["error"]), (False, "timed out"))
        self.assertEqual(expired["last_seen_unix"], 1_000_000)
        self.assertNotIn("kept", expired)

        with mock.patch.object(MONITOR, "run_command", return_value=self.reading("gpu-box-back")):
            back = MONITOR.collect_direct_gpu(config)["nodes"][0]
        self.assertEqual(back["hostname"], "gpu-box-back")
        self.assertNotIn("kept", back)
        self.assertNotIn("stale_seconds", back)

    def test_kept_node_shows_its_last_reading_while_a_probe_is_still_running(self) -> None:
        release = threading.Event()
        config = {"wait_seconds": 0.1, "nodes": [{"host": "192.0.2.51", "port": 22, "keep_last_seconds": 600}]}
        MONITOR.remember_direct_gpu_reading(
            {"endpoint": "192.0.2.51:22", "ip": "192.0.2.51:22", "reachable": True, "hostname": "earlier"},
            time.time() - 120,
        )

        def run(_command, **_kwargs):
            release.wait(timeout=10)
            return self.reading("now")

        try:
            with mock.patch.object(MONITOR, "run_command", side_effect=run):
                waiting = MONITOR.collect_direct_gpu(config)["nodes"][0]
                self.assertEqual((waiting["hostname"], waiting["kept"]), ("earlier", True))
                self.assertGreaterEqual(waiting["stale_seconds"], 119)
                self.assertIn("probe_running_seconds", waiting)
                self.assertNotIn("last_error", waiting)
                release.set()
                MONITOR._DIRECT_PROBES["192.0.2.51:22"][1].result(timeout=10)
                self.assertEqual(MONITOR.collect_direct_gpu(config)["nodes"][0]["hostname"], "now")
        finally:
            release.set()

    def test_readings_are_recovered_from_snapshots_without_going_back_in_time(self) -> None:
        row = {"endpoint": "192.0.2.52:22", "ip": "192.0.2.52:22", "reachable": True, "hostname": "seen"}
        shown = dict(row, stale_seconds=100, kept=True, last_error="timed out", probe_running_seconds=7,
                     keep_last_seconds=43200)
        nodes = [shown, {"endpoint": "x", "reachable": False}]
        MONITOR.remember_direct_gpu_snapshot({"collected_at_utc": "20260917T030000Z", "direct_gpu": {"nodes": nodes}})
        held = MONITOR.direct_gpu_readings()
        self.assertEqual(list(held), ["192.0.2.52:22"])
        taken = 1789614000  # 2026-09-17T03:00:00Z
        self.assertEqual(held["192.0.2.52:22"]["observed_at_unix"], taken - 100)
        self.assertFalse(set(held["192.0.2.52:22"]) & set(MONITOR._DIRECT_SHOWN_ONLY))

        MONITOR.remember_direct_gpu_snapshot({"collected_at_utc": "20260917T020000Z", "direct_gpu": {"nodes": [row]}})
        self.assertEqual(MONITOR.direct_gpu_readings()["192.0.2.52:22"]["observed_at_unix"], taken - 100)
        MONITOR.remember_direct_gpu_snapshot({"collected_at_utc": "not a time", "direct_gpu": {"nodes": [row]}})
        MONITOR.remember_direct_gpu_snapshot({"collected_at_utc": "20260917T040000Z"})
        self.assertEqual(MONITOR.direct_gpu_readings()["192.0.2.52:22"]["observed_at_unix"], taken - 100)


if __name__ == "__main__":
    unittest.main()
