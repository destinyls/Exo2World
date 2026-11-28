"""CPU checks for deterministic ownership and fail-closed fleet publication."""
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_virtual_rgb_fleet as fleet


class FleetTests(unittest.TestCase):
    def config(self, root, nodes=1):
        return {"work_root": str(root), "output_root": str(root / "published"),
                "nodes": [{"host": f"node{index}", "hostname": f"host{index}"} for index in range(nodes)]}

    def rows(self, count=840):
        return [{"scene_token": f"scene{index}", "scene_name": f"name{index}", "sample_tokens": [f"sample{index}"],
                 "sample_data_tokens": {}} for index in range(count)]

    def finish_conditions(self, config, plan, node_index=None):
        for assignment in plan["workers"]:
            if node_index is not None and assignment["node_index"] != node_index:
                continue
            fleet.builder.write_json(fleet.worker_path(Path(config["work_root"]), assignment["id"], "conditions"),
                                     {"status": "complete", "completed": assignment["scene_tokens"], "failed": {}})

    def write_gate(self, config, plan):
        gate = {"status": "complete", "execution_mode": fleet.EXECUTION_MODE, "input_sha256": plan["input_sha256"],
                "plan_sha256": fleet.digest(plan), "scene_count": len(plan["scenes"]),
                "scenes": [{"scene_token": row["scene_token"]} for row in plan["scenes"]]}
        gate["sha256"] = fleet.digest(gate)
        fleet.builder.write_json(Path(config["work_root"]) / "condition_stage_completed.json", gate)
        return gate

    def test_shards_cover_once_and_balance(self):
        for nodes in (1, 2):
            config = self.config(Path("/test"), nodes)
            plan = fleet.make_plan(self.rows(), config, "sealed")
            tokens = [token for worker in plan["workers"] for token in worker["scene_tokens"]]
            self.assertEqual(len(tokens), 840)
            self.assertEqual(len(set(tokens)), 840)
            sizes = [len(worker["scene_tokens"]) for worker in plan["workers"]]
            self.assertLessEqual(max(sizes) - min(sizes), 1)
            self.assertEqual(len(plan["workers"]), nodes * 8)
            self.assertEqual(plan["execution_mode"], "condition_then_generation")
            for worker in plan["workers"]:
                self.assertEqual(worker["device"], str(worker["id"] % 8))
                self.assertEqual(worker["node_index"], worker["id"] // 8)

    def test_duplicate_scene_rejected(self):
        with self.assertRaises(ValueError):
            fleet.make_plan(self.rows(1) * 2, self.config(Path("/test")), "sealed")

    def test_lock_retained_by_child(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "owned.lock"
            child = None
            try:
                with fleet.owned_lock(path) as handle:
                    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], pass_fds=(handle.fileno(),))
                    with self.assertRaises(RuntimeError):
                        with fleet.owned_lock(path):
                            pass
                with self.assertRaises(RuntimeError):
                    with fleet.owned_lock(path):
                        pass
                child.terminate()
                child.wait(timeout=5)
                with fleet.owned_lock(path):
                    pass
            finally:
                if child is not None and child.poll() is None:
                    child.terminate()
                    child.wait(timeout=5)

    def test_wrong_node_refused_before_workers(self):
        with patch.object(fleet.socket, "gethostname", return_value="wrong"):
            with self.assertRaises(ValueError):
                fleet.run_node(self.config(Path("/test")), 0)

    def test_prepare_requires_authorization(self):
        with self.assertRaises(ValueError):
            fleet.prepare({}, False)

    def test_partial_receipt_and_skipped_devkit_rejected(self):
        receipt = {"status": "complete", "scene_count": 6, "sample_count": 486, "generated_image_count": 1944,
                   "verified_generated_image_checksums": 1944, "devkit_check": True}
        fleet.verify_receipt(receipt, 6)
        for key, value in (("sample_count", 485), ("devkit_check", "skipped"), ("verified_generated_image_checksums", 1943)):
            with self.assertRaises(ValueError):
                fleet.verify_receipt(dict(receipt, **{key: value}), 6)

    def test_worker_continues_other_scenes_without_false_success(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scenes = {row["scene_token"]: row for row in self.rows(2)}
            assignment = {"id": 0, "host": "node0", "device": "0", "scene_tokens": list(scenes)}
            success = {"scene_token": "scene1", "frame_tokens": ["sample1"]}
            config = self.config(root)
            plan = fleet.make_plan(list(scenes.values()), config, "sealed")
            self.write_gate(config, plan)
            with patch.object(fleet.builder, "generate_scene", side_effect=[RuntimeError("stage failure"), success]) as build, \
                    patch.object(fleet.builder, "condition_signature", side_effect=lambda config, scene, **kw: {"scene_token": scene["scene_token"]}):
                result = fleet.run_worker(config, assignment, scenes, 123, "generation", plan)
            self.assertEqual(build.call_count, 2)
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["completed"], ["scene1"])
            self.assertIn("scene0", result["failed"])

    def test_progress_rejects_foreign_worker_completion(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.config(root)
            plan = fleet.make_plan(self.rows(8), config, "sealed")
            fleet.builder.write_json(root / "worker00.json", {"status": "complete", "completed": ["scene1"]})
            with self.assertRaises(ValueError):
                fleet.progress(config, plan)

    def test_failed_fleet_never_exports(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.config(root)
            plan = fleet.make_plan(self.rows(8), config, "sealed")
            self.finish_conditions(config, plan)
            self.write_gate(config, plan)
            for assignment in plan["workers"]:
                fleet.builder.write_json(root / f"worker{assignment['id']:02d}.json",
                                         {"status": "failed", "completed": [], "failed": {assignment["scene_tokens"][0]: "failed"}})
            with patch.object(fleet, "load_prepared", return_value=({}, plan)), patch.object(fleet.builder, "export_generated_rgb_dataset") as export:
                with self.assertRaises(RuntimeError):
                    fleet.supervise(config, 10)
                export.assert_not_called()
            self.assertEqual(json.loads((root / "status.json").read_text())["status"], "failed")

    def test_node_reserves_all_workers_before_spawning(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.config(root)
            plan = fleet.make_plan(self.rows(8), config, "sealed")
            with ExitStack() as stack:
                stack.enter_context(fleet.owned_lock(root / "locks/worker07.lock"))
                stack.enter_context(patch.object(fleet.socket, "gethostname", return_value="host0"))
                stack.enter_context(patch.object(fleet, "load_prepared", return_value=({}, plan)))
                worker = stack.enter_context(patch.object(fleet, "run_worker"))
                with self.assertRaises(RuntimeError):
                    fleet.run_node(config, 0)
                worker.assert_not_called()

    def test_generation_worker_refuses_missing_barrier_before_model_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.config(Path(directory))
            plan = fleet.make_plan(self.rows(8), config, "sealed")
            with patch.object(fleet.builder, "generate_scene") as generate:
                with self.assertRaisesRegex(RuntimeError, "before any Video Generation"):
                    fleet.run_worker(config, plan["workers"][0], {}, 123, "generation", plan)
                generate.assert_not_called()

    def test_barrier_rejects_partial_and_foreign_plan(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.config(root)
            plan = fleet.make_plan(self.rows(8), config, "sealed")
            original = self.write_gate(config, plan)
            for changed in (dict(original, scenes=original["scenes"][:-1]), dict(original, input_sha256="foreign"),
                            dict(original, plan_sha256="foreign"), dict(original, scene_count=7)):
                changed.pop("sha256")
                changed["sha256"] = fleet.digest(changed)
                fleet.builder.write_json(root / "condition_stage_completed.json", changed)
                with self.assertRaises(ValueError):
                    fleet.require_condition_gate(config, plan)

    def test_one_node_finished_is_not_a_global_barrier(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.config(root, 2)
            plan = fleet.make_plan(self.rows(16), config, "sealed")
            self.finish_conditions(config, plan, node_index=0)
            with patch.object(fleet.builder, "condition_signature") as verify:
                with self.assertRaisesRegex(RuntimeError, "incomplete"):
                    fleet.seal_conditions(config, plan)
                verify.assert_not_called()
            self.assertFalse((root / "condition_stage_completed.json").exists())

    def test_bad_condition_receipt_prevents_barrier_and_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.config(root)
            plan = fleet.make_plan(self.rows(8), config, "sealed")
            self.finish_conditions(config, plan)
            with patch.object(fleet.builder, "condition_signature", side_effect=ValueError("corrupt Condition")):
                with self.assertRaisesRegex(ValueError, "corrupt Condition"):
                    fleet.seal_conditions(config, plan)
            self.assertFalse((root / "condition_stage_completed.json").exists())
            with patch.object(fleet, "load_prepared", return_value=({}, plan)), \
                    patch.object(fleet.builder, "export_generated_rgb_dataset") as export:
                with self.assertRaisesRegex(RuntimeError, "validation failed"):
                    fleet.supervise(config, 10)
                export.assert_not_called()

    def test_changed_condition_after_barrier_is_not_used(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.config(Path(directory))
            plan = fleet.make_plan(self.rows(8), config, "sealed")
            self.write_gate(config, plan)
            scenes = {row["scene_token"]: row for row in plan["scenes"]}
            with patch.object(fleet.builder, "condition_signature", return_value={"scene_token": "changed"}), \
                    patch.object(fleet.builder, "generate_scene") as generate:
                state = fleet.run_worker(config, plan["workers"][0], scenes, 123, "generation", plan)
                generate.assert_not_called()
            self.assertEqual(state["status"], "failed")
            self.assertIn("scene0", state["failed"])

    def test_all_conditions_finish_before_first_generation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.config(root)
            plan = fleet.make_plan(self.rows(8), config, "sealed")
            events = []

            def render(config, scene, device, lock_fd):
                events.append("condition")

            def generate(config, scene, device, lock_fd):
                self.assertEqual(events.count("condition"), 8)
                self.assertTrue((root / "condition_stage_completed.json").is_file())
                events.append("generation")
                return {"scene_token": scene["scene_token"], "frame_tokens": scene["sample_tokens"]}

            with patch.object(fleet.socket, "gethostname", return_value="host0"), \
                    patch.object(fleet, "load_prepared", return_value=({}, plan)), \
                    patch.object(fleet.builder, "build_condition", side_effect=render), \
                    patch.object(fleet.builder, "generate_scene", side_effect=generate), \
                    patch.object(fleet.builder, "condition_signature", side_effect=lambda config, scene, **kw: {"scene_token": scene["scene_token"]}):
                result = fleet.run_node(config, 0)
            self.assertEqual(result["status"], "complete")
            self.assertEqual(events, ["condition"] * 8 + ["generation"] * 8)
            state = fleet.progress(config, plan)
            self.assertEqual((state["condition_complete_scenes"], state["complete_scenes"]), (8, 8))

    def test_condition_failure_never_starts_generation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.config(root)
            plan = fleet.make_plan(self.rows(8), config, "sealed")

            def render(config, scene, device, lock_fd):
                if scene["scene_token"] == "scene0":
                    raise RuntimeError("render failed")

            with patch.object(fleet.socket, "gethostname", return_value="host0"), \
                    patch.object(fleet, "load_prepared", return_value=({}, plan)), \
                    patch.object(fleet.builder, "build_condition", side_effect=render), \
                    patch.object(fleet.builder, "generate_scene") as generate:
                result = fleet.run_node(config, 0)
                generate.assert_not_called()
            self.assertEqual(result["status"], "failed")
            self.assertEqual(fleet.progress(config, plan)["condition_complete_scenes"], 7)
            self.assertFalse((root / "condition_stage_completed.json").exists())

    def test_generation_only_resume_does_not_render_conditions(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.config(Path(directory))
            plan = fleet.make_plan(self.rows(8), config, "sealed")
            self.finish_conditions(config, plan)
            self.write_gate(config, plan)
            with patch.object(fleet.socket, "gethostname", return_value="host0"), \
                    patch.object(fleet, "load_prepared", return_value=({}, plan)), \
                    patch.object(fleet.builder, "condition_signature", side_effect=lambda config, scene, **kw: {"scene_token": scene["scene_token"]}), \
                    patch.object(fleet.builder, "build_condition") as render, \
                    patch.object(fleet.builder, "generate_scene", side_effect=lambda config, scene, device, fd: {
                        "scene_token": scene["scene_token"], "frame_tokens": scene["sample_tokens"]}):
                result = fleet.run_node(config, 0, "generation")
                render.assert_not_called()
            self.assertEqual(result["status"], "complete")

    def test_status_refuses_legacy_pipelined_workers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.config(root)
            plan = fleet.make_plan(self.rows(8), config, "sealed")
            fleet.builder.write_json(root / "worker00.json", {"status": "running", "completed": []})
            with self.assertRaisesRegex(ValueError, "without the global Condition barrier"):
                fleet.progress(config, plan)

    def test_legacy_sealed_plan_cannot_be_upgraded_in_place(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.config(root)
            plan = fleet.make_plan(self.rows(8), config, "sealed")
            plan.pop("execution_mode")
            plan["schema_version"] = 1
            inputs = {"config": config, "files_sha256": {}}
            inputs["sha256"] = fleet.digest(inputs)
            fleet.builder.write_json(root / "inputs.json", inputs)
            fleet.builder.write_json(root / "plan.json", plan)
            fleet.builder.write_json(root / "prepared.json", {"input_sha256": inputs["sha256"], "plan_sha256": fleet.digest(plan)})
            with self.assertRaisesRegex(ValueError, "fleet plan changed"):
                fleet.load_prepared(config)


if __name__ == "__main__":
    unittest.main()
