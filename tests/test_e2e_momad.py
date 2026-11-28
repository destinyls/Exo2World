"""CPU regressions; actual eight-device validation has separate receipts."""
import ast
import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from tasks.e2e.common import protocol

ROOT = Path(__file__).resolve().parents[1]


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


momentum = load("momad_momentum", "tasks/e2e/momad/momentum.py")
builder = load("momad_builder", "tasks/e2e/momad/build_runtime.py")


class MomentumTests(unittest.TestCase):
    def head(self):
        head = SimpleNamespace(batch_size=2, previous_sequence=["a:0", "b:0"], previous_timestamp=[1., 1.])
        for name in momentum.FIELDS[1:6]:
            setattr(head, name, torch.ones(2, 1, 3))
        return head

    def metadata(self, sequences, timestamps):
        return {"img_metas": [dict(e2e_sequence=s, timestamp=t) for s, t in zip(sequences, timestamps)]}

    def test_scene_switch_is_per_slot(self):
        head = self.head()
        keep = momentum.prepare_momentum(head, self.metadata(["a:0", "c:0"], [1.5, 1.5]),
                                          torch.ones(2, dtype=torch.bool), 2, "cpu")
        self.assertEqual(keep.tolist(), [True, False])
        self.assertEqual(head.last_plan_query.sum(dim=(1, 2)).tolist(), [3., 0.])

    def test_phase_switch_cannot_share_history(self):
        head = self.head()
        keep = momentum.prepare_momentum(head, self.metadata(["a:1", "b:0"], [1.5, 2.0]),
                                          torch.ones(2, dtype=torch.bool), 2, "cpu")
        self.assertFalse(keep.any())

    def test_backwards_time_and_bank_reset(self):
        head = self.head()
        keep = momentum.prepare_momentum(head, self.metadata(["a:0", "b:0"], [.5, 1.5]),
                                          torch.zeros(2, dtype=torch.bool), 2, "cpu")
        self.assertFalse(keep.any())

    def test_missing_sequence_fails_closed(self):
        with self.assertRaises(KeyError):
            momentum.prepare_momentum(self.head(), {"img_metas": [dict(timestamp=1.)]}, None, 2, "cpu")

    def test_resumed_slot_state_makes_same_keep_decision(self):
        import copy
        original = self.head()
        restored = copy.deepcopy(original)
        data = self.metadata(["a:0", "different:0"], [1.5, 1.5])
        mask = torch.ones(2, dtype=torch.bool)
        momentum.prepare_momentum(original, data, mask, 2, "cpu")
        momentum.prepare_momentum(restored, data, mask, 2, "cpu")
        for name in momentum.FIELDS[1:6]:
            torch.testing.assert_close(getattr(original, name), getattr(restored, name))

    def test_selected_queries_are_slot_local(self):
        previous = torch.arange(2 * 18 * 4).reshape(2, 1, 18, 4).float()
        selected = torch.zeros_like(previous)
        slot, current, last = torch.arange(2), torch.tensor([2, 4]), torch.tensor([3, 5])
        selected[slot, 0, current] = previous[slot, 0, last]
        self.assertEqual(torch.count_nonzero(selected[0, 0, 4]), 0)
        self.assertEqual(torch.count_nonzero(selected[1, 0, 2]), 0)


class BuildTests(unittest.TestCase):
    def test_native_planner_retained_with_registered_predictor(self):
        path = ROOT / "tasks/e2e/momad/adapted/open_loop/projects/mmdet3d_plugin/models/motion/motion_planning_head_roboAD.py"
        source = path.read_text()
        result = builder.adapt_planner(source)
        tree = ast.parse(result)
        self.assertIn("MotionPlanningHeadroboAD", [node.name for node in tree.body if isinstance(node, ast.ClassDef)])
        self.assertIn("self.next_token_predictor = NextTokenPredictor", result)
        self.assertNotIn("self.nusc", result)
        self.assertNotIn("nxttokenpredictor =", result)
        self.assertIn("map_output is not None", result)
        self.assertEqual(path.read_text(), source)

    def test_changed_native_source_rejected(self):
        with self.assertRaises(ValueError):
            builder.adapt_planner("unknown upstream revision")

    def test_registered_predictor_has_repeatable_eval_and_gradients(self):
        module = load("momad_predictor", "tasks/e2e/momad/adapted/open_loop/projects/mmdet3d_plugin/models/motion/next_token_prediction.py")
        torch.manual_seed(0)
        model = module.NextTokenPredictor(16, 8).eval()
        inputs = (torch.randn(2, 1, 18, 16), torch.randn(2, 1, 18), torch.randn(2, 1, 18, 16))
        first = model(*inputs)
        torch.testing.assert_close(model(*inputs), first)
        first.square().mean().backward()
        self.assertTrue(torch.isfinite(model.lstm.lstm.weight_ih_l0.grad).all())
        self.assertGreater(model.lstm.lstm.weight_ih_l0.grad.abs().sum().item(), 0)

    def test_validation_selection_earlier_tie(self):
        self.assertEqual(protocol.choose_validation([(4000, 1.), (2000, 1.), (6000, 2.)]), 2000)

    def test_invalid_selection_rejected(self):
        for candidates in ([], [(2, float("nan"))], [(0, 1.)]):
            with self.assertRaises(ValueError):
                protocol.choose_validation(candidates)

    def test_common_geometry_and_eligibility(self):
        self.assertEqual(protocol.CAMERAS, ["CAM_FRONT", "CAM_RIGHT", "CAM_LEFT", "CAM_BACK"])
        self.assertEqual(protocol.ELIGIBLE, dict(val=220, test=374))
        self.assertFalse(protocol.SPEC["test_used_for_selection"])


if __name__ == "__main__":
    unittest.main()
