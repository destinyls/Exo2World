import ast
import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

MODULE = Path(__file__).resolve().parents[1] / "tasks/e2e/diffusiondrive"


class RecoveryTest(unittest.TestCase):
    def test_device_probe_precedes_model_imports(self):
        tree = ast.parse((MODULE / "recover_stage1.py").read_text())
        run = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "run")
        probe = [node for node in ast.walk(run) if isinstance(node, ast.Assign)
                 and any(isinstance(target, ast.Name) and target.id == "occupancy" for target in node.targets)]
        imports = [node for node in ast.walk(run) if isinstance(node, ast.ImportFrom)]
        self.assertEqual(len(probe), 1)
        self.assertTrue(imports)
        self.assertTrue(all(probe[0].lineno < node.lineno for node in imports))

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        tree = ast.parse((MODULE / "gradient_diagnostics.py").read_text())
        node = next(n for n in tree.body if isinstance(n, ast.ClassDef))
        node.decorator_list = []
        scope = dict(Hook=object, Path=Path, torch=torch, math=math, json=json)
        exec(compile(ast.Module(body=[node], type_ignores=[]), "diagnostics", "exec"), scope)
        self.hook = scope[node.name](self.root / "diagnostics")
        self.model = torch.nn.Linear(2, 1, bias=False)
        self.model.weight.grad = torch.tensor([[1.0, 2.0]])
        self.runner = SimpleNamespace(
            iter=83828, rank=0, model=SimpleNamespace(module=self.model),
            log_buffer=SimpleNamespace(val_history={"grad_norm": [2.0]}),
            outputs={"loss": torch.tensor(3.0)},
            hooks=[SimpleNamespace(loss_scaler=SimpleNamespace(state_dict=lambda: {"scale": 32.0}))],
            logger=SimpleNamespace(error=lambda *args: None))

    def test_finite_step_has_no_output_or_mutation(self):
        before = self.model.weight.detach().clone()
        gradient = self.model.weight.grad.clone()
        self.hook.after_train_iter(self.runner)
        self.assertFalse(self.hook.output_dir.exists())
        self.assertTrue(torch.equal(before, self.model.weight))
        self.assertTrue(torch.equal(gradient, self.model.weight.grad))

    def test_nonfinite_gradient_is_reported_not_replaced(self):
        self.model.weight.grad[0, 0] = float("inf")
        self.runner.log_buffer.val_history["grad_norm"] = [float("inf")]
        before = self.model.weight.detach().clone()
        self.hook.after_train_iter(self.runner)
        receipt = json.loads((self.hook.output_dir / "nonfinite_083829_rank_0.json").read_text())
        self.assertEqual(receipt["nonfinite_gradient_elements"], {"weight": 1})
        self.assertEqual(receipt["nonfinite_parameters"], [])
        self.assertEqual(receipt["amp_scalers"], [{"scale": 32.0}])
        self.assertTrue(torch.isinf(self.model.weight.grad[0, 0]))
        self.assertTrue(torch.equal(before, self.model.weight))
        self.assertTrue(receipt["existing_stop_guard_preserved"])

    def test_publish_only_successful_new_receipts(self):
        spec = importlib.util.spec_from_file_location("recover_stage1", MODULE / "recover_stage1.py")
        recovery = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(recovery)
        old, new = self.root / "old", self.root / "new"
        for directory in (old, new):
            (directory / "logs").mkdir(parents=True)
        receipt = new / "logs/stage1_val_084000.exit.json"
        receipt.write_text('{"returncode": 1}')
        with self.assertRaises(ValueError):
            recovery.publish_exit(new, old, "stage1_val_084000")
        receipt.write_text('{"returncode": 0}')
        recovery.publish_exit(new, old, "stage1_val_084000")
        target = old / "logs" / receipt.name
        self.assertEqual(target.resolve(), receipt.resolve())
        with self.assertRaises(FileExistsError):
            recovery.publish_exit(new, old, "stage1_val_084000")


if __name__ == "__main__":
    unittest.main()
