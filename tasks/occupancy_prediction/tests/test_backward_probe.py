from types import SimpleNamespace

import torch

from tasks.occupancy_prediction.common.backward_probe import BackwardProbe


def test_native_backward_keeps_first_result(tmp_path):
    x = torch.randn(3, 4, requires_grad=True)
    expected = torch.sigmoid(x)
    with BackwardProbe(tmp_path / "capture.pt") as probe:
        expected.sum().backward()
    torch.testing.assert_close(x.grad, expected * (1 - expected))
    assert probe.calls["aten.sigmoid_backward.default"] == 1
    assert probe.first is None
    assert not (tmp_path / "capture.pt").exists()


def test_first_difference_capture_and_mutation_exclusion(tmp_path):
    class Function:
        _schema = SimpleNamespace(is_mutable=False)
        calls = 0

        def __str__(self):
            return "test.backward.default"

        def __call__(self, x):
            self.calls += 1
            return x + self.calls

    function = Function()
    probe = BackwardProbe(tmp_path / "capture.pt")
    x = torch.ones(3)
    result = probe.__torch_dispatch__(function, (), (x,))
    assert torch.equal(result, x + 1)
    assert probe.first["differences"][0]["max_absolute"] == 1
    capture = torch.load(probe.output, weights_only=True)
    assert torch.equal(capture["args"][0], x)
    assert torch.equal(capture["outputs"], result)
    probe = BackwardProbe(tmp_path / "mutable.pt")
    function._schema = SimpleNamespace(is_mutable=True)
    before = function.calls
    probe.__torch_dispatch__(function, (), (x,))
    assert function.calls == before + 1
    assert probe.first is None
