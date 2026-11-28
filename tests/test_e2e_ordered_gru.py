import pytest
import torch

from tasks.e2e.common.ordered_gru import check, installed


def test_gru_formula_and_repeated_backward():
    check(torch.device('cpu'))


def test_gru_preserves_parameters_and_scoped_backend():
    layer = torch.nn.GRU(3, 4)
    parameters = list(layer.parameters())
    before = torch.backends.cudnn.enabled
    with pytest.raises(RuntimeError), installed(layer):
        layer(torch.zeros(2, 1, 3))
        assert torch.backends.cudnn.enabled == before
        assert all(a is b for a, b in zip(parameters, layer.parameters()))
        raise RuntimeError('cleanup')
    assert 'forward' not in layer.__dict__


def test_gru_rejects_unqualified_dropout():
    layer = torch.nn.GRU(3, 4, num_layers=2, dropout=.1)
    with pytest.raises(ValueError, match='dropout'), installed(layer):
        pass
