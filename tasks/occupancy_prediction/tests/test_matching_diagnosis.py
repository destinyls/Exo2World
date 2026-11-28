from types import SimpleNamespace

import pytest
import torch

from tasks.occupancy_prediction.common.matching_diagnosis import matching_assignment_diagnosis


class MaskHungarianAssigner3D:
    def assign(self, left, right):
        cost = torch.einsum('nc,mc->nm', left, right).detach().cpu()
        index = cost.argmin(dim=0)
        return SimpleNamespace(num_gts=right.shape[0], gt_inds=index, labels=index.clone())


def model():
    m = torch.nn.Linear(2, 2)
    m.assigner = MaskHungarianAssigner3D()
    return m


def test_real_cost_scope_preserves_loss_gradients_and_restores():
    m, record = model(), {}
    left = torch.tensor([[1., 3.], [2., 4.]], requires_grad=True)
    right = torch.tensor([[1., 1.]])
    original = m.assigner.assign
    def dot(a, b):
        assert not torch.is_grad_enabled()
        return a @ b.T
    with matching_assignment_diagnosis(m, True, record, dot=dot):
        m.assigner.assign(left, right)
        (left.square().sum()).backward()
    assert torch.equal(left.grad, 2 * left.detach())
    assert m.assigner.assign == original
    assert record['calls'][0]['passed']
    assert record['calls'][0]['cost_count'] == 1
    assert not record['throughput_usable']


def test_close_cost_with_changed_assignment_fails_and_restores():
    m, record = model(), {}
    left = torch.tensor([[1.000001], [1.0]])
    right = torch.ones(1, 1)
    original = m.assigner.assign
    with pytest.raises(RuntimeError, match='Hungarian assignment'):
        with matching_assignment_diagnosis(m, True, record, dot=lambda a, b: (a @ b.T).flip(0)):
            m.assigner.assign(left, right)
    assert record['calls'][0]['cost_close']
    assert not record['calls'][0]['assignment_equal']
    assert m.assigner.assign == original


def test_dot_outside_tolerance_is_rejected():
    m, record = model(), {}
    with pytest.raises(RuntimeError, match='original tolerance'):
        with matching_assignment_diagnosis(m, True, record, dot=lambda a, b: a @ b.T + 1):
            m.assigner.assign(torch.ones(2, 3), torch.ones(1, 3))
    assert not record['calls'][0]['passed']


def test_failed_real_dot_is_captured_without_relaxing_tolerance(tmp_path):
    m, record = model(), {}
    capture = tmp_path / 'failure.pt'
    with pytest.raises(RuntimeError, match='original tolerance'):
        with matching_assignment_diagnosis(m, True, record, dot=lambda a, b: a @ b.T + 1,
                                          capture_failure=capture):
            m.assigner.assign(torch.ones(2, 3), torch.ones(1, 3))
    data = torch.load(capture, weights_only=True)
    assert torch.equal(data['actual'], data['expected'] + 1)
    assert data['metadata']['outside_tolerance'] == 2
    assert data['metadata']['max_tolerance_ratio'] > 1
    assert not record['calls'][0]['passed']


def test_no_cost_evidence_is_not_a_pass():
    with pytest.raises(RuntimeError, match='No real matching dots'):
        with matching_assignment_diagnosis(model(), True, {}, dot=lambda a, b: a @ b.T):
            pass


def test_disabled_does_not_modify_model_or_require_assigner():
    record = {}
    with matching_assignment_diagnosis(torch.nn.Linear(2, 2), False, record):
        pass
    assert record == {}
