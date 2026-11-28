import torch

from tasks.occupancy_prediction.tools.analyze_matching_capture import analyze


def test_diagnostic_oracle_is_not_acceptance():
    a, b = torch.tensor([[1., 2.], [3., 4.]]), torch.tensor([[1., 0.]])
    actual = a @ b.T
    expected = actual + 0.01
    result = analyze(dict(left=a, right=b, expected=expected, actual=actual,
                          metadata={'close': False}))
    assert result['outside_tolerance'] == 2
    assert all(row['candidate_error_to_fp64'] == 0 for row in result['worst_pairs'])
    assert 'does not replace' in result['scope']
    assert 'passed' not in result
