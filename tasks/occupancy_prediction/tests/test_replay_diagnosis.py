import copy

import torch

from tasks.occupancy_prediction.tools.diagnose_prepared_replay import compare_trees, layouts, numerical_gate


def test_comparison_keeps_small_value_failures():
    a = {"p": torch.tensor([1., 0., 2.])}
    b = {"p": torch.tensor([1., 2e-5, 2.])}
    result = compare_trees(a, b)
    assert not result["passed"]
    assert result["failed_elements"] == 1
    assert result["largest"][0]["path"] == "/p"


def test_comparison_preserves_dtype_structure_and_finiteness():
    a = {"state": {0: {"x": torch.ones(3)}}, "groups": [{"lr": 1e-5}]}
    assert compare_trees(a, a)["passed"]
    assert not compare_trees(a, {"other": 0})["passed"]
    assert not compare_trees(torch.ones(3), torch.ones(3).double())["passed"]
    assert not compare_trees(torch.tensor([float("nan")]), torch.tensor([float("nan")]))["passed"]
    assert not compare_trees(torch.tensor([1]), torch.tensor([2]))["passed"]


def test_layout_detects_equal_shape_different_stride():
    a = torch.ones(2, 2)
    assert layouts(a) != layouts(a.T)


def test_numerical_gate_rejects_any_rank_gradient_or_prediction_failure():
    variant = dict(exact_rng=True, exact_operator_counts=False, changed_prediction_voxels=0,
                   **{k: dict(passed=True) for k in ("loss_parts", "gradients", "model", "optimizer")})
    ranks = [dict(rank=i, rows=[dict(exact_native_kwargs=True, variants={"prepared": copy.deepcopy(variant)})])
             for i in range(8)]
    assert numerical_gate(ranks, "prepared")
    assert not numerical_gate(ranks[:7], "prepared")
    ranks[-1]["rows"][0]["variants"]["prepared"]["gradients"]["passed"] = False
    assert not numerical_gate(ranks, "prepared")
    ranks[-1]["rows"][0]["variants"]["prepared"]["gradients"]["passed"] = True
    ranks[-1]["rows"][0]["variants"]["prepared"]["changed_prediction_voxels"] = 1
    assert not numerical_gate(ranks, "prepared")
