import copy

import pytest

from tasks.occupancy_prediction.tools.summarize_performance import prepared_comparison, utilization


def test_busy_time_excludes_warmup_and_requires_all_cards():
    receipt = dict(world_size=8, ranks=[dict(warmup=2, variants={"baseline": dict(rows=[
        dict(step=1, started_unix=0., finished_unix=1.),
        dict(step=3, started_unix=2., finished_unix=3.)])})])
    samples = [dict(unix=1., busy_percent={str(i): 0 for i in range(8)}),
               dict(unix=2.1, busy_percent={str(i): 50 for i in range(8)}),
               dict(unix=2.9, busy_percent={str(i): 100 for i in range(8)})]
    result = utilization(receipt, samples, "baseline")
    assert result["mean_percent"] == 75.
    assert result["observations"] == 2
    samples[2]["busy_percent"].pop("7")
    assert utilization(receipt, samples, "baseline")["mean_percent"] is None
    assert utilization(receipt, [], "baseline")["mean_percent"] is None


def test_prepared_summary_uses_warmed_baseline_and_requires_all_rank_proofs():
    variants = {k: dict(rows=[dict(exact_native_kwargs=True)], synchronized_parameters_sha256=k,
                        equivalent_targets_plan_initial_input_and_state=True,
                        numerical_replay={f: dict(strict_tolerance_met=True) for f in ("loss", "grad_norm")})
                for k in ("baseline", "baseline_replay", "prepared")}
    receipt = dict(ranks=[dict(rank=i, steps=1, variants=copy.deepcopy(variants)) for i in range(8)],
                   variants={k: dict(critical_path_seconds=v) for k, v in
                             (("baseline", 2.), ("baseline_replay", 1.), ("prepared", .8))})
    result = prepared_comparison(receipt)
    assert result["throughput_improvement_percent"] == 25.
    assert result["step_time_reduction_percent"] == pytest.approx(20.)
    assert result["faster_than_both_baselines_by_two_percent"]
    assert result["strict_throughput_and_numerical_acceptance"]
    assert result["endpoint_scope"] == "legacy_receipt_no_full_endpoint_checks"
    endpoint = copy.deepcopy(receipt)
    for rank in endpoint["ranks"]:
        for case in rank["variants"].values():
            case.update(endpoint_sha256={k: "same" for k in ("gradients", "buffers", "optimizer", "rng")},
                        exact_endpoint_state=True,
                        exact_final_parameters=True, synchronized_parameters_sha256="same")
    assert prepared_comparison(endpoint)["endpoint_scope"].startswith("exact_gradients")
    assert prepared_comparison(endpoint)["strict_throughput_and_numerical_acceptance"]
    different = copy.deepcopy(endpoint)
    different["ranks"][7]["variants"]["prepared"]["endpoint_sha256"]["rng"] = "different"
    assert not prepared_comparison(different)["strict_throughput_and_numerical_acceptance"]
    endpoint["ranks"][7]["variants"]["prepared"]["exact_endpoint_state"] = False
    rejected = prepared_comparison(endpoint)
    assert not rejected["endpoint_replay"]["prepared"]
    assert not rejected["strict_throughput_and_numerical_acceptance"]
    endpoint["ranks"][7]["variants"]["prepared"]["endpoint_sha256"].pop("rng")
    with pytest.raises(ValueError, match="endpoint"):
        prepared_comparison(endpoint)
    variable = copy.deepcopy(receipt)
    variable["ranks"][7]["variants"]["baseline_replay"]["numerical_replay"]["loss"]["strict_tolerance_met"] = False
    partial = prepared_comparison(variable)
    assert partial["faster_than_both_baselines_by_two_percent"]
    assert not partial["strict_throughput_and_numerical_acceptance"]
    bad = copy.deepcopy(receipt)
    bad["ranks"][7]["variants"]["prepared"]["rows"][0]["exact_native_kwargs"] = False
    with pytest.raises(ValueError, match="input proof"):
        prepared_comparison(bad)
    bad = copy.deepcopy(receipt)
    bad["ranks"][7]["variants"]["prepared"]["synchronized_parameters_sha256"] = "different"
    with pytest.raises(ValueError, match="synchronized"):
        prepared_comparison(bad)
