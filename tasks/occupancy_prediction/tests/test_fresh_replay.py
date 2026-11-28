import copy

import pytest

from tasks.occupancy_prediction.common.replay_comparison import IDENTITY, VARIANTS, combine_fresh_variants


def fixture():
    cases = {}
    for v in VARIANTS:
        ranks = []
        for i in range(8):
            row = dict(step=1, domain="gt", index=i, frame_id=str(i), target_sha256="target", lr=1e-5,
                       input_sha256="input", rng_sha256="rng", model_sha256="model", loss=1., grad_norm=2.,
                       exact_native_kwargs=True)
            rank = dict.fromkeys(IDENTITY, "identity")
            rank.update(rank=i, world_size=8, steps=1, resampling_calls={},
                        variants={v: dict(rows=[row], synchronized_parameters_sha256="parameters")})
            ranks.append(rank)
        cases[v] = dict(status="complete", ranks=ranks, variants={v: {}})
    return cases


def test_fresh_comparison_preserves_gate_and_original_records():
    cases = fixture()
    before = copy.deepcopy(cases)
    result = combine_fresh_variants(cases)
    assert cases == before
    record = result["ranks"][0]["variants"]["prepared"]
    assert record["numerical_replay"]["grad_norm"]["strict_tolerance_met"]
    assert record["exact_final_parameters"]
    cases["prepared"]["ranks"][7]["variants"]["prepared"]["rows"][0]["grad_norm"] += .01
    result = combine_fresh_variants(cases)
    assert not result["ranks"][7]["variants"]["prepared"]["numerical_replay"]["grad_norm"]["strict_tolerance_met"]


@pytest.mark.parametrize("field", ["lr", "frame_id", "target_sha256", "model_sha256", "rng_sha256"])
def test_fresh_comparison_rejects_changed_state_or_inputs(field):
    cases = fixture()
    cases["baseline_replay"]["ranks"][0]["variants"]["baseline_replay"]["rows"][0][field] = "changed"
    with pytest.raises(ValueError, match="changed"):
        combine_fresh_variants(cases)


def test_fresh_comparison_requires_all_ranks():
    cases = fixture()
    cases["prepared"]["ranks"].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        combine_fresh_variants(cases)


@pytest.mark.parametrize("field", ["fused_resampling", "ordered_attention", "ordered_dcn"])
def test_fresh_comparison_rejects_operator_change(field):
    cases = fixture()
    cases["prepared"]["ranks"][0][field] = True
    with pytest.raises(ValueError, match="implementation"):
        combine_fresh_variants(cases)


def test_endpoint_checks_are_complete_and_preserve_differences():
    cases = fixture()
    for variant in VARIANTS:
        for rank in cases[variant]["ranks"]:
            rank["variants"][variant]["endpoint_sha256"] = dict.fromkeys(
                ("gradients", "buffers", "optimizer", "rng"), "same")
    combined = combine_fresh_variants(cases)
    assert combined["ranks"][0]["variants"]["prepared"]["exact_endpoint_state"]
    cases["prepared"]["ranks"][0]["variants"]["prepared"]["endpoint_sha256"]["optimizer"] = "changed"
    combined = combine_fresh_variants(cases)
    assert not combined["ranks"][0]["variants"]["prepared"]["exact_endpoint_state"]
    del cases["prepared"]["ranks"][0]["variants"]["prepared"]["endpoint_sha256"]["rng"]
    with pytest.raises(ValueError, match="Incomplete replay endpoint"):
        combine_fresh_variants(cases)


@pytest.mark.parametrize("field", ["kernel_profile", "kernel_identity", "coordinate_reference", "capture_state_steps"])
def test_candidate_identity_is_not_silently_mixed_with_installed_reference(field):
    cases = fixture()
    cases["prepared"]["ranks"][0][field] = "candidate"
    with pytest.raises(ValueError, match="diagnostic implementation"):
        combine_fresh_variants(cases)


def test_capture_timings_cannot_be_promoted_by_combiner():
    from tasks.occupancy_prediction.tools.summarize_performance import prepared_comparison
    cases = fixture()
    cases["prepared"]["throughput_usable"] = False
    result = combine_fresh_variants(cases)
    with pytest.raises(ValueError, match="cannot qualify throughput"):
        prepared_comparison(result)
