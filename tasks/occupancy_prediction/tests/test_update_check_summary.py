import copy

import pytest

from tasks.occupancy_prediction.tools.summarize_update_checks import compare


def receipt(case, seconds):
    variant = f"cached_{case}"
    ranks = []
    for rank in range(8):
        rows = [dict(step=step, domain="gt", index=rank+step, frame_id=f"{rank}-{step}",
                     target_sha256="target", input_sha256="input", rng_sha256="rng", model_sha256="model",
                     loss=1., grad_norm=3., gradient_check_clip_host_seconds=.1) for step in (1, 2)]
        ranks.append(dict(rank=rank, model="example", steps=2, warmup=1, data={"gt": "frozen"},
                          manifest_sha256="code", dtype="float32", global_batch=8, optimizer="AdamW",
                          lr=1e-5, weight_decay=.01, grad_clip=35, history=[0],
                          variants={variant: dict(rows=rows, same_gradient_clipping=dict(
                              exact_norm=True, exact_clipped_gradients=True, tensors=200))}))
    return dict(status="complete", model="example", world_size=8, ranks=ranks,
                variants={variant: dict(critical_path_seconds=seconds)})


def test_incremental_speed_and_exact_gradient_proof():
    result = compare(receipt("legacy", 2.), receipt("norm", 1.5))
    assert result["step_time_reduction_percent"] == 25.
    assert result["throughput_improvement_percent"] == pytest.approx(100/3)
    assert result["exact_clipping_all_ranks"]


def test_native_trajectory_drift_is_recorded_not_called_equivalent():
    base, optimized = receipt("legacy", 2.), receipt("norm", 1.5)
    optimized["ranks"][0]["variants"]["cached_norm"]["rows"][1]["loss"] = 1.1
    result = compare(base, optimized)
    assert not result["fresh_process_numerical_replay"]["loss"]["strict_tolerance_met"]
    assert result["exact_clipping_all_ranks"]


@pytest.mark.parametrize("damage", ["rank", "proof", "source", "input", "rows"])
def test_reject_incomplete_or_incomparable_results(damage):
    base, optimized = receipt("legacy", 2.), copy.deepcopy(receipt("norm", 1.5))
    rank = optimized["ranks"][0]
    case = rank["variants"]["cached_norm"]
    if damage == "rank":
        optimized["ranks"].pop()
    elif damage == "proof":
        case["same_gradient_clipping"]["exact_norm"] = False
    elif damage == "source":
        rank["manifest_sha256"] = "changed"
    elif damage == "input":
        case["rows"][1]["target_sha256"] = "changed"
    else:
        case["rows"].pop()
    with pytest.raises(ValueError):
        compare(base, optimized)
