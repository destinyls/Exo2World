import copy
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tasks/detection_3d/bevformer"))
from continuation_data import sample_plan
from continuation_protocol import lr_ratio, prefetch_gate, select_candidate


def test_plan_preserves_ratio_sampling_and_resume_cursor():
    lengths = dict(gt=10368, virtual=43011)
    domains = []
    for rank in range(8):
        rng = np.random.default_rng(rank + 17)
        state = copy.deepcopy(rng.bit_generator.state)
        plan = sample_plan(state, lengths, rank, 18000, 100, 0)
        repeated = sample_plan(state, lengths, rank, 18000, 100, 0)
        assert plan[37:] == repeated[37:]
        assert state == rng.bit_generator.state
        for step, (domain, index, seed) in enumerate(plan):
            assert domain == ("virtual" if (rank + 18000 + step) % 2 else "gt")
            assert index == rng.integers(lengths[domain])
            assert 0 <= seed < 2**32
        domains.append([row[0] for row in plan])
    for step in range(100):
        assert sum(d[step] == "virtual" for d in domains) == 4


def test_schedule_has_explicit_new_budget_and_positive_endpoint():
    assert lr_ratio(0, 10000) == 1
    assert lr_ratio(9999, 10000) == pytest.approx(.01)
    assert all(lr_ratio(i, 100) >= lr_ratio(i + 1, 100) for i in range(99))
    with pytest.raises(ValueError):
        lr_ratio(100, 100)


def test_selection_keeps_original_when_continuation_degrades():
    baseline = dict(step=0, mAP_10class=.16)
    assert select_candidate([baseline, dict(step=1000, mAP_10class=.15)]) == baseline
    assert select_candidate([dict(step=1000, mAP_10class=.16), baseline]) == baseline
    with pytest.raises(ValueError):
        select_candidate([dict(step=1, mAP_10class=float("nan"))])


def test_prefetch_requires_identical_inputs_all_ranks_and_speed():
    reference = dict(world_size=8, source_sha256="x", steps=40, sampling_signature=["s"] * 8,
                     input_fingerprints=[["f"]] * 8, finite=True, seconds_per_step=1.1)
    fast = dict(reference, seconds_per_step=.7)
    assert prefetch_gate(reference, fast)["passed"]
    assert not prefetch_gate(reference, reference)["passed"]
    with pytest.raises(ValueError, match="inputs differ"):
        prefetch_gate(reference, dict(fast, input_fingerprints=[["different"]] * 8))
    with pytest.raises(ValueError, match="Non-finite"):
        prefetch_gate(reference, dict(fast, finite=False))
