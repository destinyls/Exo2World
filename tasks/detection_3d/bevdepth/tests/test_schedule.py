import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from schedule import budget_for_arm, learning_rate_scale, validate_extension  # noqa: E402


def test_original_40k_schedule_is_unchanged():
    for step in (1, 200, 500, 501, 12000, 40000):
        expected = .001 + .999 * (1 + math.cos(math.pi * (step - 1) / 40000)) / 2
        expected *= (1 / 3 + 2 / 3 * (step - 1) / 500) if step <= 500 else 1
        assert learning_rate_scale(step, 40000) == expected


def test_extension_has_no_lr_jump_or_warmup_and_reaches_floor():
    start = 12000
    anchor = learning_rate_scale(start, 40000)
    values = [learning_rate_scale(s, 100000, start, anchor) for s in range(start + 1, 100001)]
    assert values[0] == anchor
    assert values[-1] == pytest.approx(.001)
    assert all(a >= b for a, b in zip(values, values[1:]))
    assert learning_rate_scale(12002, 100000, start, anchor) == values[1]


def test_known_budgets_and_invalid_steps():
    assert budget_for_arm("gt_virtual_100k") == 100000
    assert budget_for_arm("gt_only_40k") == 40000
    with pytest.raises(ValueError):
        budget_for_arm("unknown")
    with pytest.raises(ValueError):
        learning_rate_scale(12000, 100000, 12000, .8)


def test_extension_preserves_all_nonbudget_contract_fields():
    parent = dict(arm="gt_only_40k", budget=40000, qualification=False, global_batch=8, seed=0)
    current = dict(parent, arm="gt_only_100k", budget=100000, qualification=True)
    validate_extension(parent, current, 12000)
    for key, value in (("global_batch", 16), ("seed", 1), ("arm", "gt_virtual_100k")):
        with pytest.raises(ValueError):
            validate_extension(parent, dict(current, **{key: value}), 12000)
