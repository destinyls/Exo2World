import copy
import random

import numpy as np
import pytest

from tasks.detection_3d.common.experiment import (
    BUDGETS,
    candidate_steps,
    coverage_report,
    lr_scale,
    merge_predictions,
    require_candidate,
)
from tasks.detection_3d.common.sampling import CycleSampler


def test_candidate_gate_and_schedule():
    assert set(BUDGETS) == {"bevdepth", "bevformer", "polarformer", "sparsebev", "streampetr", "bevdet4d", "bevformer_v2", "bevheight", "bevheight_plus"}
    assert set(BUDGETS.values()) == {200_000}
    assert candidate_steps(200_000) == list(range(12_000, 200_001, 2000))
    assert len(candidate_steps(200_000)) == 95
    assert lr_scale(0, 200_000) == pytest.approx(1 / 3)
    assert lr_scale(199999, 200_000) == pytest.approx(.001, abs=1e-8)
    assert candidate_steps(100_000) == list(range(12_000, 100_001, 2000))
    for old_budget in (40_000, 120_000):
        with pytest.raises(ValueError, match="budget"):
            candidate_steps(old_budget)
    for step, unseen in ((10_000, 0), (12_000, 1)):
        with pytest.raises(ValueError):
            require_candidate(step, {"gt": {"unseen": unseen}}, 200_000)
    require_candidate(12_000, {"gt": {"unseen": 0}, "virtual": {"unseen": 0}}, 200_000)


@pytest.mark.parametrize("world", [1, 8])
@pytest.mark.parametrize("mixed", [False, True])
def test_cycle_coverage_counts_consumed_updates(world, mixed):
    sizes = {"gt": 13, "virtual": 31} if mixed else {"gt": 13}
    sampler = CycleSampler(sizes, 7, world, 1, mixed)
    counts = {d: np.zeros(n, dtype=np.int64) for d, n in sizes.items()}
    for step in range(12):
        for rank in range(world):
            domain, i = sampler.sample(step, rank)
            counts[domain][i] += 1
        coverage_report(counts, step + 1, world, mixed)
    # Prefetching future items must not change committed coverage or resume order.
    before = copy.deepcopy(counts)
    expected = [sampler.sample(12, rank) for rank in range(world)]
    for rank in range(world):
        sampler.sample(13, rank)
    restored = CycleSampler(sizes, 7, world, 1, mixed)
    assert [restored.sample(12, rank) for rank in range(world)] == expected
    for d in counts:
        np.testing.assert_array_equal(before[d], counts[d])


@pytest.mark.parametrize("mixed", [False, True])
def test_proportional_coverage_matches_exact_committed_sequence(mixed):
    sizes = {"gt": 13, "virtual": 31} if mixed else {"gt": 13}
    sampler = CycleSampler(sizes, 7, 8, 1, mixed, "dataset_proportional")
    counts = {d: np.zeros(n, dtype=np.int64) for d, n in sizes.items()}
    for step in range(20):
        for rank in range(8):
            domain, index = sampler.sample(step, rank)
            counts[domain][index] += 1
        coverage_report(counts, step + 1, 8, mixed, "dataset_proportional", seed=7)
    counts["gt"][0] += 1
    with pytest.raises(ValueError, match="coverage"):
        coverage_report(counts, 20, 8, mixed, "dataset_proportional", seed=7)


def test_rank_merge_checks_tokens_as_well_as_indices():
    ids = [f"gt:{n}" for n in range(4)]
    rows = [dict(status="complete", rank=r, world_size=2, indices=[r, r + 2],
                 predictions={ids[r]: {}, ids[r + 2]: {}}) for r in range(2)]
    assert set(merge_predictions(rows, ids)) == set(ids)
    rows[1]["predictions"] = {"gt:wrong": {}, ids[3]: {}}
    with pytest.raises(ValueError, match="tokens"):
        merge_predictions(rows, ids)


def test_augmentation_does_not_consume_model_rng():
    torch = pytest.importorskip("torch")
    from tasks.detection_3d.common.runner_data import augmentation_seed

    random.seed(9)
    np.random.seed(9)
    torch.manual_seed(9)
    python, numpy, cpu = random.getstate(), np.random.get_state(), torch.get_rng_state()
    with augmentation_seed(0, 3, 18):
        first = (random.random(), np.random.random(), float(torch.rand(())))
    with augmentation_seed(0, 3, 18):
        second = (random.random(), np.random.random(), float(torch.rand(())))
    assert first == second and random.getstate() == python
    np.testing.assert_array_equal(np.random.get_state()[1], numpy[1])
    assert torch.equal(torch.get_rng_state(), cpu)


def test_collation_preserves_geometry_metadata():
    torch = pytest.importorskip("torch")
    from tasks.detection_3d.common.runner_data import identity, to_device

    item = dict(img=torch.zeros(1, 3, 4, 3, 2, 2), img_metas=[{0: {"can_bus": np.zeros(18)}}])
    batch = next(iter(torch.utils.data.DataLoader([item], batch_size=None, collate_fn=identity)))
    converted = to_device(batch, "cpu")
    assert isinstance(converted["img_metas"][0][0]["can_bus"], np.ndarray)
