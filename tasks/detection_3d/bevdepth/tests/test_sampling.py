import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sampling import CycleSampler, phase_indices  # noqa: E402


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_five_phases_cover_all_81_frames_exactly_once(split):
    indices = list(phase_indices(81, split, True))
    assert sorted(i for _, i in indices) == list(range(81))
    assert Counter(p for p, _ in indices) == {0: 17, 1: 16, 2: 16, 3: 16, 4: 16}
    for phase in range(5):
        frames = [i for p, i in indices if p == phase]
        assert all(b - a == 5 for a, b in zip(frames, frames[1:]))


def test_legacy_evaluation_is_opt_in_preserved():
    assert list(phase_indices(81, "test")) == [(0, i) for i in range(0, 81, 5)]
    assert len(list(phase_indices(81, "train"))) == 81


@pytest.mark.parametrize("world,batch", [(1, 1), (8, 1), (8, 2), (8, 3)])
@pytest.mark.parametrize("mixed", [False, True])
def test_every_domain_cycle_covers_each_anchor_once(world, batch, mixed):
    sizes = {"gt": 17, "virtual": 31} if mixed else {"gt": 17}
    sampler = CycleSampler(sizes, 43, world, batch, mixed)
    observed = {domain: [] for domain in sizes}
    for step in range(150):
        domains = []
        for rank in range(world):
            for item in range(batch):
                domain, index = sampler.sample(step, rank, item)
                observed[domain].append(index)
                domains.append(domain)
        if mixed and world * batch % 2 == 0:
            assert Counter(domains) == {"gt": world * batch // 2, "virtual": world * batch // 2}
    for domain, indices in observed.items():
        size = sizes[domain]
        for offset in range(0, len(indices) - size + 1, size):
            assert sorted(indices[offset : offset + size]) == list(range(size))
        assert max(Counter(indices).values()) - min(Counter(indices).values()) <= 1


def test_resume_and_out_of_order_prefetch_are_identical():
    sizes = {"gt": 10368, "virtual": 43011}
    sampler = CycleSampler(sizes, 0, 8, 1, True)
    expected = [sampler.sample(12000, rank) for rank in range(8)]
    for step in [99999, 1, 50000, 12001]:
        sampler.sample(step, 7)
    restored = CycleSampler(sizes, 0, 8, 1, True)
    assert expected == [sampler.sample(12000, r) for r in range(8)]
    assert expected == [restored.sample(12000, r) for r in range(8)]


def test_no_rank_duplicates_before_a_cycle_boundary():
    sampler = CycleSampler({"gt": 10368, "virtual": 43011}, 0, 8, 1, True)
    for step in range(10):
        values = [sampler.sample(step, rank) for rank in range(8)]
        assert len(set(values)) == 8


@pytest.mark.parametrize("world,batch", [(1, 1), (8, 1), (8, 3)])
def test_proportional_cycles_cover_merged_pool_once(world, batch):
    sizes = {"gt": 13, "virtual": 31}
    sampler = CycleSampler(sizes, 43, world, batch, True, "dataset_proportional")
    observed = [sampler.sample(step, rank, item) for step in range(100)
                for rank in range(world) for item in range(batch)]
    pool = {(d, i) for d, size in sizes.items() for i in range(size)}
    for start in range(0, len(observed) - 44 + 1, 44):
        assert set(observed[start:start + 44]) == pool
    expected = sampler.expected_counts(100)
    actual = Counter(observed)
    for domain, values in expected.items():
        assert values.tolist() == [actual[domain, i] for i in range(sizes[domain])]


def test_proportional_resume_prefetch_and_gt_only_identity():
    sizes = {"gt": 10368, "virtual": 43011}
    sampler = CycleSampler(sizes, 0, 8, 1, True, "dataset_proportional")
    expected = [sampler.sample(6672, r) for r in range(8)]  # Cross a merged-cycle boundary.
    sampler.sample(99999, 7)
    restored = CycleSampler(dict(reversed(list(sizes.items()))), 0, 8, 1, True, "dataset_proportional")
    assert expected == [restored.sample(6672, r) for r in range(8)]
    counts = restored.expected_counts(100000)
    assert sum(v.sum() for v in counts.values()) == 800000
    assert counts["virtual"].sum() / 800000 == pytest.approx(43011 / 53379, abs=.001)
    batches = [[sampler.sample(step, r)[0] for r in range(8)] for step in range(30)]
    assert any(batch.count("gt") != 4 for batch in batches)
    old = CycleSampler({"gt": 13}, 0, 8, 1, False)
    new = CycleSampler({"gt": 13}, 0, 8, 1, False, "dataset_proportional")
    assert [old.sample(s, r) for s in range(20) for r in range(8)] == [
        new.sample(s, r) for s in range(20) for r in range(8)]


def test_unknown_sampling_policy_rejected():
    with pytest.raises(ValueError, match="policy"):
        CycleSampler({"gt": 13}, 0, 8, 1, False, "typo")
