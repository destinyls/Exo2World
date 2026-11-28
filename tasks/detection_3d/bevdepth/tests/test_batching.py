"""Model-side CPU tests; run separately with torch/OpenCV installed."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset import PlannedBatches, to_device  # noqa: E402


class FakeData:
    def __init__(self, domain):
        self.domain = domain
        self.infos = list(range(19))

    def frame(self, index):
        return dict(
            images=torch.zeros(1, 1, 4, 3, 4, 4),
            mats={"bda_mat": torch.eye(4)[None]},
            depth=torch.ones(1, 4, 4, 4),
            boxes=torch.zeros(index % 3, 9),
            labels=torch.zeros(index % 3, dtype=torch.long),
            token=f"{self.domain}-{index}",
            index=index,
        )


def plan(rank, start=0, size=1, mixed=True):
    value = PlannedBatches("unused", mixed, rank, 0, 20, start, size)
    value.datasets = {domain: FakeData(domain) for domain in value.paths}
    return value


def test_mixed_ratio_is_exact_across_eight_ranks():
    for size in (1, 2, 3):
        for step in (0, 1, 10):
            domains = [d for rank in range(8) for d in plan(rank, size=size)[step]["domain"]]
            assert domains.count("gt") == domains.count("virtual") == 4 * size


def test_prefetch_or_resume_does_not_change_sampling():
    uninterrupted = plan(5, size=2)
    before = uninterrupted[10]
    uninterrupted[13]
    after = uninterrupted[10]
    resumed = plan(5, start=10, size=2)[0]
    assert before["token"] == after["token"] == resumed["token"]
    assert before["domain"] == resumed["domain"]
    assert resumed["step"] == 11


def test_gt_only_and_variable_length_targets_survive_transfer():
    batch = to_device(plan(0, size=3, mixed=False)[2], torch.device("cpu"))
    assert batch["domain"] == ["gt"] * 3
    assert batch["images"].shape == (3, 1, 4, 3, 4, 4)
    assert batch["depth"].shape == (3, 4, 4, 4)
    assert len(batch["boxes"]) == len(batch["labels"]) == 3
    assert all(box.shape[-1] == 9 for box in batch["boxes"])


def test_cycle_batches_cover_all_frames_and_resume_without_prefetch_skips():
    plans = [plan(rank) for rank in range(8)]
    for value in plans:
        value.sampling = "cycle"
    seen = {"gt": [], "virtual": []}
    for step in range(20):
        for value in plans:
            batch = value[step]
            for domain, index in zip(batch["domain"], batch["index"]):
                seen[domain].append(index)
    for indices in seen.values():
        for offset in range(0, len(indices) - 18, 19):
            assert sorted(indices[offset:offset + 19]) == list(range(19))
    resumed = plan(5, start=10)
    resumed.sampling = "cycle"
    assert resumed[0]["token"] == plans[5][10]["token"]
