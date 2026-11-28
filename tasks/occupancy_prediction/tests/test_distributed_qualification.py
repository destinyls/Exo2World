import copy

import numpy as np
import pytest
import torch

from tasks.occupancy_prediction.common.distributed import broadcast_buffers
from tasks.occupancy_prediction.common.qualification import (
    VAL_INDICES,
    check_checkpoint,
    merge_metrics,
    state_digest,
    train_sample,
)


def test_fixed_plan_covers_domains_without_duplicate_indices():
    for step in range(1, 5):
        plan = [train_sample(step, rank) for rank in range(8)]
        assert sum(d == "gt" for d, _ in plan) == 4
        assert len(set(plan)) == 8
    assert len({i for r in range(8) for i in VAL_INDICES[r::8]}) == 16
    with pytest.raises(ValueError):
        train_sample(5, 0)


def test_broadcast_preserves_strided_buffer_storage_and_updates_values():
    module = torch.nn.Module()
    original = torch.arange(6.).reshape(2, 3).t()
    module.register_buffer("position", original)
    module.register_buffer("counter", torch.tensor(2))
    def collective(payload, src):
        assert payload.is_contiguous() and src == 0
        payload.add_(1)
    broadcast_buffers(module, collective)
    assert module.position is original
    assert not module.position.is_contiguous()
    assert torch.equal(module.position, torch.arange(6.).reshape(2, 3).t() + 1)
    assert module.counter.item() == 3


def test_complete_checkpoint_contract():
    good = dict(status="complete", world_size=8, step=2, contract_sha256="frozen",
                ranks=[dict(rank=i, bytes=10) for i in range(8)])
    check_checkpoint(good, "frozen")
    for key, value in [("world_size", 1), ("step", 4), ("contract_sha256", "changed"),
                       ("ranks", good["ranks"][:-1]), ("ranks", good["ranks"][:7] + [good["ranks"][0]])]:
        with pytest.raises(ValueError):
            check_checkpoint(dict(good, **{key: value}), "frozen")


def test_state_digest_covers_optimizer_rng_dtype_and_sampler():
    state = dict(model=torch.arange(10.), optimizer={0: {"exp_avg": torch.ones(3)}},
                 rng=np.arange(5, dtype=np.uint32), step=2, sampler_cursor=2)
    assert state_digest(state) == state_digest(copy.deepcopy(state))
    for key, value in [("sampler_cursor", 3), ("model", torch.arange(10., dtype=torch.float64)),
                       ("optimizer", {0: {"exp_avg": torch.zeros(3)}}), ("rng", np.arange(6))]:
        assert state_digest(state) != state_digest(dict(state, **{key: value}))


def shards():
    matrix = np.eye(17, dtype=np.int64)
    return [dict(rank=r, indices=list(VAL_INDICES[r::8]),
                 frame_ids=[f"gt:{i}" for i in VAL_INDICES[r::8]],
                 confusion_matrix=matrix.tolist(), valid_voxels=17) for r in range(8)]


def test_rank_merge_requires_complete_unique_samples():
    expected = [f"gt:{i}" for i in VAL_INDICES]
    assert merge_metrics(expected, shards())["samples"] == 16
    assert merge_metrics(expected, shards())["semantic_miou"] == 1.
    bad = shards()
    bad[1]["frame_ids"] = bad[0]["frame_ids"]
    with pytest.raises(ValueError):
        merge_metrics(expected, bad)
    bad = shards()
    bad[1]["indices"] = bad[0]["indices"]
    with pytest.raises(ValueError):
        merge_metrics(expected, bad)
    with pytest.raises(ValueError):
        merge_metrics(expected, shards()[:-1])
