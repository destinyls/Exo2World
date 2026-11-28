import copy

import pytest
import torch

from tasks.occupancy_prediction.common.replay_comparison import IDENTITY
from tasks.occupancy_prediction.tools.compare_kernel_states import compare_capture, compare_directories


def capture():
    identity = dict.fromkeys(IDENTITY, "unchanged")
    identity.update(world_size=8, rank=0, lr=1e-5, fused_resampling=True,
                    ordered_attention=False, ordered_dcn=False, kernel_profile="installed",
                    kernel_identity=None, coordinate_reference=None, capture_state_steps=[1], steps=1)
    row = dict(step=1, domain="gt", index=40, frame_id="frame", target_sha256="target", lr=1e-5,
               input_sha256="input", rng_sha256="rng", model_sha256="model", loss=1., grad_norm=1.)
    state = dict(parameters={"p": torch.ones(2)}, gradients={"p": torch.ones(2)},
                 buffers={"n": torch.tensor(1)},
                 optimizer={"state": {0: {"moment": torch.zeros(2)}}, "param_groups": [dict(lr=1e-5, params=[0])]},
                 rng={"torch": torch.tensor([0, 2], dtype=torch.uint8), "python": (1, 2),
                      "numpy": (1, 2), "device": torch.tensor([0, 2], dtype=torch.uint8)},
                 step=1, sampler_cursor=1,
                 scheduler=dict(kind="constant", lr=1e-5))
    return dict(identity=identity, rows=[row], state=state,
                gradient_scope="post-DDP, post-clip, before next zero_grad")


def test_unchanged_capture_passes_but_low_magnitude_optimizer_error_does_not():
    a = capture()
    b = copy.deepcopy(a)
    b["identity"]["kernel_profile"] = "stride"
    assert compare_capture(a, b, "installed", "stride")["passed"]
    b["state"]["optimizer"]["state"][0]["moment"][0] = 2e-5
    result = compare_capture(a, b, "installed", "stride")
    assert not result["passed"]
    assert result["checks"]["optimizer"]["failed_elements"] == 1


@pytest.mark.parametrize("field", ["parameters", "gradients", "buffers", "optimizer", "rng", "scheduler"])
def test_full_state_cannot_omit_a_component(field):
    a, b = capture(), capture()
    del b["state"][field]
    with pytest.raises(ValueError, match="Incomplete full-state"):
        compare_capture(a, b, "installed", "installed")


@pytest.mark.parametrize("field", ["manifest_sha256", "lr", "data", "history"])
def test_profile_comparison_does_not_allow_changed_experiment(field):
    a, b = capture(), capture()
    b["identity"][field] = "different"
    with pytest.raises(ValueError, match="identity"):
        compare_capture(a, b, "installed", "installed")


def test_continuous_rows_rng_and_positions_are_checked():
    a, b = capture(), capture()
    b["state"]["rng"]["torch"][0] = 1
    assert not compare_capture(a, b, "installed", "installed")["passed"]
    b = capture()
    b["rows"] = []
    with pytest.raises(ValueError, match="trajectory"):
        compare_capture(a, b, "installed", "installed")
    b = capture()
    b["state"]["sampler_cursor"] = 2
    with pytest.raises(ValueError, match="position"):
        compare_capture(a, b, "installed", "installed")
    b = capture()
    del b["state"]["rng"]["device"]
    with pytest.raises(ValueError, match="RNG"):
        compare_capture(a, b, "installed", "installed")


def test_comparison_requires_all_eight_captures(tmp_path):
    a = tmp_path / "a"
    b = tmp_path / "b"
    a.mkdir()
    b.mkdir()
    for rank in range(8):
        state = capture()
        state["identity"]["rank"] = rank
        torch.save(state, a / f"state_001_rank_{rank}.pt")
        if rank != 7:
            torch.save(state, b / f"state_001_rank_{rank}.pt")
    with pytest.raises(FileNotFoundError):
        compare_directories(a, b, [1], "installed", "installed")
    torch.save(state, b / "state_001_rank_7.pt")
    assert compare_directories(a, b, [1], "installed", "installed")["status"] == "passed"


def test_comparison_requires_explicit_steps(tmp_path):
    with pytest.raises(ValueError, match="Explicit"):
        compare_directories(tmp_path, tmp_path, [], "installed", "installed")
