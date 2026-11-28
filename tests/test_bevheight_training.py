import copy
from types import SimpleNamespace

import pytest
import torch

from tasks.detection_3d.bevheight_plus.training import (
    HeightTraining,
    checkpoint_weights,
    lr_factor,
    qualification_comparison,
    qualification_covers_arm,
    recipe,
    validate_parent,
)
from tasks.detection_3d.common.experiment import candidate_steps


def fixture(stage="depth"):
    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.BatchNorm1d(2))
    model.detector = SimpleNamespace(with_prev=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.)
    config = recipe("bevheight_plus", stage, 50000)
    return model, optimizer, HeightTraining(model, optimizer, config)


def test_recipe_budget_and_schedule():
    config = recipe("bevheight_plus", "depth", 50000)
    assert config["base_lr"] == 5e-5
    assert lr_factor(0, config) == .001
    assert lr_factor(500, config) > .99
    assert lr_factor(49999, config) == pytest.approx(.001, abs=1e-8)
    assert len(candidate_steps(50000)) == 20
    with pytest.raises(ValueError):
        recipe("bevheight_plus", "depth", 100000)
    with pytest.raises(ValueError):
        lr_factor(50000, config)
    assert recipe("bevheight", "fusion", 100000)["ema"] is False


def test_qualification_must_cover_requested_arm():
    mixed = {"mixed_validation": True}
    gt = {"mixed_validation": False, "arm": "gt_only"}
    assert qualification_covers_arm(mixed, "gt_only")
    assert qualification_covers_arm(mixed, "gt_virtual")
    assert qualification_covers_arm(gt, "gt_only")
    assert not qualification_covers_arm(gt, "gt_virtual")
    assert not qualification_covers_arm({"mixed_validation": False}, "gt_only")


def test_temporal_boundary_and_ema_does_not_touch_live_weights():
    model, _, control = fixture()
    control.before_update(9999)
    assert model.detector.with_prev is False
    control.before_update(10000)
    assert model.detector.with_prev is True
    saved = {k: v.clone() for k, v in model.state_dict().items()}
    with torch.no_grad():
        model[0].weight.add_(1)
    raw = model[0].weight.clone()
    control.after_update(1)
    assert torch.equal(model[0].weight, raw)
    assert not torch.equal(control.ema["0.weight"], raw)
    assert not torch.equal(control.ema["0.weight"], saved["0.weight"])
    with control.evaluation():
        assert torch.equal(model[0].weight, control.ema["0.weight"])
    assert torch.equal(model[0].weight, raw)
    with pytest.raises(ValueError):
        control.after_update(3)


def test_rank_local_ema_restore_and_evaluation_exception():
    model, _, control = fixture()
    control.after_update(1)
    global_state = copy.deepcopy(control.state_dict())
    rank_buffers = control.rank_state()
    rank_buffers["1.running_mean"].fill_(7)
    control.load_state_dict(global_state, rank_buffers, 1)
    assert control.ema["1.running_mean"].tolist() == [7., 7.]
    assert control.updates == 1
    raw = {k: v.clone() for k, v in model.state_dict().items()}
    with pytest.raises(RuntimeError), control.evaluation():
        raise RuntimeError("evaluation failed")
    assert all(torch.equal(raw[k], v) for k, v in model.state_dict().items())
    with pytest.raises(ValueError):
        control.load_state_dict(global_state, {}, 1)


def test_depth_parent_cannot_be_smoke_or_wrong_recipe():
    _, _, control = fixture()
    common = dict(model="bevheight_plus", mixed=True, seed=0, world_size=8,
                  infos_sha256="data", pretrained_sha256="weights", image_geometry="original", code_sha256={"a": "b"})
    parent_protocol = dict(common, height_stage="depth", qualification=False,
                           height_training=recipe("bevheight_plus", "depth", 50000))
    state = dict(protocol=parent_protocol, step=50000,
                 height_training=dict(updates=50000, ema=control.ema))
    validate_parent(state, common, smoke=False)
    assert checkpoint_weights(state) is control.ema
    for key, value in [("qualification", True), ("height_stage", "fusion"), ("infos_sha256", "other")]:
        bad = copy.deepcopy(state)
        bad["protocol"][key] = value
        with pytest.raises(ValueError):
            validate_parent(bad, common, smoke=False)
    state["step"] = 4
    with pytest.raises(ValueError):
        validate_parent(state, common, smoke=False)
    assert qualification_comparison(dict(common, height_parent_sha256="actual")) == {k: v for k, v in common.items() if k != "mixed"}


def test_single_frame_recipe_has_no_ema_or_temporal_mutation():
    model = torch.nn.Linear(2, 2)
    control = HeightTraining(model, torch.optim.AdamW(model.parameters()), recipe("bevheight", "fusion", 100000))
    control.after_update(1)
    control.load_state_dict(control.state_dict(), {}, 1)
    assert control.ema is None


def selected_parent_fixture():
    common = dict(model="bevheight_plus", mixed=True, seed=0, world_size=8,
                  infos_sha256="data", pretrained_sha256="weights", image_geometry="original")
    old_code = {"common/benchmark.py": "old", "bevheight_plus/model.py": "unchanged"}
    new_code = dict(old_code, **{"common/benchmark.py": "new"})
    point = dict(step=12000, mAP_10class=.2, samples=1620, world_size=8, checkpoint_sha256="parent")
    selection = dict(policy="best_completed_validation_ema_v1", test_used_for_selection=False,
                     selected=point, validation_candidates=[point],
                     source_changes={"common/benchmark.py": dict(before="old", after="new")})
    parent = dict(common, code_sha256=old_code, height_stage="depth", qualification=False,
                  height_training=recipe("bevheight_plus", "depth", 50000))
    state = dict(protocol=parent, step=12000, height_training=dict(updates=12000, ema={"weight": torch.ones(1)}))
    child = dict(common, code_sha256=new_code, height_stage="fusion", height_parent_sha256="parent",
                 height_parent_selection=selection)
    return state, child


def test_best_validation_parent_for_qualification_and_formal():
    state, child = selected_parent_fixture()
    validate_parent(state, child, smoke=True)
    validate_parent(state, child, smoke=False)
    assert "height_parent_selection" in qualification_comparison(child)


@pytest.mark.parametrize("case", ["hash", "test", "smoke", "source", "nonbest", "partial", "nan", "arm", "ema"])
def test_best_validation_parent_rejects_invalid_transfer(case):
    state, child = selected_parent_fixture()
    selection = child["height_parent_selection"]
    if case == "hash":
        child["height_parent_sha256"] = "other"
    elif case == "test":
        selection["test_used_for_selection"] = True
    elif case == "smoke":
        state["protocol"]["qualification"] = True
    elif case == "source":
        child["code_sha256"]["bevheight_plus/model.py"] = "changed"
    elif case == "nonbest":
        selection["validation_candidates"].append(dict(selection["selected"], step=14000, mAP_10class=.3))
    elif case == "partial":
        selection["selected"]["samples"] = 16
    elif case == "nan":
        selection["selected"]["mAP_10class"] = float("nan")
    elif case == "arm":
        child["mixed"] = False
    elif case == "ema":
        state["height_training"]["updates"] = 1
    with pytest.raises(ValueError):
        validate_parent(state, child, smoke=False)


def test_native_task_heads_initialize_once():
    from tasks.detection_3d.bevheight_plus.runtime import initialize_task_heads

    class Head:
        def __init__(self, initialized=False):
            self._is_init = initialized
            self.calls = 0

        def init_weights(self):
            self.calls += 1
            self._is_init = True

    heads = [Head(), Head(True)]
    detector = SimpleNamespace(pts_bbox_head=SimpleNamespace(task_heads=heads))
    initialize_task_heads(detector)
    initialize_task_heads(detector)
    assert [head.calls for head in heads] == [1, 0]

