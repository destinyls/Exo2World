"""Fresh campaign plans are configuration-driven and never require temp scripts."""

import json
from pathlib import Path

import pytest

from tasks.detection_3d.campaign import Campaign, write
from tasks.detection_3d.campaign_config import SCHEMA


@pytest.fixture
def config(tmp_path):
    return dict(schema=SCHEMA, root=str(tmp_path / "new"), qualification_root=str(tmp_path / "qual"),
                model_order=["bevdepth", "bevformer", "polarformer", "streampetr", "bevdet4d"],
                enabled_arms=["gt_virtual"], seed=0, workers=2,
                nodes=dict(gt_virtual=dict(ip="worker-a", hostname="worker-a", output_root=str(tmp_path / "runs"))),
                model_budgets={m: 100000 for m in ("bevdepth", "bevformer", "polarformer", "streampetr", "bevdet4d")},
                infos=str(tmp_path / "inputs/infos"), pretrained=str(tmp_path / "weights/r50.pth"),
                qualifications={m: str(tmp_path / "qual" / m) for m in
                                ("bevdepth", "bevformer", "polarformer", "streampetr", "bevdet4d")},
                image="qualified-image", container_suffix="independent-v2", read_only_mounts=[],
                sampling_policy="dataset_proportional", image_input="original", retention="keep_all")


def load(tmp_path, config):
    path = tmp_path / "config.json"
    write(path, config)
    return Campaign(path)


def test_five_mixed_only_plans_do_not_create_or_contact_anything(tmp_path, config, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("A plan must not run a process")
    monkeypatch.setattr("tasks.detection_3d.campaign.subprocess.run", forbidden)
    monkeypatch.setattr("tasks.detection_3d.campaign.subprocess.Popen", forbidden)
    c = load(tmp_path, config)
    plan = c.plan()
    assert len(plan["runs"]) == 5 and plan["arms"] == ["gt_virtual"]
    assert not c.root.exists()
    for run in plan["runs"]:
        cmd = run["command"]
        assert cmd[cmd.index("--sampling-policy") + 1] == "dataset_proportional"
        assert cmd[cmd.index("--image-input") + 1] == "original"
        assert cmd[cmd.index("--budget") + 1] == "100000"
        assert "--resume" not in cmd and "--smoke" not in cmd
        assert "temp/" not in json.dumps(cmd)
        assert run["validation_interval"] == 2000
        assert len(run["selection_candidates"]) == 45
    with pytest.raises(RuntimeError, match="not enabled"):
        c.command("bevdepth", "gt_only")
    with pytest.raises(RuntimeError, match="not enabled"):
        c.remote("gt_only", "spawn")


def test_paired_balanced_200k_and_retention_preserve_results(tmp_path, config):
    config["enabled_arms"] = ["gt_only", "gt_virtual"]
    config["nodes"]["gt_only"] = dict(ip="worker-b", hostname="worker-b", output_root=str(tmp_path / "gt"))
    config["sampling_policy"] = "balanced"
    config["model_budgets"] = dict.fromkeys(config["model_order"], 200000)
    c = load(tmp_path, config)
    assert len(c.plan()["runs"]) == 10
    assert len(c.candidates("bevdepth")) == 95
    p = c.output("bevdepth", "gt_only") / "checkpoint_002000/full_state.pth"
    p.parent.mkdir(parents=True)
    p.write_bytes(b"preserved")
    result = c.retain_results("bevdepth", "gt_only", {})
    assert result["removed_checkpoint_count"] == 0 and p.read_bytes() == b"preserved"


@pytest.mark.parametrize("change", ["typo", "budget", "arms", "nodes", "sampling", "geometry", "retention", "source_output", "old_continuation"])
def test_invalid_configuration_fails_before_launch(tmp_path, config, change):
    if change == "typo":
        config["sampling_polciy"] = "balanced"
    elif change == "budget":
        config["model_budgets"]["bevdepth"] = 10000
    elif change == "arms":
        config["enabled_arms"] = []
    elif change == "nodes":
        config["nodes"]["gt_only"] = config["nodes"]["gt_virtual"]
    elif change == "sampling":
        config["sampling_policy"] = "random"
    elif change == "geometry":
        config["image_input"] = "1080p"
    elif change == "retention":
        config["retention"] = "delete_all"
    elif change == "source_output":
        config["nodes"]["gt_virtual"]["output_root"] = config["infos"]
    else:
        config["continuations"] = {"bevdepth": "old-checkpoint"}
    with pytest.raises(ValueError):
        load(tmp_path, config)


def test_single_arm_resource_reservation_not_double_counted(tmp_path, config, monkeypatch):
    c = load(tmp_path, config)
    output = Path(config["nodes"]["gt_virtual"]["output_root"])
    output.mkdir()
    copies = []
    monkeypatch.setattr(c, "storage_needed", lambda model, count: copies.append(count) or 0)
    c.check_storage("bevdepth", "gt_virtual")
    assert copies == [1]


def test_single_arm_coordinator_never_launches_disabled_arm(tmp_path, config, monkeypatch):
    c = load(tmp_path, config)
    (c.root / "control").mkdir(parents=True)
    calls = []
    monkeypatch.setattr(c, "qualification_check", lambda m: None)
    def remote(arm, mode, *args):
        calls.append((arm, mode))
        model = args[-1]
        if mode == "spawn":
            write(c.root / f"control/{model}_{arm}.ready.json", {})
            write(c.root / f"control/{model}_{arm}.done.json", {})
            write(c.root / f"logs/{model}_{arm}.exit.json", dict(returncode=0))
    monkeypatch.setattr(c, "remote", remote)
    c.coordinate()
    assert len(calls) == 10 and all(a == "gt_virtual" for a, _ in calls)
    assert json.loads((c.root / "campaign_status.json").read_text())["stage"] == "complete"
    assert not json.loads((c.root / "control/bevdepth.release.json").read_text())["paired"]
