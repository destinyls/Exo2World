import gzip
import json
from pathlib import Path

import pytest

from tasks.detection_3d.campaign import ARMS, CANDIDATES, MODELS, Campaign, write


@pytest.fixture
def campaign(tmp_path):
    nodes = {arm: dict(ip=f"10.0.0.{i + 1}", hostname=f"node{i}", output_root=str(tmp_path / arm))
             for i, arm in enumerate(ARMS)}
    config = dict(root=str(tmp_path), qualification_root=str(tmp_path / "qual"), model_order=list(MODELS),
                  seed=0, workers=2, nodes=nodes, infos="/readonly/infos", pretrained="/readonly/resnet.pth",
                  qualifications={model: str(tmp_path / "qual" / model) for model in MODELS},
                  image="sha256:frozen", read_only_mounts=[("/readonly", "/readonly")])
    write(tmp_path / "config.json", config)
    (tmp_path / "control").mkdir()
    (tmp_path / "logs").mkdir()
    return Campaign(tmp_path / "config.json")


def test_five_paired_fresh_200k_commands(campaign):
    assert len(CANDIDATES) == 95
    for model in MODELS:
        for arm in ARMS:
            command = campaign.command(model, arm)
            assert "--nproc_per_node=8" in command
            assert command[command.index("--arm") + 1] == arm
            assert command[command.index("--qualification") + 1] == str(campaign.qualification(model))
            assert "--resume" not in command and "--smoke" not in command
            assert str(campaign.output(model, arm)) in command


@pytest.mark.parametrize("policy", [None, "balanced", "dataset_proportional", "invalid"])
def test_versioned_campaign_defaults_to_balanced_without_overriding_explicit_policy(campaign, policy):
    from tasks.detection_3d.common.source_identity import MODELS as supported_models

    config = dict(campaign.config, schema="detection-campaign-v2", enabled_arms=list(ARMS),
                  model_order=list(supported_models),
                  model_budgets={name: 100000 for name in supported_models},
                  qualifications={name: str(campaign.root / "qual" / name) for name in supported_models},
                  container_suffix="sampling-default", image_input="original")
    if policy is not None:
        config["sampling_policy"] = policy
    write(campaign.config_path, config)
    if policy == "invalid":
        with pytest.raises(ValueError, match="Invalid sampling policy"):
            Campaign(campaign.config_path)
        return
    configured = Campaign(campaign.config_path)
    for model in supported_models:
        for arm in ARMS:
            command = configured.command(model, arm)
            assert command[command.index("--sampling-policy") + 1] == (policy or "balanced")
    assert read_json(campaign.config_path) == config


def test_occupied_node_does_not_launch(campaign, monkeypatch):
    monkeypatch.setattr("tasks.detection_3d.campaign.socket.gethostname", lambda: "node0")
    monkeypatch.setattr("tasks.detection_3d.campaign.subprocess.check_output", lambda *a, **k: "PID 42")
    with pytest.raises(RuntimeError, match="occupied"):
        campaign.free_devices("gt_only")


def test_exclusive_claim_prevents_duplicate_launch(campaign):
    write(campaign.root / "control/coordinator.launch.json", dict(state="claimed"))
    with pytest.raises(FileExistsError):
        campaign.detach("coordinator")


def test_completion_requires_evaluation_not_only_training(campaign):
    run = campaign.output("polarformer", "gt_only")
    write(run / "status.json", dict(stage="training", step=200000))
    write(run / "checkpoint_200000/manifest.json", dict(status="complete", step=200000, world_size=8))
    with pytest.raises(RuntimeError, match="incomplete"):
        campaign.complete("polarformer", "gt_only")


def test_retention_preserves_best_final_and_lossless_predictions(campaign):
    run = campaign.output("polarformer", "gt_only")
    raw = json.dumps(dict(predictions={"frame": dict(boxes=[[1, 2, 3]], scores=[.9])})).encode()
    for step in range(2000, 200001, 2000):
        write(run / f"checkpoint_{step:06d}/manifest.json", dict(status="complete", step=step))
        (run / f"checkpoint_{step:06d}/full_state.pth").write_bytes(b"full-state")
    for step in CANDIDATES:
        for rank in range(8):
            path = run / f"val_{step:06d}/rank_{rank}.json"
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(raw)
        write(run / f"val_{step:06d}/detection_metrics.json", dict(mAP_10class=.1))
    record = campaign.retain_results("polarformer", "gt_only", dict(selection=dict(step=12000)))
    assert record["kept_full_state_steps"] == [12000, 200000]
    assert record["removed_checkpoint_count"] == 98
    assert (run / "checkpoint_012000/full_state.pth").read_bytes() == b"full-state"
    assert (run / "checkpoint_200000/full_state.pth").read_bytes() == b"full-state"
    assert not (run / "checkpoint_002000").exists()
    assert (run / "val_012000/rank_0.json").read_bytes() == raw
    assert gzip.decompress((run / "val_014000/rank_0.json.gz").read_bytes()) == raw
    assert read_json(run / "val_014000/detection_metrics.json") == dict(mAP_10class=.1)
    assert read_json(run / "retention.json")["status"] == "complete"


def read_json(path):
    return json.loads(Path(path).read_text())


def test_polarformer_continuation_keeps_other_budgets(campaign):
    campaign.config.update(model_budgets={"polarformer": 100000}, execution="legacy")
    continuation = campaign.root / "gt_only_transition.json"
    write(continuation, dict(output=str(campaign.output("polarformer", "gt_only")), arm="gt_only",
                            parent_checkpoint="/old/checkpoint_008000", schedule=dict(transition_step=8000)))
    campaign.config["continuations"] = {"polarformer": {"gt_only": str(continuation)}}
    cmd = campaign.command("polarformer", "gt_only")
    assert cmd[cmd.index("--budget") + 1] == "100000"
    assert cmd[cmd.index("--resume") + 1] == "/old/checkpoint_008000"
    assert cmd[cmd.index("--execution") + 1] == "legacy"
    assert "type=bind,src=/old,dst=/old,readonly" in campaign.docker_command("polarformer", "gt_only")
    assert len(campaign.candidates("polarformer")) == 45
    assert len(campaign.candidates("sparsebev")) == 95
    assert "--resume" not in campaign.command("sparsebev", "gt_only")
