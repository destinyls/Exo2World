import copy
import json

import numpy as np
import pytest
import torch

from tasks.detection_3d.common.sampling import CycleSampler
from tasks.occupancy_prediction.common.formal import (
    atomic_json,
    check_full_state,
    learning_rates,
    load_initialization,
    merge_evaluation,
    optimizer_groups,
    runtime_script,
    select_best,
    training_loss,
    validate_config,
)
from tasks.occupancy_prediction.common.metrics import OccupancyMetrics
from tasks.occupancy_prediction.tools.train import Scheduler
from tasks.occupancy_prediction.tools.train_campaign import check_qualification, rendezvous_port, verify_package


@pytest.fixture
def config(tmp_path):
    return dict(model="tpvformer", arm="gt_virtual", seed=0, world_size=8, batch_per_rank=1,
                total_steps=100000, val_interval=2000, sampling="balanced", pretrained="/weights.pth",
                pretrained_sha256="a" * 64, infos="/infos", upstream="/upstream", output=str(tmp_path),
                campaign_root="/campaign", lr=2e-4, backbone_lr_mult=.1, weight_decay=.01,
                warmup_steps=500, warmup_lr=1e-5, min_lr=1e-6, clip_norm=35)


def test_config_budget_and_sampling(config):
    validate_config(config)
    for family in ("surroundocc", "stcocc", "fbocc", "gaussianformer", "sparseocc", "panoocc", "opus"):
        validate_config(dict(config, model=family))
    validate_config(dict(config, model="cotr", backbone_lr_mult=1))
    validate_config(dict(config, model="occformer", backbone_lr_mult=1))
    validate_config(dict(config, model="panoocc", prepared_inputs=True))
    for settings in (dict(model="cotr"), dict(model="opus", prepared_inputs=True),
                     dict(model="cotr", backbone_lr_mult=1, prepared_inputs=True), dict(prepared_inputs=True),
                     dict(prepared_inputs="yes"), dict(model="occformer")):
        with pytest.raises(ValueError):
            validate_config(dict(config, **settings))
    for key, value in (("sampling", "dataset_proportional"), ("total_steps", 4), ("world_size", 1),
                       ("batch_per_rank", 2), ("val_interval", 100000), ("pretrained_sha256", "")):
        with pytest.raises(ValueError):
            validate_config(dict(config, **{key: value}))
    with pytest.raises(ValueError):
        validate_config(dict(config, model="unknown"))


@pytest.mark.parametrize("family,prefix", [("gaussianformer", "img_backbone."), ("sparseocc", "backbone."),
                                         ("opus", "backbone.")])
def test_sparse_and_gaussian_initializers(tmp_path, family, prefix):
    model = torch.nn.Module()
    model.img_backbone = torch.nn.Linear(2, 3)
    model.img_neck = torch.nn.Linear(3, 4)
    neck = model.img_neck.weight.detach().clone()
    state = {"module." + prefix + "weight": torch.ones(3, 2),
             "module." + prefix + "bias": torch.ones(3), "module.img_neck.weight": torch.ones(9, 3)}
    path = tmp_path / "initializer.pth"
    torch.save(dict(state_dict=state), path)
    assert load_initialization(model, path, family)["loaded_keys"] == 2
    assert torch.equal(model.img_neck.weight, neck)
    state.pop("module." + prefix + "bias")
    torch.save(dict(state_dict=state), path)
    with pytest.raises(ValueError, match="Incomplete"):
        load_initialization(model, path, family)
    state["module." + prefix + "bias"] = torch.ones(4)
    torch.save(dict(state_dict=state), path)
    with pytest.raises(ValueError, match="shape mismatch"):
        load_initialization(model, path, family)


@pytest.mark.parametrize("family", ["sparseocc", "opus"])
def test_sparse_offset_group_and_family_runtime(family):
    model = torch.nn.Module()
    model.img_backbone = torch.nn.Linear(2, 3)
    model.sampling_offset = torch.nn.Linear(3, 4)
    model.head = torch.nn.Linear(4, 1)
    model.head.bias.requires_grad_(False)
    sparse = optimizer_groups(model, family)
    assert {id(p) for p in sparse[0]["params"]} == {
        id(p) for p in list(model.img_backbone.parameters()) + list(model.sampling_offset.parameters())}
    assert [id(p) for p in sparse[1]["params"]] == [id(model.head.weight)]
    ordinary = optimizer_groups(model, "gaussianformer")
    assert {id(p) for p in ordinary[0]["params"]} == {id(p) for p in model.img_backbone.parameters()}
    assert runtime_script("gaussianformer") == "gaussian_runtime.sh"
    assert runtime_script("sparseocc") == runtime_script("fbocc") == "runtime.sh"


@pytest.mark.parametrize("prefix", ["", "forward_projection."])
def test_cotr_stereo_initializer(tmp_path, prefix, config):
    def build(bins, channels):
        model = torch.nn.Module()
        model.img_backbone = torch.nn.Linear(2, 3)
        model.img_neck = torch.nn.Linear(3, 2)
        model.img_view_transformer = torch.nn.Module()
        depth = model.img_view_transformer.depth_net = torch.nn.Module()
        depth.context_conv = torch.nn.Conv2d(256, channels, 1)
        depth.depth_conv = torch.nn.Sequential(*[torch.nn.Identity() for _ in range(4)],
                                              torch.nn.Conv2d(2, bins, 1))
        model.head = torch.nn.Linear(2, 3)
        return model
    original, model = build(59, 80), build(88, 32)
    head = model.head.weight.detach().clone()
    changed = model.img_view_transformer.depth_net.depth_conv[4].weight.detach().clone()
    context = model.img_view_transformer.depth_net.context_conv.weight.detach().clone()
    state = {prefix + k: v for k, v in original.state_dict().items()}
    path = tmp_path / "stereo.pth"
    torch.save(dict(state_dict=state), path)
    report = load_initialization(model, path, "cotr")
    assert report["depth_bins"] == dict(source=59, target=88)
    assert len(report["seed_initialized_depth_keys"]) == 2
    assert len(report["seed_initialized_context_keys"]) == 2
    assert torch.equal(model.head.weight, head)
    assert torch.equal(model.img_view_transformer.depth_net.depth_conv[4].weight, changed)
    assert torch.equal(model.img_view_transformer.depth_net.context_conv.weight, context)
    assert torch.equal(model.img_backbone.weight, original.img_backbone.weight)
    optimizer = torch.optim.AdamW(optimizer_groups(model, "cotr"))
    scheduler = Scheduler(optimizer, dict(config, model="cotr", backbone_lr_mult=1))
    scheduler.set_position(1000)
    assert optimizer.param_groups[0]["lr"] == optimizer.param_groups[1]["lr"]
    state[prefix + "img_view_transformer.depth_net.context_conv.weight"] = torch.ones(3, 2, 1, 1)
    torch.save(state, path)
    with pytest.raises(ValueError, match="Incomplete COTR"):
        load_initialization(model, path, "cotr")
    state.pop(prefix + "img_neck.bias")
    torch.save(state, path)
    with pytest.raises(ValueError, match="Incomplete COTR"):
        load_initialization(model, path, "cotr")


@pytest.mark.parametrize("family,prefix", [("occformer", ""), ("panoocc", "img_backbone.")])
def test_new_formal_backbone_initializers(tmp_path, family, prefix):
    model = torch.nn.Module()
    model.img_backbone = torch.nn.Linear(2, 3)
    model.head = torch.nn.Linear(3, 2)
    head = model.head.weight.detach().clone()
    state = {prefix + "weight": torch.ones(3, 2), prefix + "bias": torch.ones(3),
             "head.weight": torch.zeros(2, 3)}
    path = tmp_path / "weights.pth"
    torch.save(dict(state_dict=state), path)
    assert load_initialization(model, path, family)["loaded_keys"] == 2
    assert torch.equal(model.head.weight, head)
    state.pop(prefix + "bias")
    torch.save(state, path)
    with pytest.raises(ValueError, match="Incomplete"):
        load_initialization(model, path, family)


def test_occformer_decay_and_list_losses(config):
    model = torch.nn.Module()
    model.img_backbone = torch.nn.Linear(2, 3)
    model.norm = torch.nn.LayerNorm(3)
    model.query_embed = torch.nn.Embedding(4, 3)
    groups = optimizer_groups(model, "occformer")
    assert {id(p) for p in groups[1]["params"]} == {
        id(p) for p in list(model.norm.parameters()) + list(model.query_embed.parameters())}
    optimizer = torch.optim.AdamW(groups, lr=1e-4, weight_decay=.01)
    scheduler = Scheduler(optimizer, dict(config, model="occformer", lr=1e-4, backbone_lr_mult=1))
    scheduler.set_position(500)
    assert optimizer.param_groups[0]["lr"] == optimizer.param_groups[1]["lr"]
    assert optimizer.param_groups[0]["weight_decay"] == .01
    assert optimizer.param_groups[1]["weight_decay"] == 0
    x = torch.tensor([1., 3.], requires_grad=True)
    loss = training_loss(dict(loss_a=x, loss_aux=[x * 2, x * 3], accuracy=x * 100))
    assert loss.item() == 12
    loss.backward()
    assert torch.equal(x.grad, torch.tensor([3., 3.]))
    for values in ({}, {"loss": []}, {"loss": 1.}):
        with pytest.raises((ValueError, TypeError)):
            training_loss(values)


def test_rendezvous_avoids_ephemeral_pool_and_occupied_port(monkeypatch):
    import socket
    with socket.socket() as occupied:
        occupied.bind(("127.0.0.1", 0))
        port = occupied.getsockname()[1]
        choices = iter((port - 20000, 9999))
        monkeypatch.setattr("tasks.occupancy_prediction.tools.train_campaign.secrets.randbelow", lambda n: next(choices))
        assert rendezvous_port() == 29999


def test_schedule_budget_and_restore(config):
    assert learning_rates(config, 0) == [1e-5, 1e-5]
    assert learning_rates(config, 100000) == [1e-6, 1e-6]
    assert all(a < b for a, b in zip(learning_rates(config, 400), learning_rates(config, 499)))
    params = [torch.nn.Parameter(torch.ones(1)), torch.nn.Parameter(torch.ones(1))]
    optimizer = torch.optim.AdamW([{"params": params[:1]}, {"params": params[1:]}])
    scheduler = Scheduler(optimizer, config)
    scheduler.set_position(2345)
    state = copy.deepcopy(scheduler.state_dict())
    scheduler.set_position(0)
    scheduler.load_state_dict(state)
    assert scheduler.state_dict() == state
    assert [p["lr"] for p in optimizer.param_groups] == state["rates"]
    with pytest.raises(ValueError):
        scheduler.load_state_dict(dict(state, total_steps=4000))


def test_sampling_is_balanced_and_resume_consumed_only():
    sampler = CycleSampler({"gt": 10368, "virtual": 43011}, 0, 8, 1, True, "balanced")
    for step in (0, 1, 1999, 2000, 99999):
        domains = [sampler.sample(step, r)[0] for r in range(8)]
        assert domains.count("gt") == domains.count("virtual") == 4
    expected = [sampler.sample(2000, r) for r in range(8)]
    for step in range(2000, 2005):
        sampler.sample(step, 0)
    replay = CycleSampler(sampler.sizes, 0, 8, 1, True, "balanced")
    assert [replay.sample(2000, r) for r in range(8)] == expected


def shards():
    result = []
    for rank in range(8):
        metric = OccupancyMetrics([f"id{rank}"])
        labels = np.ones((1, 1, 1), dtype=np.int64)
        metric.update(f"id{rank}", labels, labels)
        result.append(dict(metric.result(), rank=rank, world_size=8, indices=[rank]))
    return result


def test_full_evaluation_merge():
    result = merge_evaluation([f"id{i}" for i in range(8)], shards())
    assert result["samples"] == 8 and result["semantic_miou"] == 1


@pytest.mark.parametrize("change", ["duplicate", "index", "matrix", "missing"])
def test_evaluation_rejects_bad_coverage(change):
    values = shards()
    if change == "duplicate":
        values[1]["frame_ids"] = values[0]["frame_ids"]
    elif change == "index":
        values[0]["indices"] = [1]
    elif change == "matrix":
        values[0]["valid_voxels"] += 1
    else:
        values.pop()
    with pytest.raises(ValueError):
        merge_evaluation([f"id{i}" for i in range(8)], values)


def test_selection_uses_validation_and_earliest_tie():
    row = dict(status="complete", samples=1620, world_size=8, semantic_miou=.2,
               missing_classes=[], confusion_matrix=[[1, 0], [0, 1]])
    values = [dict(row, step=s) for s in (4000, 2000)]
    assert select_best(values)["step"] == 2000
    values[0]["semantic_miou"] = .21
    assert select_best(values)["step"] == 4000
    values[1]["confusion_matrix"] = [[1, 0], [0, 2]]
    with pytest.raises(ValueError):
        select_best(values)


def test_pretrained_requires_complete_tower(tmp_path):
    model = torch.nn.Module()
    model.img_backbone = torch.nn.Linear(2, 3)
    model.img_neck = torch.nn.Linear(3, 2)
    model.head = torch.nn.Linear(2, 1)
    head = model.head.weight.detach().clone()
    state = {k: torch.ones_like(v) for k, v in model.state_dict().items() if k.startswith("img_")}
    path = tmp_path / "init.pth"
    torch.save({"state_dict": {"module." + k: v for k, v in state.items()}}, path)
    assert load_initialization(model, path)["loaded_keys"] == 4
    assert torch.equal(model.head.weight, head)
    state.pop("img_neck.bias")
    torch.save(state, path)
    with pytest.raises(ValueError):
        load_initialization(model, path)


def test_checkpoint_and_source_guards(tmp_path):
    manifest = dict(status="complete", world_size=8, contract_sha256="abc", ranks=[])
    for rank in range(8):
        (tmp_path / f"rank_{rank}.pth").write_bytes(b"state")
        manifest["ranks"].append(dict(rank=rank, bytes=5))
    check_full_state(manifest, "abc", tmp_path)
    (tmp_path / "rank_7.pth").write_bytes(b"")
    with pytest.raises(ValueError):
        check_full_state(manifest, "abc", tmp_path)
    atomic_json(tmp_path / "source_manifest.json", dict(files={"rank_0.pth": "bad"}))
    with pytest.raises(ValueError):
        verify_package(tmp_path)


def test_surround_initializes_backbone_but_not_different_fpn(tmp_path):
    model = torch.nn.Module()
    model.img_backbone = torch.nn.Linear(2, 3)
    model.img_neck = torch.nn.Linear(3, 8)
    neck = model.img_neck.weight.detach().clone()
    state = {"img_backbone.weight": torch.ones(3, 2), "img_backbone.bias": torch.ones(3),
             "img_neck.weight": torch.ones(2, 3), "img_neck.bias": torch.ones(2)}
    path = tmp_path / "init.pth"
    torch.save(state, path)
    assert load_initialization(model, path, "surroundocc")["loaded_keys"] == 2
    assert torch.equal(model.img_neck.weight, neck)
    with pytest.raises(ValueError):
        load_initialization(model, path, "tpvformer")


def test_fbocc_requires_image_depth_and_preserves_task_head(tmp_path):
    model = torch.nn.Module()
    for name in ("img_backbone", "img_neck", "depth_net", "occupancy_head"):
        setattr(model, name, torch.nn.Linear(2, 3))
    model.inactive = torch.nn.Module()
    model.inactive.use_cams_embeds = False
    model.inactive.cams_embeds = torch.nn.Parameter(torch.full((4, 2), float("nan")))
    original = model.occupancy_head.weight.detach().clone()
    state = {"module." + k: torch.ones_like(v) for k, v in model.state_dict().items()
             if k.startswith(("img_backbone.", "img_neck.", "depth_net.", "occupancy_head."))}
    path = tmp_path / "depth.pth"
    torch.save(dict(state_dict=state), path)
    rng = torch.get_rng_state().clone()
    result = load_initialization(model, path, "fbocc")
    assert result["loaded_keys"] == 6
    assert result["inactive_camera_embeddings"] == ["inactive.cams_embeds"]
    assert torch.equal(model.occupancy_head.weight, original)
    assert torch.equal(model.inactive.cams_embeds, torch.zeros(4, 2))
    assert torch.equal(torch.get_rng_state(), rng)
    state["module.depth_net.weight"] = torch.ones(4, 2)
    torch.save(dict(state_dict=state), path)
    with pytest.raises(ValueError, match="shape mismatch"):
        load_initialization(model, path, "fbocc")
    state.pop("module.depth_net.weight")
    torch.save(dict(state_dict=state), path)
    with pytest.raises(ValueError, match="Incomplete FB-OCC"):
        load_initialization(model, path, "fbocc")


def test_stc_requires_complete_forward_projection(tmp_path):
    model = torch.nn.Module()
    model.forward_projection = torch.nn.Module()
    for name in ("img_backbone", "img_neck", "img_view_transformer"):
        setattr(model.forward_projection, name, torch.nn.Linear(2, 3))
    model.forward_projection.new_occ_layer = torch.nn.Linear(3, 4)
    model.head = torch.nn.Linear(3, 2)
    head = model.head.weight.detach().clone()
    path = tmp_path / "stereo.pth"
    state = {k: torch.ones_like(v) for k, v in model.state_dict().items()
             if k.startswith("forward_projection.") and "new_occ_layer" not in k}
    torch.save(dict(state_dict=state), path)
    assert load_initialization(model, path, "stcocc")["loaded_keys"] == 6
    assert torch.equal(model.head.weight, head)
    state.pop("forward_projection.img_view_transformer.bias")
    torch.save(state, path)
    with pytest.raises(ValueError):
        load_initialization(model, path, "stcocc")


def test_qualification_guard(tmp_path):
    def ranks(start, end):
        return [dict(rank=r, start=start, end=end, initial_model_sha256="same",
                     contract_sha256="same-contract",
                     restore=dict(exact_all_state=True, independent_process=True),
                     evaluation_preserves_state=True) for r in range(8)]
    atomic_json(tmp_path / "fresh_receipt.json", dict(status="complete", ranks=ranks(0, 2)))
    atomic_json(tmp_path / "resume_receipt.json", dict(status="complete", ranks=ranks(2, 4)))
    atomic_json(tmp_path / "validation/step_000004/metrics.json", dict(samples=16, world_size=8))
    assert check_qualification(tmp_path)["full_state_restore"]
    record = json.loads((tmp_path / "resume_receipt.json").read_text())
    record["ranks"][7]["restore"]["exact_all_state"] = False
    atomic_json(tmp_path / "resume_receipt.json", record)
    with pytest.raises(ValueError):
        check_qualification(tmp_path)


def test_stc_depth_bin_allowlist():
    from tasks.occupancy_prediction.common.formal import stc_depth_bin_mismatch
    p = "forward_projection.img_view_transformer.depth_net."
    cases = [("cost_volumn_net.0.weight", (59, 59, 3, 3), (88, 88, 3, 3)),
             ("cost_volumn_net.1.running_mean", (59,), (88,)),
             ("depth_conv.0.conv1.weight", (256, 315, 3, 3), (256, 344, 3, 3)),
             ("depth_conv.0.downsample.weight", (256, 315, 1, 1), (256, 344, 1, 1)),
             ("depth_conv.4.weight", (59, 256, 1, 1), (88, 256, 1, 1)),
             ("depth_conv.4.bias", (59,), (88,))]
    for name, before, after in cases:
        assert stc_depth_bin_mismatch(p + name, before, after, 59, 88)
    assert not stc_depth_bin_mismatch(p + "depth_conv.0.conv1.weight", (256, 315, 3, 3), (128, 344, 3, 3), 59, 88)
    assert not stc_depth_bin_mismatch(p + "context_conv.weight", (59, 256, 1, 1), (88, 256, 1, 1), 59, 88)


def test_stc_bin_layers_retain_seed_initialization(tmp_path):
    def build(bins):
        model = torch.nn.Module()
        model.forward_projection = torch.nn.Module()
        forward = model.forward_projection
        forward.img_backbone = torch.nn.Linear(2, 3)
        forward.img_neck = torch.nn.Linear(3, 2)
        forward.img_view_transformer = torch.nn.Module()
        depth = forward.img_view_transformer.depth_net = torch.nn.Module()
        depth.context_conv = torch.nn.Conv2d(2, 2, 1)
        depth.cost_volumn_net = torch.nn.Sequential(torch.nn.Conv2d(bins, bins, 3), torch.nn.BatchNorm2d(bins))
        depth.depth_conv = torch.nn.Sequential(*[torch.nn.Identity() for _ in range(4)], torch.nn.Conv2d(2, bins, 1))
        return model
    original, model = build(59), build(88)
    path = tmp_path / "stereo.pth"
    torch.save(original.state_dict(), path)
    key = "forward_projection.img_view_transformer.depth_net.depth_conv.4.weight"
    before = model.state_dict()[key].clone()
    report = load_initialization(model, path, "stcocc")
    assert report["depth_bins"] == {"source": 59, "target": 88}
    assert key in report["seed_initialized_depth_keys"]
    assert torch.equal(model.state_dict()[key], before)
    assert torch.equal(model.forward_projection.img_backbone.weight, original.forward_projection.img_backbone.weight)
    state = original.state_dict()
    state.pop(key)
    torch.save(state, path)
    with pytest.raises(ValueError, match="Incomplete STCOcc"):
        load_initialization(model, path, "stcocc")
