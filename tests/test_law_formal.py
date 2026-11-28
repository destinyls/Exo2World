"""LAW-specific budget, paired startup gate and frozen sampling contracts."""
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "tasks/e2e/law/formal_protocol.py"
SPEC = importlib.util.spec_from_file_location("law_contract", PATH)
contract = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(contract)


def test_100k_cosine_and_fifty_candidate_selection():
    assert contract.STEPS == 100000
    assert contract.lr_factor(0) == pytest.approx(1 / 3)
    assert contract.lr_factor(100000) == pytest.approx(.001)
    candidates = [(step, 1.) for step in range(2000, 100001, 2000)]
    assert contract.select_checkpoint(candidates) == 2000
    candidates[7] = (16000, .5)
    assert contract.select_checkpoint(candidates) == 16000
    with pytest.raises(ValueError):
        contract.select_checkpoint(candidates[:-1])


def test_uniform_pool_and_segment_resume():
    pool = list(range(40))
    parts = [contract.sampled_indices(pool, 0, 10, rank) for rank in range(8)]
    draws = [parts[rank][step] for step in range(10) for rank in range(8)]
    assert sorted(draws[:40]) == pool
    assert sum(i >= 8 for i in draws) == 64
    for rank in range(8):
        assert parts[rank] == (contract.sampled_indices(pool, 0, 4, rank)
                               + contract.sampled_indices(pool, 4, 10, rank))


@pytest.fixture
def runner(monkeypatch):
    import tasks.e2e.common as common
    from tasks.e2e.common import image_protocol, protocol
    for name, module in {"e2e_common": common, "e2e_common.image_protocol": image_protocol,
                         "e2e_common.protocol": protocol, "formal_protocol": contract}.items():
        monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location("law_formal_test", PATH.with_name("formal.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_native_startup_gate_requires_full_validation_and_recovery(runner):
    ready = dict(status="passed", protocol_sha256="frozen", restored_ranks=8)
    with pytest.raises(ValueError):
        runner.check_startup_ready(ready, dict(image_qualification_at_startup=True), "frozen")
    ready.update(native_image_validation=True, validation_predictions=340, validation_eligible=220)
    runner.check_startup_ready(ready, dict(image_qualification_at_startup=True), "frozen")
    with pytest.raises(ValueError):
        runner.check_startup_ready(ready, dict(image_qualification_at_startup=True), "changed")


def test_missing_rank_state_cannot_resume(runner, tmp_path):
    files = {"model.pth": 1, **{f"rank_{i}.pth": 1 for i in range(8)}}
    for name in files:
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "manifest.json").write_text(json.dumps(dict(status="complete", step=2,
        protocol_sha256="frozen", arm="gt_only", scope="startup", world_size=8, files=files)))
    runner.check_bundle(tmp_path, "frozen", "gt_only", "startup")
    (tmp_path / "rank_7.pth").unlink()
    with pytest.raises(ValueError, match="Incomplete checkpoint"):
        runner.check_bundle(tmp_path, "frozen", "gt_only", "startup")


def test_collection_rejects_missing_or_duplicate_rows():
    parts = [[dict(index=0, token="a")], [dict(index=1, token="b")]]
    assert len(contract.collect_predictions(parts, ["a", "b"])) == 2
    with pytest.raises(ValueError):
        contract.collect_predictions(parts + [parts[0]], ["a", "b"])


def test_campaign_pair_order_and_failure_gate(runner, monkeypatch, tmp_path):
    monkeypatch.setattr(runner.fcntl, 'flock', lambda *args: None)
    monkeypatch.setattr(runner.subprocess, 'check_output',
                        lambda *a, **k: 'No KFD PIDs currently running!')
    calls = []
    monkeypatch.setattr(runner, 'run', lambda args: calls.append((args.scope, args.arm)))
    runner.campaign(SimpleNamespace(root=tmp_path))
    assert calls == [('startup', 'gt_only'), ('startup', 'gt_virtual'),
                     ('formal', 'gt_only'), ('formal', 'gt_virtual')]
    with pytest.raises(FileExistsError):
        runner.campaign(SimpleNamespace(root=tmp_path))
    failed = tmp_path / 'failed'
    failed.mkdir()
    def fail(args):
        raise RuntimeError('qualification failed')
    monkeypatch.setattr(runner, 'run', fail)
    with pytest.raises(RuntimeError, match='qualification failed'):
        runner.campaign(SimpleNamespace(root=failed))
    state = json.loads((failed / 'campaign_status.json').read_text())
    assert state['status'] == 'failed' and state['scope'] == 'startup'
