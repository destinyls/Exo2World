import json

import pytest

from tasks.e2e.common.protocol import sha256
from tasks.e2e.common.qualification_summary import summarize


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def receipts(tmp_path):
    runtime, root = tmp_path / "runtime", tmp_path / "qualification"
    manifest = runtime / "runtime_manifest.json"
    protocol = "gt_virtual_fourcam_native_v2"
    write(manifest, dict(model="genad", upstream_commit="pinned-source", image_protocol=protocol))
    identity = sha256(manifest)
    write(root / "status.json", dict(status="passed", world_size=8, runtime_sha256=identity,
          full_validation_tested=True, checkpoint_recovery_tested=True, image_protocol=protocol,
          arms=["gt_only", "gt_virtual"]))
    for arm in ("gt_only", "gt_virtual"):
        base = root / arm
        for phase in ("train", "resume", "val"):
            write(root / f"{arm}_{phase}.exit.json", dict(returncode=0))
        for phase, step in (("train", 2), ("resume", 4)):
            checkpoint = base / phase / f"full_iter_{step:06d}"
            files = {name: 1 for name in ["model.pth", *[f"rank_{r}.pth" for r in range(8)]]}
            write(checkpoint / "manifest.json", dict(status="complete", step=step, files=files,
                  contract=dict(arm=arm, world_size=8, runtime_sha256=identity, protocol=protocol)))
            for name in files:
                (checkpoint / name).write_bytes(b"x")
        for rank in range(8):
            write(base / "resume" / f"resume_rank_{rank}.json", dict(status="restored", step=2,
                  rng_restored=True, optimizer_states=2))
            indices = list(range(rank, 340, 8))
            write(base / "val/rank_audit" / f"rank_{rank}.json", dict(status="complete", rank=rank,
                  world_size=8, indices=indices, sample_tokens=[str(i) for i in indices]))
        write(base / "val/rank_audit/collection.json", dict(status="complete", world_size=8,
              missing_samples=[], duplicate_samples=[], indices=list(range(340)),
              sample_tokens=[str(i) for i in range(340)]))
        write(base / "val/planning_metrics.json", dict(status="complete", predictions=340,
              eligible_samples=220, test_used=False, protocol=protocol))
    return root, runtime


def test_summary_accepts_completed_receipts_only(receipts):
    root, runtime = receipts
    row = summarize(root, runtime)["models"]["genad"]
    assert row["status"] == "passed"
    assert row["arms"]["gt_virtual"]["restored_ranks"] == 8
    assert "acceleration" in row["scope"]


@pytest.mark.parametrize("fault", ["runtime", "rank", "exit", "checkpoint", "tokens", "test"])
def test_incomplete_or_mismatched_evidence_fails(receipts, fault):
    root, runtime = receipts
    if fault == "runtime":
        (runtime / "runtime_manifest.json").write_text('{}')
    elif fault == "rank":
        write(root / "gt_only/resume/resume_rank_7.json", dict(status="restored", step=2,
              rng_restored=False, optimizer_states=2))
    elif fault == "exit":
        write(root / "gt_virtual_val.exit.json", dict(returncode=1))
    elif fault == "checkpoint":
        (root / "gt_virtual/resume/full_iter_000004/rank_3.pth").unlink()
    elif fault == "tokens":
        path = root / "gt_only/val/rank_audit/collection.json"
        value = json.loads(path.read_text())
        value["sample_tokens"][0] = "wrong"
        write(path, value)
    else:
        path = root / "gt_only/val/planning_metrics.json"
        value = json.loads(path.read_text())
        value["test_used"] = True
        write(path, value)
    with pytest.raises((ValueError, KeyError)):
        summarize(root, runtime)
