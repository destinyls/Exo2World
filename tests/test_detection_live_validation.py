import copy
import gzip
import json

import pytest

from scripts.watch_detection_validation import (
    ARMS,
    BACKFILL_PRIORITY,
    MODELS,
    STEPS,
    choose_job,
    new_schedule,
    validate_result,
    validate_snapshot,
    write,
)


@pytest.fixture
def source():
    return dict(manifest=dict(protocol=dict(model="bevformer_v2", arm="gt_virtual", budget=100000,
                seed=0, world_size=8, global_batch=8, precision="fp32", mixed=True, infos_sha256="infos",
                image_geometry=dict(name="original", resize_wh=[1280, 704], padded_wh=[1280, 704], crop=False))),
                checkpoints={"12000": dict(manifest=dict(step=12000, status="complete", world_size=8),
                                            complete_files=True)})


def test_only_original_paired_validation_is_accepted(source):
    validate_snapshot(source, dict(model="bevformer_v2", arm="gt_virtual"), dict(infos_sha256="infos"))


@pytest.mark.parametrize("change", ["incomplete", "world", "geometry", "domain", "data"])
def test_source_mismatch_is_rejected(source, change):
    source = copy.deepcopy(source)
    if change == "incomplete":
        source["checkpoints"]["12000"]["complete_files"] = False
    elif change == "world":
        source["manifest"]["protocol"]["world_size"] = 1
    elif change == "geometry":
        source["manifest"]["protocol"]["image_geometry"]["name"] = "scaled"
    elif change == "domain":
        source["manifest"]["protocol"]["mixed"] = False
    else:
        source["manifest"]["protocol"]["infos_sha256"] = "changed"
    with pytest.raises(ValueError):
        validate_snapshot(source, dict(model="bevformer_v2", arm="gt_virtual"), dict(infos_sha256="infos"))


def paired_sources(steps=(2000, 12000, 20000, 28000, 86000)):
    streams = [dict(id=model + "_" + arm, model=model, arm=arm)
               for model in MODELS for arm in ARMS]
    snapshots = {s["id"]: dict(checkpoints={str(step): {} for step in steps}) for s in streams}
    return streams, snapshots


def test_latest_checkpoint_precedes_early_backlog():
    streams, snapshots = paired_sources()
    assert choose_job(streams, snapshots, set(), set(), new_schedule()) == (0, 86000)
    assert len(STEPS) == len(set(BACKFILL_PRIORITY)) == 50
    assert set(STEPS) == set(BACKFILL_PRIORITY)
    assert BACKFILL_PRIORITY[:6] == (12000, 20000, 40000, 60000, 80000, 100000)
    assert BACKFILL_PRIORITY[-5:] == (2000, 4000, 6000, 8000, 10000)


def test_pair_is_pinned_when_new_checkpoints_arrive_and_after_restart():
    streams, snapshots = paired_sources()
    schedule = new_schedule()
    assert choose_job(streams, snapshots, set(), set(), schedule) == (0, 86000)
    finished = {(streams[0]["id"], 86000)}
    for source in snapshots.values():
        source["checkpoints"]["88000"] = {}
    restored = json.loads(json.dumps(schedule))
    assert choose_job(streams, snapshots, finished, set(), restored) == (1, 86000)


def test_models_use_their_latest_common_step():
    streams, snapshots = paired_sources()
    snapshots[streams[1]["id"]]["checkpoints"].pop("86000")
    assert choose_job(streams, snapshots, set(), set(), new_schedule()) == (0, 28000)


def test_two_live_pairs_then_backfill_without_starving_live_work():
    streams, snapshots = paired_sources()
    schedule, finished = new_schedule(), set()
    for index in range(4):
        assert choose_job(streams, snapshots, finished, set(), schedule) == (index, 86000)
        finished.add((streams[index]["id"], 86000))
    for source in snapshots.values():
        source["checkpoints"]["88000"] = {}
    assert choose_job(streams, snapshots, finished, set(), schedule) == (0, 12000)
    finished.add((streams[0]["id"], 12000))
    assert choose_job(streams, snapshots, finished, set(), schedule) == (1, 12000)
    finished.add((streams[1]["id"], 12000))
    assert choose_job(streams, snapshots, finished, set(), schedule) == (0, 88000)


def test_backfill_rotates_between_models():
    streams, snapshots = paired_sources(steps=(12000, 20000, 86000))
    schedule = new_schedule()
    schedule.update(live_pairs_since_backfill=2, backfill_cursor=1)
    assert choose_job(streams, snapshots, set(), set(), schedule) == (2, 12000)


def test_unreachable_pair_member_does_not_block_other_model():
    streams, snapshots = paired_sources()
    schedule = new_schedule()
    assert choose_job(streams, snapshots, set(), set(), schedule) == (0, 86000)
    finished = {(streams[0]["id"], 86000)}
    missing = snapshots.pop(streams[1]["id"])
    assert choose_job(streams, snapshots, finished, set(), schedule) == (2, 86000)
    assert schedule["pending_pairs"]["bevformer"]["step"] == 86000
    snapshots[streams[1]["id"]] = missing
    finished.add((streams[2]["id"], 86000))
    finished.add((streams[3]["id"], 86000))
    assert choose_job(streams, snapshots, finished, set(), schedule) == (1, 86000)


def test_no_duplicate_completed_or_failed_jobs():
    streams, snapshots = paired_sources(steps=(12000,))
    finished = {(s["id"], 12000) for s in streams[:3]}
    failed = {(streams[3]["id"], 12000)}
    assert choose_job(streams, snapshots, finished, failed, new_schedule()) is None


def test_periodic_discovery_follows_new_steps_without_training_completion():
    streams, snapshots = paired_sources(steps=(12000,))
    finished = {(s["id"], 12000) for s in streams}
    schedule = new_schedule()
    assert choose_job(streams, snapshots, finished, set(), schedule) is None
    for source in snapshots.values():
        source["checkpoints"]["14000"] = {}
    assert choose_job(streams, snapshots, finished, set(), schedule) == (0, 14000)


def test_completed_training_validation_is_usable_after_weight_retention(source):
    source["validations"] = {"12000": dict(
        manifest=dict(step=12000, full_state_sha256="weights"),
        identity=dict(checkpoint_sha256="weights", infos_sha256="infos", split="val", world_size=8, limit=None),
        metrics=dict(status="complete", samples=1620, evaluation_world_size=8))}
    source["checkpoints"] = {}
    validate_snapshot(source, dict(model="bevformer_v2", arm="gt_virtual"), dict(infos_sha256="infos"))
    streams, snapshots = paired_sources(steps=(12000,))
    snapshots[streams[0]["id"]] = source
    assert choose_job(streams, snapshots, set(), set(), new_schedule()) == (0, 12000)
    source["validations"]["12000"]["identity"]["checkpoint_sha256"] = "wrong"
    with pytest.raises(ValueError):
        validate_snapshot(source, dict(model="bevformer_v2", arm="gt_virtual"), dict(infos_sha256="infos"))


def test_result_requires_full_8_rank_coverage_and_validation_only(tmp_path):
    ids = [f"frame{i}" for i in range(1620)]
    write(tmp_path / "detection_metrics.json", dict(status="complete", samples=1620, evaluation_world_size=8))
    write(tmp_path / "collection.json", dict(status="complete", world_size=8, missing=0, duplicates=0,
          indices=list(range(1620)), frame_ids=ids))
    identity = dict(checkpoint_sha256="weights", infos_sha256="infos", split="val", world_size=8, limit=None)
    write(tmp_path / "identity.json", identity)
    for rank in range(8):
        indices = list(range(rank, 1620, 8))
        write(tmp_path / f"rank_{rank}.json", dict(status="complete", rank=rank, world_size=8,
              indices=indices, predictions={ids[i]: {} for i in indices}))
    assert validate_result(tmp_path, "weights", "infos")["samples"] == 1620
    # The original campaign losslessly archives non-selected rank predictions.
    rank_path = tmp_path / "rank_0.json"
    with gzip.open(rank_path.with_suffix(".json.gz"), "wt") as stream:
        json.dump(json.loads(rank_path.read_text()), stream)
    rank_path.unlink()
    assert validate_result(tmp_path, "weights", "infos")["samples"] == 1620
    identity["split"] = "test"
    write(tmp_path / "identity.json", identity)
    with pytest.raises(ValueError):
        validate_result(tmp_path, "weights", "infos")


def test_missing_rank_is_not_accepted(tmp_path):
    write(tmp_path / "detection_metrics.json", dict(status="complete", samples=1620, evaluation_world_size=8))
    write(tmp_path / "collection.json", dict(status="complete", world_size=8, missing=1, duplicates=0,
          indices=list(range(1620)), frame_ids=[str(i) for i in range(1620)]))
    write(tmp_path / "identity.json", dict(checkpoint_sha256="w", infos_sha256="i", split="val", world_size=8, limit=None))
    with pytest.raises(ValueError):
        validate_result(tmp_path, "w", "i")
