import pytest

from tasks.detection_3d import runtime_affinity as affinity


def test_linux_cpu_lists():
    assert affinity.cpu_set("0-3,8,12-13\n") == {0, 1, 2, 3, 8, 12, 13}
    with pytest.raises(ValueError):
        affinity.cpu_set("8-2")


def test_preserve_runtime_helper_restrictions():
    assert affinity.local_affinity(range(128), range(48, 64)) == set(range(48, 64))
    assert affinity.local_affinity(range(16, 32), range(48, 64)) == set(range(16, 32))


def test_restore_does_not_touch_reused_thread_ids(monkeypatch):
    changed = []
    monkeypatch.setattr(affinity, "identity", lambda tid: {10: 100, 11: 201}[tid])
    monkeypatch.setattr(affinity.os, "sched_setaffinity", lambda tid, cpus: changed.append((tid, cpus)), raising=False)
    record = dict(threads=[dict(tid=10, starttime=100, before=[0, 1]),
                           dict(tid=11, starttime=200, before=[2, 3])])
    assert affinity.restore(record) == 1
    assert changed == [(10, [0, 1])]


def test_refuses_ambiguous_shared_numa(monkeypatch, tmp_path):
    monkeypatch.setattr(affinity.subprocess, "check_output", lambda *a, **k: "")
    with pytest.raises(RuntimeError, match="eight HCU"):
        affinity.topology()
