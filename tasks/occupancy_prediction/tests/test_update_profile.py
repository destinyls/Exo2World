from types import SimpleNamespace

import pytest

from tasks.occupancy_prediction.common.update_profile import profile_update, summarize_events


def test_disabled_profile_has_no_effect(tmp_path):
    output = tmp_path / "absent" / "profile.json"
    with profile_update(False, output) as profiler:
        assert profiler is None
    assert not output.parent.exists()


def test_summary_uses_exclusive_times_and_keeps_shapes():
    events = [SimpleNamespace(key=f"operator{i}", count=i + 1, input_shapes=[[4, 64]],
                              self_cpu_time_total=i, self_device_time_total=50-i,
                              cpu_time_total=100, device_time_total=200) for i in range(50)]
    result = summarize_events(events)
    assert result["throughput_usable"] is False
    assert result["operator_groups"] == 50
    assert result["self_cpu_us"] == sum(range(50))
    assert len(result["top_cpu"]) == len(result["top_device"]) == 40
    assert result["top_cpu"][0]["operator"] == "operator49"
    assert result["top_device"][0]["operator"] == "operator0"
    assert result["top_device"][0]["shapes"] == [[4, 64]]


def test_legacy_profiler_device_fields():
    event = SimpleNamespace(key="legacy", count=1, input_shapes=[], self_cpu_time_total=1,
                            self_cuda_time_total=2, cpu_time_total=3, cuda_time_total=4)
    row = summarize_events([event])["top_device"][0]
    assert row["self_device_us"] == 2
    assert row["device_total_us"] == 4


def test_existing_profile_not_overwritten(tmp_path):
    output = tmp_path / "profile.json"
    output.write_text("existing")
    with pytest.raises(FileExistsError), profile_update(True, output):
        pytest.fail("must not enter profiler")
    assert output.read_text() == "existing"
