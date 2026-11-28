import copy

import numpy as np
import pytest

from tasks.detection_3d.common.experiment import coverage_report, lr_scale
from tasks.detection_3d.common.sampling import CycleSampler
from tasks.detection_3d.common.sampling_transition import contract, expected_counts, validate_protocol


def record(step):
    return dict(schema="detection-sampling-continuation-v1", step=step,
                **{"from": "dataset_proportional", "to": "balanced"}, parent_sha256="parent")


@pytest.mark.parametrize("start", [1, 2, 13, 68, 101])
@pytest.mark.parametrize("tail", [0, 1, 2, 20, 257])
def test_phased_coverage_matches_committed_samples(start, tail):
    sizes = dict(gt=13, virtual=47)
    counts = {d: np.zeros(n, dtype=np.int64) for d, n in sizes.items()}
    old = CycleSampler(sizes, 0, 8, 1, True, "dataset_proportional")
    new = CycleSampler(sizes, 0, 8, 1, True, "balanced")
    for update in range(start + tail):
        sampler = old if update < start else new
        domains = []
        for rank in range(8):
            domain, index = sampler.sample(update, rank)
            counts[domain][index] += 1
            domains.append(domain)
        if update >= start:
            assert domains.count("gt") == domains.count("virtual") == 4
    transition = contract(record(start))
    exact = expected_counts(sizes, start + tail, 8, 0, transition)
    for domain in sizes:
        np.testing.assert_array_equal(counts[domain], exact[domain])
    report = coverage_report(counts, start + tail, 8, True, "balanced", 0, transition)
    assert sum(v["exposures"] for v in report.values()) == (start + tail) * 8
    counts["gt"][0] += 1
    with pytest.raises(ValueError, match="coverage mismatch"):
        coverage_report(counts, start + tail, 8, True, "balanced", 0, transition)


def protocols():
    old = dict(model="bevdepth", mixed=True, arm="gt_virtual", world_size=8, global_batch=8,
               per_rank_batch=1, budget=100000, seed=0, sampling_policy="dataset_proportional",
               sampling="merged dataset permutation cycle; no fixed per-batch domain quota",
               sampling_domain_sizes=dict(gt=13, virtual=47), infos_sha256="infos",
               bevdepth_decode_repair={"keep": "fixed"}, code_sha256={"model.py": "same", "common/benchmark.py": "old"})
    transition = record(36000)
    new = {k:v for k,v in copy.deepcopy(old).items() if k not in ("sampling_policy", "sampling_domain_sizes")}
    new.update(sampling="domain-wise permutation cycle", sampling_transition=contract(transition))
    new["code_sha256"]["common/benchmark.py"] = "new"
    new["code_sha256"]["common/sampling_transition.py"] = "new"
    transition.update(parent_code_sha256=old["code_sha256"], qualified_code_sha256=new["code_sha256"])
    return old, new, transition


def test_preserve_other_protocol_and_schedule():
    old, new, transition = protocols()
    validate_protocol(old, new, transition)
    assert lr_scale(transition["step"], old["budget"]) == lr_scale(transition["step"], new["budget"])


@pytest.mark.parametrize("key,value", [("budget", 50000), ("seed", 1), ("infos_sha256", "changed"),
                                        ("bevdepth_decode_repair", {}), ("model", "bevheight")])
def test_reject_unrelated_protocol_changes(key, value):
    old, new, transition = protocols()
    new[key] = value
    with pytest.raises(ValueError):
        validate_protocol(old, new, transition)


def test_reject_model_source_change_even_when_recorded():
    old, new, transition = protocols()
    new["code_sha256"]["model.py"] = "changed"
    with pytest.raises(ValueError, match="Unrelated source"):
        validate_protocol(old, new, transition)
