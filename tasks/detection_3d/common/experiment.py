"""Pure protocol rules shared by the new temporal detection runners."""

import math

import numpy as np

from .model_profiles import PROFILES
from .sampling import SAMPLING_POLICIES, CycleSampler

BUDGETS = {"bevdepth": 200_000, "bevformer": 200_000, **{name: 200_000 for name in PROFILES}}
SELECTION_START = 12_000
SAVE_INTERVAL = 2_000


def candidate_steps(budget):
    if budget not in {*BUDGETS.values(), 100_000, 50_000}:
        raise ValueError("Unsupported fresh-training budget")
    return list(range(SELECTION_START, budget + 1, SAVE_INTERVAL))


def lr_scale(update, budget):
    if not 0 <= update < budget:
        raise ValueError("Update outside the fixed schedule")
    warmup = 1 / 3 + 2 / 3 * update / 500 if update < 500 else 1
    return warmup * (.001 + .999 * (1 + math.cos(math.pi * update / budget)) / 2)


def resumed_lr_scale(update, budget, schedule=None):
    """Continue at the last applied LR, then reach the original floor at the new end."""
    if schedule is None:
        return lr_scale(update, budget)
    start, origin = schedule["transition_step"], schedule["original_budget"]
    if not (500 <= start < budget - 1 and budget < origin and 0 <= update < budget):
        raise ValueError("Invalid continuous cosine transition")
    if update < start:
        return lr_scale(update, origin)
    anchor = lr_scale(start - 1, origin)
    progress = (update - start) / (budget - 1 - start)
    return .001 + (anchor - .001) * (1 + math.cos(math.pi * progress)) / 2


def coverage_report(counts, updates, world_size, mixed, sampling_policy="balanced", seed=0, transition=None):
    if sampling_policy not in SAMPLING_POLICIES:
        raise ValueError("Unknown sampling policy")
    exact = None
    if transition is not None:
        from .sampling_transition import expected_counts

        if sampling_policy != "balanced" or not mixed:
            raise ValueError("A sampling transition must end with balanced Mixed sampling")
        exact = expected_counts({d: len(v) for d, v in counts.items()}, updates, world_size, seed, transition)
    elif sampling_policy == "dataset_proportional":
        sampler = CycleSampler({d: len(v) for d, v in counts.items()}, seed, world_size, 1,
                               mixed, sampling_policy)
        exact = sampler.expected_counts(updates)
    result = {}
    for domain, values in counts.items():
        values = np.asarray(values)
        expected = updates * world_size
        if exact is not None:
            if not np.array_equal(values, exact[domain]):
                raise ValueError(f"Consumed coverage mismatch for {domain}")
            expected = exact[domain].sum()
        elif mixed:
            expected = (updates // 2) * world_size + (updates % 2) * ((world_size + 1 - int(domain == "virtual")) // 2)
        if (not len(values) or values.min() < 0 or values.sum() != expected
                or (transition is None and values.max() - values.min() > 1)):
            raise ValueError(f"Consumed coverage mismatch for {domain}")
        result[domain] = dict(anchors=len(values), exposures=int(values.sum()),
                              unseen=int(np.count_nonzero(values == 0)), complete_cycles=int(values.min()),
                              min_exposures=int(values.min()), max_exposures=int(values.max()))
    if set(result) != ({"gt", "virtual"} if mixed else {"gt"}):
        raise ValueError("Wrong coverage domains")
    return result


def require_candidate(step, coverage, budget):
    if step not in candidate_steps(budget) or any(v["unseen"] != 0 for v in coverage.values()):
        raise ValueError("Candidate is before 12k or has incomplete supervised coverage")


def merge_predictions(records, frame_ids):
    merged, collected = {}, []
    for rank, record in enumerate(records):
        if (record["status"] != "complete" or record["world_size"] != len(records)
                or record["rank"] != rank):
            raise ValueError("Incomplete rank receipt")
        indices = record["indices"]
        if any(type(i) is not int or not 0 <= i < len(frame_ids) for i in indices):
            raise ValueError("Invalid evaluation index")
        if set(record["predictions"]) != {frame_ids[i] for i in indices}:
            raise ValueError("Rank tokens do not match indices")
        if set(merged) & record["predictions"].keys():
            raise ValueError("Duplicate evaluation token")
        merged.update(record["predictions"])
        collected.extend(indices)
    if sorted(collected) != list(range(len(frame_ids))) or len(set(frame_ids)) != len(frame_ids):
        raise ValueError("Missing or duplicated evaluation anchors")
    return merged
