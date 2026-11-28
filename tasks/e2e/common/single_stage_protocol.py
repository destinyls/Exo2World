"""Frozen paired 100K contracts, shared by the BEV-Planner and GenAD campaigns."""
import math

import numpy as np

ARMS = ("gt_only", "gt_virtual")
STEPS = 100000
INTERVAL = 2000
WORLD = 8
PROFILES = {
    "bev_planner": dict(label="BEV-Planner four-camera", lr=1e-4, offsets=(0,),
                        history="current-frame camera-only; no ego-status or history fusion"),
    "genad": dict(label="GenAD map-free four-camera", lr=2e-4, offsets=(-2, -1, 0),
                  history="three causal same-phase 2Hz frames; map-free detection/motion/CVAE/planning"),
    "gaussianad": dict(label="GaussianAD map-free four-camera", lr=2e-4, offsets=(-3, -2, -1, 0),
                       history="four causal same-phase 2Hz frames; real occupancy/flow/detection/planning",
                       backbone="resnet101-63fe2227.pth", backbone_name="ResNet101",
                       eligibility="six real future same-phase frames required for occupancy flow"),
}


def lr_factor(completed: int, total: int = STEPS) -> float:
    """Native cosine/minimum ratio and 500-update linear warmup."""
    if not 0 <= completed <= total or total < 500:
        raise ValueError("Invalid scheduler position")
    cosine = 0.001 + 0.999 * (1 + math.cos(math.pi * completed / total)) / 2
    return cosine * (1 / 3 + 2 / 3 * completed / 500) if completed < 500 else cosine


def scheduled_lr(completed: int, schedule: dict) -> float:
    """Stretch only the unconsumed cosine tail, preserving LR at the handoff."""
    total = schedule['steps']
    if schedule['type'] == 'cosine':
        return lr_factor(completed, total)
    if schedule['type'] != 'continued_cosine':
        raise ValueError('Unknown schedule')
    anchor, original = schedule['anchor_step'], schedule['original_steps']
    if not 500 <= anchor < original < total or not 0 <= completed <= total:
        raise ValueError('Invalid continuation schedule')
    position = (completed if completed <= anchor else
                anchor + (completed - anchor) * (original - anchor) / (total - anchor))
    return lr_factor(position, original)


def sampled_indices(pool: list[int], start: int, stop: int, rank: int,
                    world: int = WORLD, seed: int = 0) -> list[int]:
    """Uniform pooled permutations; resume uses consumed draws, never prefetch."""
    if not pool or len(set(pool)) != len(pool) or not 0 <= rank < world or not 0 <= start <= stop:
        raise ValueError("Invalid sampling request")
    result, epoch, order = [], -1, None
    for position in range(start * world + rank, stop * world, world):
        current, offset = divmod(position, len(pool))
        if current != epoch:
            order = np.random.RandomState(seed + current).permutation(pool)
            epoch = current
        result.append(int(order[offset]))
    return result


def collect_predictions(parts: list[list[dict]], tokens: list[str]) -> list[dict]:
    records = sorted([item for part in parts for item in part], key=lambda item: item["index"])
    if ([item["index"] for item in records] != list(range(len(tokens)))
            or [item["token"] for item in records] != tokens or len(set(tokens)) != len(tokens)):
        raise ValueError("Missing, duplicated or mismatched evaluation samples")
    return records


def select_checkpoint(candidates: list[tuple[int, float]], total: int = STEPS) -> int:
    if total < INTERVAL or total % INTERVAL:
        raise ValueError('Invalid validation budget')
    expected = list(range(INTERVAL, total + 1, INTERVAL))
    if sorted(step for step, _ in candidates) != expected:
        raise ValueError(f"All {len(expected)} validation candidates are required")
    if any(not math.isfinite(value) or value < 0 for _, value in candidates):
        raise ValueError("Invalid validation L2")
    return min(candidates, key=lambda pair: (pair[1], pair[0]))[0]
