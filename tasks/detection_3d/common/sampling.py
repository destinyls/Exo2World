"""Model-independent balanced or dataset-proportional shuffled sampling cycles."""

from functools import lru_cache

import numpy as np

SAMPLING_POLICIES = ("balanced", "dataset_proportional")


def phase_indices(frame_count: int, split: str, all_eval_phases: bool = False):
    if frame_count <= 0 or split not in ("train", "val", "test"):
        raise ValueError("Invalid scene length or split")
    for phase in range(5) if split == "train" or all_eval_phases else (0,):
        for index in range(phase, frame_count, 5):
            yield phase, index


class CycleSampler:
    def __init__(self, sizes: dict[str, int], seed: int, world_size: int, batch_size: int, mixed: bool,
                 policy: str = "balanced"):
        self.sizes = dict(sizes)
        self.seed = seed
        self.world_size = world_size
        self.batch_size = batch_size
        self.mixed = mixed
        self.policy = policy
        if policy not in SAMPLING_POLICIES:
            raise ValueError("Unknown sampling policy")
        expected = {"gt", "virtual"} if mixed else {"gt"}
        if set(sizes) != expected or any(n <= 0 for n in sizes.values()):
            raise ValueError("Expected nonempty datasets for every sampled domain")
        if world_size <= 0 or batch_size <= 0 or seed < 0:
            raise ValueError("Invalid sampler dimensions or seed")

    @lru_cache(maxsize=4)
    def permutation(self, domain: str, cycle: int) -> np.ndarray:
        rng = np.random.default_rng([self.seed, int(domain == "virtual"), cycle, 9107])
        return rng.permutation(self.sizes[domain])

    @lru_cache(maxsize=4)
    def merged_permutation(self, cycle: int) -> np.ndarray:
        rng = np.random.default_rng([self.seed, cycle, 9108])
        return rng.permutation(sum(self.sizes.values()))

    def expected_counts(self, updates: int) -> dict[str, np.ndarray]:
        """Exact committed coverage for a merged cycle, excluding prefetched items."""
        if self.policy != "dataset_proportional" or updates < 0:
            raise ValueError("Expected counts require dataset-proportional sampling")
        total = sum(self.sizes.values())
        cycles, remainder = divmod(updates * self.world_size * self.batch_size, total)
        counts = np.full(total, cycles, dtype=np.int64)
        if self.mixed:
            counts[self.merged_permutation(cycles)[:remainder]] += 1
        else:
            # Preserve the existing GT-only draw sequence for paired comparisons.
            counts[self.permutation("gt", cycles)[:remainder]] += 1
        split = self.sizes["gt"]
        return {"gt": counts[:split], **({"virtual": counts[split:]} if self.mixed else {})}

    def sample(self, step: int, rank: int, item: int = 0) -> tuple[str, int]:
        if step < 0 or not 0 <= rank < self.world_size or not 0 <= item < self.batch_size:
            raise ValueError("Invalid update or global batch slot")
        slots = self.world_size * self.batch_size
        slot = rank * self.batch_size + item
        if self.mixed and self.policy == "dataset_proportional":
            cycle, offset = divmod(step * slots + slot, sum(self.sizes.values()))
            index = int(self.merged_permutation(cycle)[offset])
            return ("gt", index) if index < self.sizes["gt"] else ("virtual", index - self.sizes["gt"])
        if self.mixed:
            virtual = (step + slot) % 2
            domain = "virtual" if virtual else "gt"
            # Count earlier occurrences in the same domain, including odd-size smoke batches.
            before = (step // 2) * slots + (step % 2) * ((slots + 1 - virtual) // 2)
            position = before + slot // 2
        else:
            domain, position = "gt", step * slots + slot
        cycle, offset = divmod(position, self.sizes[domain])
        return domain, int(self.permutation(domain, cycle)[offset])
