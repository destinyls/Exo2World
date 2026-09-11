import importlib.util
from pathlib import Path
import sys
import unittest

import torch

try:
    from diffusers import FlowMatchEulerDiscreteScheduler
except ImportError:
    FlowMatchEulerDiscreteScheduler = None

MODULE_PATH = Path(__file__).parents[1] / "videox_fun" / "utils" / "discrete_sampler.py"
MODULE_SPEC = importlib.util.spec_from_file_location("discrete_sampler", MODULE_PATH)
if MODULE_SPEC is None or MODULE_SPEC.loader is None:
    raise RuntimeError(f"Cannot load discrete sampler module from {MODULE_PATH}")
DISCRETE_SAMPLER = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_SPEC.name] = DISCRETE_SAMPLER
MODULE_SPEC.loader.exec_module(DISCRETE_SAMPLER)

LowSigmaMixtureSampling = DISCRETE_SAMPLER.LowSigmaMixtureSampling
StratifiedSigmaSampling = DISCRETE_SAMPLER.StratifiedSigmaSampling


class StratifiedSigmaSamplingTest(unittest.TestCase):
    def setUp(self) -> None:
        self.sigmas = torch.linspace(1.0, 0.0, 1001)

    def _classify_index(self, index: int) -> str:
        sigma = float(self.sigmas[index])
        if sigma <= 0.3:
            return "low"
        if sigma <= 0.7:
            return "mid"
        return "high"

    def test_distributed_rank_allocation_matches_requested_ratio(self) -> None:
        sampled_strata = []
        for rank in range(8):
            sampler = StratifiedSigmaSampling(
                sigmas=self.sigmas,
                num_idx=1000,
                ratios=(0.5, 0.25, 0.25),
                rank=rank,
                world_size=8,
            )
            index = int(
                sampler(1, generator=torch.Generator().manual_seed(rank)).item()
            )
            sampled_strata.append(self._classify_index(index))

        self.assertEqual(sampled_strata.count("low"), 4)
        self.assertEqual(sampled_strata.count("mid"), 2)
        self.assertEqual(sampled_strata.count("high"), 2)

    def test_rank_assignment_rotates_across_micro_steps(self) -> None:
        sampler = StratifiedSigmaSampling(
            sigmas=self.sigmas,
            num_idx=1000,
            ratios=(0.5, 0.25, 0.25),
            rank=0,
            world_size=8,
        )
        generator = torch.Generator().manual_seed(42)
        sampled_strata = [
            self._classify_index(int(sampler(1, generator=generator).item()))
            for _ in range(8)
        ]

        self.assertEqual(sampled_strata.count("low"), 4)
        self.assertEqual(sampled_strata.count("mid"), 2)
        self.assertEqual(sampled_strata.count("high"), 2)

    def test_eight_ranks_with_two_accumulation_steps_is_exact(self) -> None:
        samplers = [
            StratifiedSigmaSampling(
                sigmas=self.sigmas,
                num_idx=1000,
                ratios=(0.5, 0.25, 0.25),
                rank=rank,
                world_size=8,
            )
            for rank in range(8)
        ]
        generators = [torch.Generator().manual_seed(rank) for rank in range(8)]
        sampled_strata = []
        for _ in range(2):
            for rank, sampler in enumerate(samplers):
                index = int(sampler(1, generator=generators[rank]).item())
                sampled_strata.append(self._classify_index(index))

        self.assertEqual(sampled_strata.count("low"), 8)
        self.assertEqual(sampled_strata.count("mid"), 4)
        self.assertEqual(sampled_strata.count("high"), 4)

    @unittest.skipIf(
        FlowMatchEulerDiscreteScheduler is None,
        "diffusers is not installed",
    )
    def test_flow_match_scheduler_index_round_trip(self) -> None:
        scheduler = FlowMatchEulerDiscreteScheduler(
            num_train_timesteps=1000,
            shift=5.0,
        )
        sampler = StratifiedSigmaSampling(
            sigmas=scheduler.sigmas,
            num_idx=1000,
            ratios=(0.5, 0.25, 0.25),
            rank=0,
            world_size=8,
        )
        index = int(sampler(1, generator=torch.Generator().manual_seed(42)).item())
        timestep = scheduler.timesteps[index]
        round_trip_index = int((scheduler.timesteps == timestep).nonzero().item())

        self.assertEqual(round_trip_index, index)
        self.assertAlmostEqual(
            float(scheduler.sigmas[round_trip_index]),
            float(scheduler.sigmas[index]),
            places=7,
        )

    def test_sampled_indices_stay_inside_configured_strata(self) -> None:
        sampler = StratifiedSigmaSampling(
            sigmas=self.sigmas,
            num_idx=800,
            start_num_idx=100,
            ratios=(0.5, 0.25, 0.25),
            rank=5,
            world_size=8,
        )
        sampled = sampler(64, generator=torch.Generator().manual_seed(7))

        self.assertTrue(bool(((sampled >= 100) & (sampled < 900)).all()))
        self.assertTrue(
            all(self._classify_index(int(index)) == "mid" for index in sampled)
        )

    def test_description_records_index_and_rank_counts(self) -> None:
        sampler = StratifiedSigmaSampling(
            sigmas=self.sigmas,
            num_idx=1000,
            ratios=(0.5, 0.25, 0.25),
            rank=0,
            world_size=8,
        )

        description = sampler.describe()
        self.assertEqual(
            description["rank_counts"],
            {"low": 4, "mid": 2, "high": 2},
        )
        self.assertEqual(sum(description["index_counts"].values()), 1000)

    def test_empty_stratum_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "empty strata"):
            StratifiedSigmaSampling(
                sigmas=torch.linspace(0.2, 0.0, 100),
                num_idx=100,
                rank=0,
                world_size=1,
            )


class LowSigmaMixtureSamplingTest(unittest.TestCase):
    def setUp(self) -> None:
        self.sigmas = torch.linspace(1.0, 0.0, 1001)

    def test_distributed_component_ratio_is_exact_over_ten_calls(self) -> None:
        samplers = [
            LowSigmaMixtureSampling(
                sigmas=self.sigmas,
                num_idx=1000,
                low_sigma_ratio=0.7,
                low_sigma_max=0.3,
                rank=rank,
                world_size=8,
            )
            for rank in range(8)
        ]
        generators = [torch.Generator().manual_seed(rank) for rank in range(8)]
        components = []

        for _ in range(10):
            for rank, sampler in enumerate(samplers):
                sampler(1, generator=generators[rank])
                components.append(sampler.last_component)

        self.assertEqual(components.count("low"), 56)
        self.assertEqual(components.count("original"), 24)

    def test_low_component_stays_within_threshold(self) -> None:
        sampler = LowSigmaMixtureSampling(
            sigmas=self.sigmas,
            num_idx=800,
            start_num_idx=100,
            low_sigma_ratio=1.0,
            low_sigma_max=0.3,
            rank=0,
            world_size=8,
        )

        sampled = sampler(64, generator=torch.Generator().manual_seed(7))

        self.assertEqual(sampler.last_component, "low")
        self.assertTrue(bool((self.sigmas[sampled] <= 0.3).all()))
        self.assertTrue(bool(((sampled >= 100) & (sampled < 900)).all()))

    def test_original_component_uses_full_valid_index_range(self) -> None:
        sampler = LowSigmaMixtureSampling(
            sigmas=self.sigmas,
            num_idx=800,
            start_num_idx=100,
            low_sigma_ratio=0.0,
            low_sigma_max=0.3,
            rank=0,
            world_size=8,
        )

        sampled = sampler(256, generator=torch.Generator().manual_seed(9))

        self.assertEqual(sampler.last_component, "original")
        self.assertTrue(bool(((sampled >= 100) & (sampled < 900)).all()))
        self.assertTrue(bool((self.sigmas[sampled] > 0.3).any()))

    def test_description_records_mixture_contract(self) -> None:
        sampler = LowSigmaMixtureSampling(
            sigmas=self.sigmas,
            num_idx=1000,
            low_sigma_ratio=0.7,
            low_sigma_max=0.3,
            rank=3,
            world_size=8,
        )

        description = sampler.describe()

        self.assertEqual(description["low_sigma_ratio"], 0.7)
        self.assertEqual(description["low_sigma_max"], 0.3)
        self.assertEqual(description["original_index_count"], 1000)
        self.assertGreater(description["low_index_count"], 0)
        self.assertEqual(description["rank"], 3)
        self.assertEqual(description["world_size"], 8)

    def test_call_index_restores_component_and_sample_sequence(self) -> None:
        sampler = LowSigmaMixtureSampling(
            sigmas=self.sigmas,
            num_idx=1000,
            low_sigma_ratio=0.7,
            low_sigma_max=0.3,
            rank=5,
            world_size=8,
        )
        generator = torch.Generator().manual_seed(123)
        for _ in range(7):
            sampler(1, generator=generator)
        generator_state = generator.get_state()

        expected_index = sampler(1, generator=generator)
        expected_component = sampler.last_component

        resumed_sampler = LowSigmaMixtureSampling(
            sigmas=self.sigmas,
            num_idx=1000,
            low_sigma_ratio=0.7,
            low_sigma_max=0.3,
            rank=5,
            world_size=8,
        )
        resumed_sampler.call_index = 7
        resumed_generator = torch.Generator()
        resumed_generator.set_state(generator_state)
        actual_index = resumed_sampler(1, generator=resumed_generator)

        self.assertEqual(resumed_sampler.last_component, expected_component)
        self.assertTrue(torch.equal(actual_index, expected_index))


if __name__ == "__main__":
    unittest.main()
