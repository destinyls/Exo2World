import importlib.util
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

import torch

MODULE_PATH = Path(__file__).parents[1] / "videox_fun" / "utils" / "detail_refinement.py"
MODULE_SPEC = importlib.util.spec_from_file_location("detail_refinement", MODULE_PATH)
if MODULE_SPEC is None or MODULE_SPEC.loader is None:
    raise RuntimeError(f"Cannot load detail refinement module from {MODULE_PATH}")
DETAIL_REFINEMENT = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_SPEC.name] = DETAIL_REFINEMENT
MODULE_SPEC.loader.exec_module(DETAIL_REFINEMENT)

SigmaGateConfig = DETAIL_REFINEMENT.SigmaGateConfig
low_sigma_flow_loss_weights = DETAIL_REFINEMENT.low_sigma_flow_loss_weights
reconstruct_clean_latents = DETAIL_REFINEMENT.reconstruct_clean_latents
scalar_sigma_gate_from_batch = DETAIL_REFINEMENT.scalar_sigma_gate_from_batch
scheduler_sigma_at_step = DETAIL_REFINEMENT.scheduler_sigma_at_step
sigma_gate_value = DETAIL_REFINEMENT.sigma_gate_value
spatial_gradient_l1_loss = DETAIL_REFINEMENT.spatial_gradient_l1_loss
spatial_laplacian_l1_loss = DETAIL_REFINEMENT.spatial_laplacian_l1_loss


class SigmaGateTest(unittest.TestCase):
    def setUp(self) -> None:
        self.config = SigmaGateConfig(
            full_max_sigma=0.3,
            zero_min_sigma=0.6,
            gate_type="cosine",
        )

    def test_gate_endpoints_and_midpoint(self) -> None:
        self.assertEqual(sigma_gate_value(0.0, self.config), 1.0)
        self.assertEqual(sigma_gate_value(0.3, self.config), 1.0)
        self.assertAlmostEqual(sigma_gate_value(0.45, self.config), 0.5, places=6)
        self.assertEqual(sigma_gate_value(0.6, self.config), 0.0)
        self.assertEqual(sigma_gate_value(1.0, self.config), 0.0)

    def test_tensor_gate_is_monotonic(self) -> None:
        sigmas = torch.linspace(0.0, 1.0, 101)
        gates = sigma_gate_value(sigmas, self.config)

        self.assertTrue(bool((gates[:-1] >= gates[1:]).all()))
        self.assertTrue(bool(((gates >= 0.0) & (gates <= 1.0)).all()))

    def test_linear_gate(self) -> None:
        config = SigmaGateConfig(0.2, 0.8, "linear")
        self.assertAlmostEqual(sigma_gate_value(0.5, config), 0.5, places=6)

    def test_invalid_thresholds_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "thresholds"):
            SigmaGateConfig(0.6, 0.3)

    def test_rank_local_scalar_rejects_mixed_sigmas(self) -> None:
        with self.assertRaisesRegex(ValueError, "one sigma"):
            scalar_sigma_gate_from_batch(
                torch.tensor([0.2, 0.8]).view(2, 1, 1, 1, 1),
                self.config,
            )

    def test_scheduler_sigma_matches_step(self) -> None:
        scheduler = SimpleNamespace(sigmas=torch.linspace(1.0, 0.0, 51))

        self.assertAlmostEqual(
            scheduler_sigma_at_step(scheduler, 7),
            float(scheduler.sigmas[7]),
            places=7,
        )


class LatentDetailLossTest(unittest.TestCase):
    def test_low_sigma_flow_weights(self) -> None:
        sigmas = torch.tensor([0.2, 0.3, 0.31, 0.8]).view(4, 1, 1, 1, 1)

        weights = low_sigma_flow_loss_weights(
            sigmas,
            low_sigma_max=0.3,
            low_sigma_weight=2.0,
        )

        self.assertTrue(torch.equal(weights, torch.tensor([2.0, 2.0, 1.0, 1.0])))

    def test_low_sigma_flow_weights_validate_configuration(self) -> None:
        sigmas = torch.tensor([0.2]).view(1, 1, 1, 1, 1)

        with self.assertRaisesRegex(ValueError, "low_sigma_max"):
            low_sigma_flow_loss_weights(sigmas, 0.0, 2.0)
        with self.assertRaisesRegex(ValueError, "positive"):
            low_sigma_flow_loss_weights(sigmas, 0.3, 0.0)

    def test_clean_reconstruction_identity(self) -> None:
        generator = torch.Generator().manual_seed(7)
        clean = torch.randn(2, 4, 3, 8, 10, generator=generator)
        noise = torch.randn(2, 4, 3, 8, 10, generator=generator)
        sigmas = torch.tensor([0.2, 0.7]).view(2, 1, 1, 1, 1)
        velocity = noise - clean
        noisy = (1.0 - sigmas) * clean + sigmas * noise

        reconstructed = reconstruct_clean_latents(noisy, velocity, sigmas)

        self.assertTrue(torch.allclose(reconstructed, clean, atol=1e-6))

    def test_detail_losses_are_zero_for_identical_tensors(self) -> None:
        value = torch.randn(1, 3, 2, 6, 8)

        self.assertEqual(float(spatial_gradient_l1_loss(value, value)), 0.0)
        self.assertEqual(float(spatial_laplacian_l1_loss(value, value)), 0.0)

    def test_detail_losses_detect_spatial_blur(self) -> None:
        target = torch.zeros(1, 1, 1, 7, 7)
        target[..., 3, 3] = 1.0
        prediction = target.clone()
        prediction[..., 3, 3] = 0.5
        prediction[..., 3, 2] = 0.125
        prediction[..., 3, 4] = 0.125
        prediction[..., 2, 3] = 0.125
        prediction[..., 4, 3] = 0.125

        self.assertGreater(float(spatial_gradient_l1_loss(prediction, target)), 0.0)
        self.assertGreater(float(spatial_laplacian_l1_loss(prediction, target)), 0.0)


if __name__ == "__main__":
    unittest.main()
