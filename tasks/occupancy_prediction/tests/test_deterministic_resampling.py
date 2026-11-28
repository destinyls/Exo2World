import pytest
import torch
import torch.nn.functional as F

from tasks.occupancy_prediction.common.deterministic_resampling import grid_sample, interpolate, resampling_diagnosis


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("align", [False, True])
@pytest.mark.parametrize("padding", ["zeros", "border"])
def test_grid_native_values_and_both_gradients(ndim, align, padding):
    torch.manual_seed(72)
    image = torch.randn((2, 3) + (3,) * ndim, dtype=torch.double, requires_grad=True)
    grid = (torch.rand((2,) + (4,) * ndim + (ndim,), dtype=torch.double) * 3 - 1.5).requires_grad_()
    expected = F.grid_sample(image, grid, align_corners=align, padding_mode=padding)
    weight = torch.randn_like(expected)
    grads = torch.autograd.grad(expected, (image, grid), weight)
    actual = grid_sample(image, grid, align_corners=align, padding_mode=padding)
    actual_grads = torch.autograd.grad(actual, (image, grid), weight)
    assert torch.equal(expected, actual)
    for a, b in zip(grads, actual_grads):
        torch.testing.assert_close(a, b, rtol=2e-4, atol=1e-5)


@pytest.mark.parametrize("mode,shape", [("bilinear", (2, 3, 4, 5)), ("trilinear", (2, 3, 3, 4, 5))])
@pytest.mark.parametrize("align", [False, True])
@pytest.mark.parametrize("options", [{"scale_factor": 1.7}, {"scale_factor": .7},
                                    {"scale_factor": 1.7, "recompute_scale_factor": True}, {"size": 1}])
def test_interpolate_native_values_and_gradients(mode, shape, align, options):
    torch.manual_seed(8)
    image = torch.randn(shape, dtype=torch.double, requires_grad=True)
    expected = F.interpolate(image, mode=mode, align_corners=align, **options)
    weight = torch.randn_like(expected)
    grad = torch.autograd.grad(expected, image, weight)[0]
    actual = interpolate(image, mode=mode, align_corners=align, **options)
    actual_grad = torch.autograd.grad(actual, image, weight)[0]
    assert torch.equal(expected, actual)
    torch.testing.assert_close(grad, actual_grad, rtol=2e-4, atol=1e-5)


def test_context_is_explicit_restored_and_supports_checkpoint_recomputation():
    from torch.utils.checkpoint import checkpoint
    native_grid, native_interpolate = F.grid_sample, F.interpolate
    previous = torch.are_deterministic_algorithms_enabled()
    image = torch.randn(1, 2, 3, 4, requires_grad=True)
    with resampling_diagnosis(False):
        assert F.grid_sample is native_grid
    with resampling_diagnosis(True) as counts:
        assert torch.are_deterministic_algorithms_enabled()
        result = checkpoint(lambda x: F.interpolate(x, scale_factor=2., mode="bilinear"),
                            image, use_reentrant=True)
        result.sum().backward()
        assert counts["interpolate"] == 2
        assert image.grad is not None
        with pytest.raises(RuntimeError, match="already installed"):
            with resampling_diagnosis(True):
                pass
    assert F.grid_sample is native_grid and F.interpolate is native_interpolate
    assert torch.are_deterministic_algorithms_enabled() == previous


def test_grid_rejects_unsupported_and_nonfinite():
    image = torch.ones(1, 1, 3, 3, requires_grad=True)
    grid = torch.zeros(1, 1, 1, 2)
    with pytest.raises(ValueError, match="zeros/border"):
        grid_sample(image, grid, padding_mode="reflection")
    with pytest.raises(ValueError, match="Non-finite"):
        grid_sample(image, grid.fill_(float("nan")))


def test_fused_is_explicit_accelerator_only():
    with pytest.raises(ValueError, match="explicit"):
        with resampling_diagnosis(False, fused=True):
            pass
    image = torch.ones(1, 1, 3, 3, requires_grad=True)
    grid = torch.zeros(1, 1, 1, 2)
    with resampling_diagnosis(True, fused=True):
        with pytest.raises(ValueError, match="accelerator FP32"):
            grid_sample(image, grid).sum().backward()


def test_bilinear_native_dispatch_and_invalid_sizes(monkeypatch):
    from tasks.occupancy_prediction.common import deterministic_resampling as module
    image = torch.randn(1, 2, 4, 5, requires_grad=True)
    expected = F.interpolate(image, scale_factor=1.7, mode="bilinear", align_corners=False)
    native = module._INTERPOLATE

    def reject_decomposition(*args, **kwargs):
        raise AssertionError("Bilinear forward must retain the native ATen dispatch")

    with resampling_diagnosis(True):
        monkeypatch.setattr(module, "_INTERPOLATE", reject_decomposition)
        assert torch.equal(expected, interpolate(image, scale_factor=1.7, mode="bilinear"))
        with torch.no_grad():
            assert torch.equal(expected, interpolate(image, scale_factor=1.7, mode="bilinear"))
        monkeypatch.setattr(module, "_INTERPOLATE", native)
    with pytest.raises(ValueError):
        interpolate(image, size=2, scale_factor=1.7, mode="bilinear")
