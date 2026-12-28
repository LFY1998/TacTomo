import math

import numpy as np
import pytest
import torch

from tactomo.tools.metrics import psnr, rmse

_DEVICES = [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
]


def test_numpy_rmse_psnr_use_explicit_range_and_promote_integer_inputs():
    truth = np.array([0, 255], dtype=np.uint8)
    estimate = np.array([255, 0], dtype=np.uint8)
    assert rmse(truth, estimate) == 255
    assert psnr(truth, estimate, data_range=255) == pytest.approx(0.0, abs=2e-6)
    assert math.isinf(psnr(truth, truth, data_range=255))


def test_complex_rmse_retains_precision_and_autograd():
    truth = torch.tensor([0.0, 0.0], dtype=torch.float64)
    estimate = torch.tensor([3 + 4j, 1 + 2j], dtype=torch.complex128, requires_grad=True)
    metric = rmse(truth, estimate)
    torch.testing.assert_close(metric, torch.tensor(math.sqrt(15.0), dtype=torch.float64))
    metric.backward()
    torch.testing.assert_close(estimate.grad, estimate.detach() / (2 * metric.detach()))


@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64, torch.float64])
@pytest.mark.parametrize("device", _DEVICES)
def test_rmse_extreme_scales_and_exact_match_gradients(dtype, device):
    for amplitude in (0.0, 1e-30, 1e20):
        estimate = torch.full((12,), amplitude, device=device, dtype=dtype, requires_grad=True)
        truth = torch.zeros_like(estimate)
        value = rmse(truth, estimate)
        assert value.item() == pytest.approx(amplitude, rel=1e-6, abs=0)
        gradient, = torch.autograd.grad(value, estimate)
        expected = torch.full_like(estimate, 1 / estimate.numel() if amplitude else 0)
        torch.testing.assert_close(gradient, expected, atol=1e-7, rtol=1e-6)
        if amplitude == 0:
            score = psnr(truth, estimate, data_range=1)
            assert score.isposinf()
            torch.testing.assert_close(torch.autograd.grad(score, estimate)[0], expected)


@pytest.mark.parametrize("device", _DEVICES)
def test_volume_rmse_matches_double_precision_reference(device):
    volume = torch.randn((128, 128, 128), generator=torch.Generator().manual_seed(42)).to(device)
    reference = volume.double().square().mean().sqrt().float()
    torch.testing.assert_close(rmse(torch.zeros_like(volume), volume), reference, rtol=3e-7, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex64])
@pytest.mark.parametrize("device", _DEVICES)
def test_representable_rmse_when_one_difference_exceeds_dtype_range(dtype, device):
    limit = torch.finfo(dtype).max
    truth = torch.zeros(16, device=device, dtype=dtype)
    truth[0] = -limit
    estimate = (-truth).requires_grad_()
    value = rmse(truth, estimate)
    torch.testing.assert_close(value, value.new_tensor(limit / 2), rtol=1e-6, atol=0)
    assert psnr(truth, estimate, data_range=limit).item() == pytest.approx(20 * math.log10(2), abs=1e-4)
    expected = torch.zeros_like(estimate)
    expected[0] = 0.25
    torch.testing.assert_close(torch.autograd.grad(value, estimate)[0], expected)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype, count, direction", [(np.int64, 2**60 + 1, -1), (np.uint64, 2**64 - 1, 1)])
def test_mixed_counts_and_floating_estimates_preserve_single_count_gradients(device, dtype, count, direction):
    truth = np.array([count], dtype=dtype)
    estimate = torch.tensor([float(count)], device=device, dtype=torch.float64, requires_grad=True)
    for reference, prediction in ((truth, estimate), (estimate, truth)):
        value = rmse(reference, prediction)
        torch.testing.assert_close(value, estimate.new_tensor(1.0))
        torch.testing.assert_close(torch.autograd.grad(value, estimate)[0], estimate.new_tensor([direction]))


@pytest.mark.parametrize("dtype, count", [
    (np.int32, 2**24), (np.int64, 2**60 - 1), (np.uint64, 2**63 - 1),
])
def test_high_count_images_preserve_single_count_differences(dtype, count):
    assert rmse(np.array([count], dtype=dtype), np.array([count + 1], dtype=dtype)) == 1


@pytest.mark.parametrize("shape", [(2, 1), (0,)])
def test_rmse_does_not_broadcast_or_reduce_empty_inputs(shape):
    with pytest.raises(ValueError, match="equal, nonempty"):
        rmse(np.ones((2,)), np.ones(shape))
    with pytest.raises(ValueError, match="equal, nonempty"):
        rmse(torch.empty((0,)), torch.empty((0,)))


@pytest.mark.parametrize("data_range", [0, -1, float("inf"), float("nan"), True])
def test_psnr_validates_data_range(data_range):
    with pytest.raises(ValueError, match="data_range"):
        psnr(torch.ones(1), torch.ones(1), data_range=data_range)
