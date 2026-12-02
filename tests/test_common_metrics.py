import math

import numpy as np
import pytest
import torch

from tactomo.tools.metrics import psnr, rmse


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
