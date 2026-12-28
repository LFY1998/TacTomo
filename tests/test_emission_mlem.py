"""Poisson reconstruction with missing measurements and known background."""

import math

import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.pet import PETTimeOfFlight, RingGeometry, RingPET
from tactomo.spect import ParallelHoleGeometry, ParallelHoleSPECT


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return torch.device(request.param)


@pytest.mark.parametrize("modality", ["pet", "tof", "spect"])
def test_missing_bins_change_sensitivity_and_have_zero_gradient(modality, device):
    execution = ExecutionConfig(device=device, differentiable=True)
    # Two measurements of one pixel with different exposures. Splitting
    # the centered TOF response at zero gives exactly half the mass per bin.
    if modality == "spect":
        geometry = ParallelHoleGeometry((1, 1), 1, 1.0, (0.0, math.pi), dwell_time=(1.0, 2.0))
        scanner = ParallelHoleSPECT(geometry, execution=execution)
        coefficients = [[1.0], [2.0]]
    else:
        geometry = RingGeometry((1, 1), 4, 2.0, detector_pairs=((0, 2), (1, 3)))
        tof = PETTimeOfFlight((-math.inf, 0.0, math.inf), 100.0) if modality == "tof" else None
        scanner = RingPET(geometry, sensitivity=(1.0, 2.0), tof=tof, execution=execution)
        coefficients = [[0.5, 0.5], [1.0, 1.0]] if tof else [1.0, 2.0]

    exposure = torch.tensor(coefficients, device=device)
    mask = torch.ones((3, 1, *exposure.shape), dtype=torch.bool, device=device)
    mask[0, 0, 0] = False
    mask[1, 0, 1] = False
    mask[2] = False
    if modality == "tof":
        mask[0, 0, 1, 1] = False
    background = torch.where(mask, 0.5, torch.nan)
    activity = torch.tensor([3.0, 8.0], device=device).reshape(1, 2, 1, 1)
    counts = (activity.reshape(1, 2, *([1] * exposure.ndim)) * exposure + background).requires_grad_()
    estimate = scanner.reconstruct(counts, background=background, valid_mask=mask.cpu().numpy(), iterations=1)
    axes = tuple(range(2, counts.ndim))
    sensitivity = (exposure * mask).sum(dim=axes)
    weights = torch.where(mask, exposure / (exposure + 0.5), 0.0)
    expected = (counts.nan_to_num() * weights).sum(dim=axes) / sensitivity.clamp_min(0.5)
    torch.testing.assert_close(estimate[..., 0, 0], expected)
    (gradient,) = torch.autograd.grad(estimate.sum(), counts)
    expected_gradient = weights / sensitivity.clamp_min(0.5).reshape(mask.shape[:2] + (1,) * exposure.ndim)
    torch.testing.assert_close(gradient, expected_gradient.expand_as(counts))

    converged = scanner.reconstruct(counts.detach(), background=background, valid_mask=mask, iterations=20)
    torch.testing.assert_close(converged[:2], activity.expand(2, -1, -1, -1))
    torch.testing.assert_close(converged[2], torch.zeros_like(converged[2]))


def test_masked_bins_are_distinct_from_recorded_zero_counts(device):
    geometry = ParallelHoleGeometry((1, 1), 1, 1.0, (0.0, math.pi))
    scanner = ParallelHoleSPECT(geometry, layout="HW", execution=ExecutionConfig(device=device, output="numpy"))
    counts = np.array([[8.0], [0.0]], dtype=np.float32)
    mask = np.array([[True], [False]])
    np.testing.assert_allclose(scanner.reconstruct(counts, iterations=1), [[4.0]])
    np.testing.assert_allclose(scanner.reconstruct(counts, valid_mask=mask, iterations=1), [[8.0]])
    with pytest.raises(TypeError, match="Boolean"):
        scanner.reconstruct(counts, valid_mask=mask.astype(float))
    with pytest.raises(ValueError, match="broadcast"):
        scanner.reconstruct(counts, valid_mask=mask.T)
    with pytest.raises(ValueError, match="Measurements"):
        scanner.reconstruct(np.full_like(counts, np.nan), valid_mask=mask)
    with pytest.raises(ValueError, match="Background"):
        scanner.reconstruct(counts, background=np.full_like(counts, np.nan), valid_mask=mask)
