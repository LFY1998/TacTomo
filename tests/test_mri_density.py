import math

import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.mri import NonCartesianMRI
from tactomo.mri.tools import estimate_density_compensation


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return torch.device(request.param)


def _dense_gridding_matrix(trajectory, shape):
    width = 6
    beta = math.pi * math.sqrt((0.75 * width) ** 2 - 0.8)
    ky, kx = (2 * size for size in shape)
    matrix = np.zeros((len(trajectory), ky * kx))
    for row, (y, x) in enumerate(np.remainder(trajectory, 1)):
        grid_y, grid_x = y * ky, x * kx
        for iy in range(math.floor(grid_y) - 2, math.floor(grid_y) + 4):
            dy = (grid_y - iy) / 3
            kernel_y = np.i0(beta * math.sqrt(max(0, 1 - dy**2))) / np.i0(beta)
            for ix in range(math.floor(grid_x) - 2, math.floor(grid_x) + 4):
                dx = (grid_x - ix) / 3
                kernel_x = np.i0(beta * math.sqrt(max(0, 1 - dx**2))) / np.i0(beta)
                matrix[row, (iy % ky) * kx + ix % kx] += kernel_y * kernel_x
    return matrix


def test_density_compensation_matches_dense_stencils_and_reduces_density_variation(device):
    shape = (3, 7)
    points = np.array([[0, 0], [0, 0], [-0.027, 0.06], [0.1, -0.09], [0.25, 0.38], [-0.41, -0.3]])
    matrix = _dense_gridding_matrix(points, shape)
    gram = matrix @ matrix.T
    oracle = np.ones(len(points))
    initial_response = gram @ oracle
    for _ in range(10):
        oracle /= gram @ oracle
    oracle *= math.prod(shape) / oracle.sum()

    trajectory = torch.tensor(points, device=device, requires_grad=True)
    with torch.inference_mode():
        weights = estimate_density_compensation(trajectory, shape, workspace_bytes=2000)
    assert weights.device == trajectory.device and not weights.is_inference() and not weights.requires_grad
    np.testing.assert_allclose(weights.cpu().numpy(), oracle, rtol=1e-12, atol=1e-12)
    final_response = gram @ weights.cpu().numpy()
    assert np.std(final_response / final_response.mean()) < np.std(initial_response / initial_response.mean()) * 0.15
    torch.testing.assert_close(weights[0], weights[1])
    torch.testing.assert_close(weights.sum(), trajectory.new_tensor(math.prod(shape)))


def test_density_weighted_adjoint_corrects_a_repeated_center_on_a_cartesian_grid(device):
    shape = (9, 12)
    ky, kx = (torch.fft.fftshift(torch.fft.fftfreq(size, dtype=torch.float64, device=device)) for size in shape)
    trajectory = torch.cartesian_prod(ky, kx)
    # Duplicate the inner region of a complete grid to simulate a denser central readout.
    trajectory = torch.cat((trajectory, trajectory[(trajectory.abs() < 0.19).all(dim=1)].repeat(4, 1)))
    mri = NonCartesianMRI(shape, trajectory, backend="nufft", layout="HW",
                          execution=ExecutionConfig(device=device, differentiable=True))
    image = torch.zeros(shape, dtype=torch.complex128, device=device)
    image[2:6, 3:9] = 1 + 0.4j
    data = mri.simulate(image).requires_grad_()
    unweighted = mri.adjoint(data) * (math.prod(shape) / len(trajectory))
    weights = estimate_density_compensation(trajectory, shape, iterations=25)
    corrected = mri.adjoint(data * weights)
    assert (corrected - image).norm() < 0.05 * (unweighted - image).norm()
    gradient, = torch.autograd.grad(corrected.abs().square().sum(), data)
    assert torch.isfinite(gradient).all() and gradient.norm() > 0


def test_density_compensation_uses_float32_for_float16_and_validates_configuration():
    trajectory = np.array([[0.0, 0.0], [0.0, 0.0], [0.25, -0.25]], dtype=np.float16)
    weights = estimate_density_compensation(trajectory, (5, 6), iterations=4)
    assert weights.shape == (3,) and weights.dtype == torch.float32 and weights.device.type == "cpu"
    with pytest.raises(ValueError, match="iterations"):
        estimate_density_compensation(trajectory, (5, 6), iterations=0)
    with pytest.raises(ValueError, match="workspace"):
        estimate_density_compensation(trajectory, (5, 6), workspace_bytes=10)
    with pytest.raises(ValueError, match="shape"):
        estimate_density_compensation(trajectory.reshape(1, 3, 2), (5, 6))
    with pytest.raises(ValueError, match="finite"):
        estimate_density_compensation(np.full((1, 2), np.nan), (5, 6))
