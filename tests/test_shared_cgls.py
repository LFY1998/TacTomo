"""Independent matrix references for tensor-system least squares."""

import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig, ImagingSystem, TensorLinearSystem
from tactomo.ct import CGLSConfig, CTSimulator, ParallelBeamGeometry
from tactomo.mri import CartesianMRI
from tactomo.solvers import CGLSInfo, cgls


_DEVICES = [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
]


class _Matrix(TensorLinearSystem):
    """External operator with two batch axes and different sample ranks."""

    layout = "BCHW"
    image_shape = (2, 2)
    measurement_layout = "BCN"
    measurement_shape = (7,)

    def __init__(self, matrix):
        super().__init__()
        self.register_buffer("matrix", matrix)
        self.device = matrix.device
        self.execution = ExecutionConfig(device=self.device, differentiable=True)
        self.is_complex = matrix.is_complex()

    def simulate(self, image):
        return image.flatten(-2) @ self.matrix.T

    def adjoint(self, data):
        return (data @ self.matrix.conj()).unflatten(-1, self.image_shape)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_cgls_matches_independent_ridge_solution_and_gradients(device, dtype):
    generator = torch.Generator().manual_seed(241)
    matrix = torch.randn((7, 4), dtype=dtype, generator=generator).to(device)
    system = _Matrix(matrix)
    # Distinct channel masks include a channel with no usable measurements.
    weights = torch.tensor([[0.0] * 7, [0, 0.3, 0.4, 0.7, 1.1, 0, 1], [1] * 7], device=device, dtype=torch.float64)
    weights.requires_grad_()
    data = torch.randn((2, 3, 7), dtype=dtype, generator=generator).to(device)
    measured = torch.where(weights > 0, data, torch.nan).requires_grad_()
    options = dict(weights=weights, regularization=0.7, max_iterations=7, tolerance=1e-11)
    result, info = cgls(system, measured, return_info=True, **options)
    assert isinstance(info, CGLSInfo)
    for field in info:
        assert field.shape == (2, 3) and field.device == measured.device and not field.requires_grad
    assert info.converged.all() and (info.relative_normal_residual <= 1e-11).all()
    assert (info.iterations[:, 0] == 0).all() and (info.iterations[:, 1:] > 0).all()

    w = weights.detach()
    y = torch.where(w > 0, measured, 0)
    normal = matrix.mH @ (w[..., None] * matrix) + 0.7 * torch.eye(4, device=device, dtype=dtype)
    rhs = matrix.mH @ (w * y)[..., None]
    expected = torch.linalg.solve(normal, rhs).reshape_as(result)
    torch.testing.assert_close(result, expected, atol=2e-12, rtol=2e-12)
    probe = torch.randn(result.shape, dtype=dtype, generator=generator).to(device)
    expected_grad, = torch.autograd.grad(expected, measured, probe)
    grad, weight_grad = torch.autograd.grad(result, (measured, weights), probe, allow_unused=True)
    assert weight_grad is None
    torch.testing.assert_close(grad, expected_grad, atol=1e-11, rtol=1e-11)
    torch.testing.assert_close(grad[:, 0], torch.zeros_like(grad[:, 0]))
    checkpointed = cgls(system, measured, checkpoint_interval=3, **options)
    torch.testing.assert_close(checkpointed, result)
    torch.testing.assert_close(torch.autograd.grad(checkpointed, measured, probe)[0], grad)


@pytest.mark.parametrize("device", _DEVICES)
def test_stopping_is_per_image_and_tracks_relative_normal_residual(device):
    matrix = torch.eye(7, 4, dtype=torch.float64, device=device)
    matrix[1, 1] = 2
    measured = torch.zeros((1, 3, 7), dtype=matrix.dtype, device=device)
    measured[0, 1:, 0] = 1
    measured[0, 2, 1] = 1
    measured.requires_grad_()
    short, report = cgls(_Matrix(matrix), measured, return_info=True, max_iterations=1)
    assert report.iterations.tolist() == [[0, 1, 1]]
    assert report.converged.tolist() == [[True, True, False]]
    normal = (measured - short.flatten(-2) @ matrix.T) @ matrix
    ratio = normal.norm(dim=-1) / (measured @ matrix).norm(dim=-1).clamp_min(1)
    torch.testing.assert_close(report.relative_normal_residual, ratio)
    full, report = cgls(_Matrix(matrix), measured, return_info=True, max_iterations=5)
    assert report.iterations.tolist() == [[0, 1, 2]] and report.converged.all()
    torch.testing.assert_close(full[:, :2], short[:, :2])
    assert torch.isfinite(torch.autograd.grad(full.sum(), measured)[0]).all()


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("layout,batch", [("HW", ()), ("BHW", (2,)), ("BCHW", (2, 3))])
def test_ct_shared_solver_and_configured_adapter_match(device, layout, batch):
    options = dict(max_iterations=4, regularization=0.2, tolerance=0.0)
    scanner = CTSimulator(
        ParallelBeamGeometry((3, 4), 6, 9), layout=layout, reconstruction=CGLSConfig(**options),
        execution=ExecutionConfig(device=device, differentiable=True),
    )
    data = torch.randn(*batch, 6, 9, dtype=torch.float64, generator=torch.Generator().manual_seed(99))
    data.requires_grad_()
    weights = torch.linspace(0, 1, 6).reshape(6, 1)
    estimate, info = cgls(scanner, data, weights=weights, return_info=True, **options)
    reference = scanner.reconstruct(data, weights=weights)
    assert estimate.dtype == torch.float32 and estimate.device == info.iterations.device == data.device
    assert info.iterations.shape == batch
    torch.testing.assert_close(estimate, reference, rtol=5e-4, atol=1e-5)
    grad, = torch.autograd.grad(estimate.square().sum(), data)
    ref_grad, = torch.autograd.grad(reference.square().sum(), data)
    torch.testing.assert_close(grad, ref_grad, rtol=5e-4, atol=1e-5)


@pytest.mark.parametrize("device", _DEVICES)
def test_cartesian_mri_numpy_input_coils_and_empty_batch(device):
    execution = ExecutionConfig(device=device, differentiable=True)
    coils = np.ones((2, 3, 4), np.complex128) * (1 + 2j)
    scanner = CartesianMRI((3, 4), coil_sensitivities=coils, execution=execution)
    target = np.arange(24, dtype=np.float32).reshape(2, 1, 3, 4)
    data = scanner(target)
    result = cgls(scanner, data.cpu().numpy(), weights=np.array([0, 1])[:, None, None])
    assert result.device == data.device and result.dtype == torch.complex128
    torch.testing.assert_close(result, torch.as_tensor(target, device=device, dtype=result.dtype))
    empty = data[:0].requires_grad_()
    result, info = cgls(scanner, empty, return_info=True)
    assert result.shape == (0, 1, 3, 4) and info.converged.shape == (0, 1)
    assert torch.autograd.grad(result.real.sum(), empty)[0].shape == empty.shape


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("gain,penalty", [(1e-23, 0.0), (1e-12, 1e-24), (1e17, 0.0)])
def test_large_and_small_operator_units_keep_real_solution_and_gradient(device, gain, penalty):
    system = _Matrix(gain * torch.eye(7, 4, device=device))
    data = torch.ones((1, 1, 7), device=device, requires_grad=True)
    result, info = cgls(system, data, max_iterations=3, regularization=penalty, return_info=True)
    coefficient = gain / (gain**2 + penalty)
    assert info.converged.item() and info.iterations.item() == 1
    torch.testing.assert_close(result, torch.full_like(result, coefficient), rtol=1e-5, atol=0)
    gradient, = torch.autograd.grad(result.sum(), data)
    expected = torch.zeros_like(data)
    expected[..., :4] = coefficient
    torch.testing.assert_close(gradient, expected, rtol=1e-5, atol=0)


@pytest.mark.parametrize("device", _DEVICES)
def test_subnormal_complex_measurements_retain_finite_gradients(device):
    system = CartesianMRI((2, 3), layout="HW", execution=ExecutionConfig(device=device, differentiable=True))
    data = torch.full((2, 3), 1e-40, dtype=torch.complex64, device=device, requires_grad=True)
    result = cgls(system, data, max_iterations=3)
    expected = system.adjoint(data)
    torch.testing.assert_close(result, expected, atol=5e-45, rtol=0)
    gradient, = torch.autograd.grad(result.real.sum(), data)
    torch.testing.assert_close(gradient, torch.autograd.grad(expected.real.sum(), data)[0])


@pytest.mark.parametrize("device", _DEVICES)
def test_dominant_regularization_preserves_normalized_complex_solution_and_gradient(device):
    system = CartesianMRI((2, 2), layout="HW", execution=ExecutionConfig(device=device, differentiable=True))
    data = torch.ones((2, 2), dtype=torch.complex64, device=device, requires_grad=True)
    for penalty in (1e20, 1e23):
        result, info = cgls(system, data, regularization=penalty, max_iterations=3, return_info=True)
        expected = system.adjoint(data) / (1 + penalty)
        assert info.converged.item() and info.iterations.item() == 1
        torch.testing.assert_close(result, expected, atol=0, rtol=1e-5)
        gradient, = torch.autograd.grad(result.real.sum(), data)
        expected_grad, = torch.autograd.grad(expected.real.sum(), data)
        torch.testing.assert_close(gradient, expected_grad, atol=0, rtol=1e-5)


@pytest.mark.parametrize("device", _DEVICES)
def test_training_policy_and_automatic_mixed_precision(device):
    system = _Matrix(torch.eye(7, 4, device=device))
    data = torch.ones((2, 1, 7), device=device, requires_grad=True)
    with torch.autocast(device):
        result = cgls(system, data, max_iterations=2)
    assert result.requires_grad and result.dtype == torch.float32
    torch.testing.assert_close(result, torch.ones_like(result))
    system.execution = ExecutionConfig(device=device)
    assert not cgls(system, data, max_iterations=2).requires_grad


@pytest.mark.parametrize("options, error", [
    ({"max_iterations": True}, "max_iterations"), ({"regularization": -0.1}, "regularization"),
    ({"tolerance": np.nan}, "tolerance"), ({"checkpoint_interval": 0}, "checkpoint_interval"),
    ({"weights": torch.tensor([-np.inf])}, "finite"), ({"weights": torch.ones(7, 1)}, "broadcastable"),
])
def test_solver_rejects_invalid_settings(options, error):
    with pytest.raises(ValueError, match=error):
        cgls(_Matrix(torch.eye(7, 4)), torch.ones(1, 2, 7), **options)


def test_solver_rejects_nonlinear_numpy_and_malformed_operators():
    class Nonlinear(ImagingSystem):
        def simulate(self, data):
            return data.square()

    system = _Matrix(torch.eye(7, 4))
    data = torch.ones(1, 1, 7)
    with pytest.raises(TypeError, match="TensorLinearSystem"):
        cgls(Nonlinear(), data)
    with pytest.raises(TypeError, match="real"):
        cgls(system, data.to(torch.complex64))
    with pytest.raises(TypeError, match="return_info"):
        cgls(system, data, return_info=1)
    with pytest.raises(ValueError, match="positive weights"):
        cgls(system, data * torch.nan)
    system.adjoint = lambda values: values[..., :4]
    with pytest.raises(ValueError, match="adjoint must return shape"):
        cgls(system, data)
    system.execution = ExecutionConfig(device="cpu", output="numpy")
    with pytest.raises(ValueError, match="output='torch'"):
        cgls(system, data)
