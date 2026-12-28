"""Independent convex references for the matrix-free regularized solvers."""

import math

import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig, TensorLinearSystem
from tactomo.ct import CTSimulator, ParallelBeamGeometry
from tactomo.mri import CartesianMRI
from tactomo.solvers import FISTA, L1, PDHG, TV, SolveInfo, WeightedLeastSquares, solve
from tactomo.solvers._regularization import gradient, gradient_adjoint


_DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"))]


class _Matrix(TensorLinearSystem):
    """A library-external batch of linear systems with different input and output ranks."""

    image_shape = (2, 3)
    layout = "BCHW"
    measurement_layout = "BCN"

    def __init__(self, matrix, *, differentiable=True, output="torch"):
        super().__init__()
        self.register_buffer("matrix", matrix)
        self.is_complex = matrix.is_complex()
        self.measurement_shape = (matrix.shape[0],)
        self.device = matrix.device
        self.execution = ExecutionConfig(device=self.device, differentiable=differentiable, output=output)

    def simulate(self, image):
        return image.flatten(-2) @ self.matrix.T

    def adjoint(self, measurements):
        return (measurements @ self.matrix.conj()).unflatten(-1, self.image_shape)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
@pytest.mark.parametrize("shape", [(5,), (2, 4), (2, 1, 3)])
def test_difference_and_adjoint(device, dtype, shape):
    torch.manual_seed(1)
    x = torch.randn(2, 4, *shape, dtype=dtype, device=device)
    p = torch.randn(*x.shape, len(shape), dtype=dtype, device=device)
    spacing = (0.5, 1.2, 4.0)[:len(shape)]
    lhs = (gradient(x, spacing).conj() * p).sum()
    rhs = (x.conj() * gradient_adjoint(p, spacing)).sum()
    torch.testing.assert_close(lhs, rhs)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
@pytest.mark.parametrize("method", [PDHG, FISTA])
def test_weighted_l1_masked_soft_threshold_and_gradient(device, dtype, method):
    model = _Matrix(torch.eye(6, device=device, dtype=dtype))
    weights = torch.tensor([[0., 1., 0., 1., 0., 1.], [0.] * 6, [1.] * 6], dtype=torch.float64, device=device)
    generator = torch.Generator().manual_seed(290)
    y = torch.randn((2, 3, 6), dtype=dtype, generator=generator).to(device)
    y = torch.where(weights > 0, y, torch.nan).requires_grad_()
    weights.requires_grad_()
    alg = method(iterations=85 if method is PDHG else 2, operator_norm=1.)
    output, info = solve(model, y, algorithm=alg, fidelity=WeightedLeastSquares(weights),
                          regularizer=L1(0.25), return_info=True)
    active = torch.where(weights > 0, y, 0)
    reference = torch.sgn(active) * (active.abs() - 0.25).clamp_min(0)
    torch.testing.assert_close(output.flatten(-2), reference, atol=1e-10, rtol=1e-10)
    assert isinstance(info, SolveInfo)
    for value in info:
        assert value.shape == (2, 3) and value.device == y.device and not value.requires_grad
    torch.testing.assert_close(info.data_fidelity, 0.5 * (reference - active).abs().square().sum(-1))
    torch.testing.assert_close(info.regularization, 0.25 * reference.abs().sum(-1))
    torch.testing.assert_close(info.objective, info.data_fidelity + info.regularization)
    grad, weight_grad = torch.autograd.grad(output.abs().square().sum(), (y, weights), allow_unused=True)
    assert weight_grad is None and (grad[weights.expand_as(y) == 0] == 0).all()
    torch.testing.assert_close(grad, 2 * reference, atol=2e-8, rtol=2e-8)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_isotropic_tv_analytical_optimum(device, dtype):
    # Build observations that satisfy the stationarity equations exactly at
    # a known nonconstant image. The TV derivative uses independent slices.
    model = _Matrix(torch.eye(6, dtype=dtype, device=device))
    truth = torch.tensor([[[[0.5, 1.2, 3.1], [0.8, 4.1, 2.2]]]], dtype=dtype, device=device)
    if truth.is_complex():
        truth = truth * torch.exp(1j * truth.real)
    truth.requires_grad_()
    dy = torch.nn.functional.pad((truth[..., 1:, :] - truth[..., :-1, :]) / 0.7, (0, 0, 0, 1))
    dx = torch.nn.functional.pad((truth[..., 1:] - truth[..., :-1]) / 1.5, (0, 1))
    tv = 0.3 * torch.linalg.vector_norm(torch.stack((dx, dy)), dim=0).sum()
    measurement = (truth.detach() + torch.autograd.grad(tv, truth)[0]).flatten(-2)
    result, info = solve(model, measurement, algorithm=PDHG(300, operator_norm=1),
                          regularizer=TV(0.3, spacing=(0.7, 1.5)), return_info=True)
    torch.testing.assert_close(result, truth, atol=2e-7, rtol=2e-7)
    torch.testing.assert_close(info.regularization.squeeze(), tv, atol=2e-7, rtol=2e-7)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("method", [PDHG, FISTA])
def test_nonnegative_warm_start_and_zero_data(device, method):
    model = _Matrix(torch.eye(6, dtype=torch.float64, device=device))
    x = torch.linspace(-1, 1, 6, dtype=torch.float64).reshape(1, 1, 2, 3).requires_grad_()
    data = torch.full((1, 1, 6), torch.nan, dtype=x.dtype, requires_grad=True)
    result = solve(model, data, initial=x, algorithm=method(1, nonnegative=True),
                   fidelity=WeightedLeastSquares(torch.tensor(False)))
    torch.testing.assert_close(result, x.clamp_min(0))
    dx, dy = torch.autograd.grad(result.sum(), (x, data))
    torch.testing.assert_close(dx, (x > 0).double())
    assert torch.count_nonzero(dy) == 0
    assert data.isnan().all()


@pytest.mark.parametrize("method,penalty", [(PDHG, TV(0.23)), (FISTA, L1(0.02))])
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_unrolled_gradient_warm_start_checkpoint_gradcheck(dtype, method, penalty):
    torch.manual_seed(332)
    model = _Matrix(torch.randn(7, 6, dtype=dtype) / 4)
    x = torch.randn(1, 1, 2, 3, dtype=dtype, requires_grad=True)
    y = torch.randn(1, 1, 7, dtype=dtype, requires_grad=True)
    options = dict(algorithm=method(5, operator_norm=2), regularizer=penalty)

    def loss(y, x, interval=None):
        result = solve(model, y, initial=x, checkpoint_interval=interval, **options)
        return result.abs().square().sum()

    assert torch.autograd.gradcheck(loss, (y, x))
    expected = torch.autograd.grad(loss(y, x), (y, x))
    actual = torch.autograd.grad(loss(y, x, 2), (y, x))
    torch.testing.assert_close(actual, expected)
    assert all(v.abs().max() > 0 for v in actual)


@pytest.mark.parametrize("device", _DEVICES)
def test_masked_ct_training_and_reproducibility(device):
    system = CTSimulator(ParallelBeamGeometry((9, 12), 19, 22), layout="BHW",
                         execution=ExecutionConfig(device=device, differentiable=True))
    image = torch.zeros(2, 9, 12)
    image[0, 2:7, 3:6] = 1
    image[1, 4:8, 2:9] = 1
    data = system(image)
    valid = torch.arange(22) % 7 != 0
    y = data.masked_fill(~valid, torch.nan).requires_grad_()
    options = dict(algorithm=PDHG(18, nonnegative=True), regularizer=TV(.1),
                   fidelity=WeightedLeastSquares(valid), return_info=True)
    rng = torch.get_rng_state()
    result, report = solve(system, y, checkpoint_interval=4, **options)
    assert torch.equal(torch.get_rng_state(), rng)
    assert report.objective.shape == (2,)
    assert (result >= 0).all() and (result-image).norm() < image.norm() / 2
    gradient, = torch.autograd.grad(result.square().sum(), y)
    assert torch.isfinite(gradient).all() and gradient.abs().max() > 0
    assert not gradient[..., ~valid].any()
    assert result.device == y.device
    one, single = solve(system, y[:1], **options)
    torch.testing.assert_close(one, result[:1], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(single.operator_norm, report.operator_norm[:1])


@pytest.mark.parametrize("device", _DEVICES)
def test_complex_multicoil_and_empty_batch(device):
    sensitivities = np.ones((2, 3, 4), np.complex128)
    model = CartesianMRI((3, 4), coil_sensitivities=sensitivities,
                         execution=ExecutionConfig(device=device, differentiable=True))
    x = np.arange(24, dtype=np.float32).reshape(2, 1, 3, 4)
    y = model(x)
    fidelity = WeightedLeastSquares(np.array([0., 1.])[:, None, None])
    result = solve(model, y.cpu().numpy(), algorithm=FISTA(1, operator_norm=1), fidelity=fidelity)
    torch.testing.assert_close(result, torch.as_tensor(x, device=device, dtype=torch.complex128))
    empty = y[:0].requires_grad_()
    out, info = solve(model, empty, regularizer=TV(0.1), return_info=True)
    assert out.shape == (0, 1, 3, 4) and info.objective.shape == (0, 1)
    assert torch.autograd.grad(out.real.sum(), empty)[0].shape == empty.shape


def test_power_underestimate_retries_but_explicit_bound_rejects():
    matrix = torch.eye(6, dtype=torch.float64)
    matrix[0, 0] = 3
    model = _Matrix(matrix)
    y = torch.zeros(1, 1, 6, dtype=torch.float64)
    y[..., 0] = 3
    result, info = solve(model, y, algorithm=FISTA(30, power_iterations=1), return_info=True)
    assert info.operator_norm.item() >= 3
    torch.testing.assert_close(result[..., 0, 0], torch.ones(1, 1, dtype=torch.float64))
    with pytest.raises(ValueError, match="operator_norm"):
        solve(model, y, algorithm=PDHG(5, operator_norm=1))


def test_no_grad_policy_and_option_errors():
    model = _Matrix(torch.eye(6), differentiable=False)
    y = torch.ones(1, 1, 6, requires_grad=True)
    initial = torch.ones(1, 1, 2, 3, requires_grad=True)
    assert not solve(model, y, initial=initial, algorithm=FISTA(2)).requires_grad
    for constructor in (lambda: PDHG(0), lambda: PDHG(True), lambda: FISTA(power_iterations=-2),
                        lambda: FISTA(operator_norm=math.inf), lambda: PDHG(nonnegative=1),
                        lambda: L1(math.nan), lambda: TV(-1.), lambda: TV(0.1, (2., 0.))):
        with pytest.raises((TypeError, ValueError)):
            constructor()
    for options in (dict(algorithm=FISTA(), regularizer=TV(1.)), dict(algorithm="foo"),
                    dict(fidelity=torch.ones(6)), dict(regularizer=torch.ones(1)),
                    dict(regularizer=TV(1, (1.,))), dict(initial=torch.zeros(2, 3)),
                    dict(initial=initial * math.inf), dict(return_info=2), dict(checkpoint_interval=False),
                    dict(fidelity=WeightedLeastSquares(torch.ones(12))),
                    dict(fidelity=WeightedLeastSquares(torch.tensor(-1)))):
        with pytest.raises((TypeError, ValueError)):
            solve(model, y, **options)
    with pytest.raises(ValueError, match="finite"):
        solve(model, y * torch.inf)
    with pytest.raises(ValueError, match="nonnegative"):
        solve(_Matrix(torch.eye(6, dtype=torch.complex64)), y, algorithm=PDHG(nonnegative=True))
    with pytest.raises(ValueError, match="output"):
        solve(_Matrix(torch.eye(6), differentiable=False, output="numpy"), y)
    with pytest.raises(TypeError, match="TensorLinearSystem"):
        solve(torch.nn.Identity(), y)


@pytest.mark.parametrize("gain", [1e-23, 1e23])
def test_extreme_units_and_gradient(gain):
    model = _Matrix(torch.eye(6, dtype=torch.complex64) * gain)
    data = torch.ones(1, 1, 6, dtype=torch.complex64, requires_grad=True)
    image = solve(model, data, algorithm=FISTA(18))
    grad, = torch.autograd.grad(image.real.sum(), data)
    torch.testing.assert_close(image.flatten(-2) * gain, data, rtol=1e-5, atol=0)
    torch.testing.assert_close(grad * gain, data, rtol=1e-5, atol=0)


def test_tiny_positive_double_precision_weight_cannot_silently_mask_missing_data():
    model = _Matrix(torch.eye(6))
    data = torch.full((1, 1, 6), torch.nan)
    with pytest.raises(ValueError, match="weights"):
        solve(model, data, fidelity=WeightedLeastSquares(torch.tensor(1e-100, dtype=torch.float64)))
