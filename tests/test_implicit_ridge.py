"""Independent dense primal, adjoint, JVP and mixed derivative checks."""

import pytest
import torch

from tactomo import BlockSource, ExecutionConfig, TensorLinearSystem
from tactomo.acceleration import partition
from tactomo.solvers import cgls, ridge


class Matrix(TensorLinearSystem):
    layout = "BHW"
    image_shape = (2, 3)
    measurement_layout = "BN"
    measurement_shape = (9,)

    def __init__(self, matrix, *, differentiable=True):
        super().__init__()
        self.register_buffer("matrix", matrix)
        self.device = matrix.device
        self.is_complex = matrix.is_complex()
        self.execution = ExecutionConfig(device=self.device, differentiable=differentiable)

    def simulate(self, image):
        return image.flatten(-2) @ self.matrix.T

    def adjoint(self, data):
        return (data @ self.matrix.conj()).reshape(-1, *self.image_shape)


def _reference(matrix, y, weights, prior, lam):
    rhs = (torch.where(weights > 0, y, 0) * weights) @ matrix.conj() + lam * prior.flatten(-2)
    normal = matrix.mH @ (weights[..., None] * matrix)
    normal = normal + lam * torch.eye(6, device=matrix.device, dtype=matrix.dtype)
    return torch.linalg.solve(normal, rhs.unsqueeze(-1)).reshape(prior.shape)


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("streamed", [False, True])
def test_ridge_primal_derivatives_and_mask(dtype, device, streamed):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(11)
    matrix = torch.randn(9, 6, dtype=dtype, device=device)
    model = Matrix(matrix)
    y = torch.randn(3, 9, dtype=dtype, device=device)
    weights = torch.rand(3, 9, dtype=torch.float64, device=device)
    weights[0, ::3] = 0
    weights[1] = 0
    y = y.masked_fill(weights == 0, torch.nan).requires_grad_(not streamed)
    prior = torch.randn(3, 2, 3, dtype=dtype, device=device, requires_grad=True)
    lam = torch.tensor(0.7, dtype=torch.float64, device=device, requires_grad=True)
    inputs = (prior, lam) if streamed else (y, prior, lam)
    expected = _reference(matrix, y, weights, prior, lam)
    if streamed:
        model = partition(model, axis="B", chunk_size=1, prefetch=True)
        counts = []

        def read(key):
            counts.append(key)
            return y_cpu[key]

        y_cpu = y.cpu()
        data = BlockSource(y.shape, read, dtype=dtype)
        weights = BlockSource.from_array(weights.cpu())
    else:
        data = y
    result = ridge(model, data, prior=prior, regularization=lam, weights=weights, tolerance=1e-10)
    torch.testing.assert_close(result, expected, atol=1e-9, rtol=1e-9)

    def derivatives(image):
        grad = torch.autograd.grad(image.abs().square().sum(), inputs, create_graph=True)
        second = torch.autograd.grad(grad[-1], inputs)
        return grad + second

    for actual, target in zip(derivatives(result), derivatives(expected)):
        torch.testing.assert_close(actual, target, atol=1e-8, rtol=1e-8)
    if streamed:
        assert len(counts) == 3
        x, info = cgls(model, data, weights=weights, regularization=0.7, max_iterations=10,
                        return_info=True, tolerance=1e-9)
        ref = _reference(matrix, y, weights[()].to(device), torch.zeros_like(prior), lam)
        torch.testing.assert_close(x, ref, atol=1e-8, rtol=1e-8)
        assert bool(info.converged.all()) and info.iterations[1] == 0
        assert len(counts) == 6


def test_implicit_gradcheck_and_jvp():
    torch.manual_seed(36)
    model = Matrix(torch.randn(9, 6, dtype=torch.float64))
    y = torch.randn(1, 9, dtype=torch.float64, requires_grad=True)
    prior = torch.randn(1, 2, 3, dtype=torch.float64, requires_grad=True)
    lam = torch.tensor(1.3, dtype=torch.float64, requires_grad=True)

    def function(data, center, weight):
        return ridge(model, data, prior=center, regularization=weight, tolerance=1e-11)

    assert torch.autograd.gradcheck(function, (y, prior, lam), check_forward_ad=True, fast_mode=True)
    tangent = torch.func.jvp(lambda center: function(y, center, lam), (prior,), (torch.ones_like(prior),))[1]
    expected = function(torch.zeros_like(y), torch.ones_like(prior), lam)
    torch.testing.assert_close(tangent, expected)


def test_implicit_checks_convergence_in_both_directions():
    torch.manual_seed(63)
    model = Matrix(torch.randn(9, 6, dtype=torch.float64))
    y = torch.randn(1, 9, dtype=torch.float64, requires_grad=True)
    with pytest.raises(RuntimeError, match="residual"):
        ridge(model, y, regularization=1.0, max_iterations=1)
    result = ridge(model, y * 0, regularization=1.0, max_iterations=1)
    with pytest.raises(RuntimeError, match="residual"):
        result.sum().backward()
    for weight in (-0.1, True, 0., torch.tensor(float("inf")), torch.ones(2)):
        with pytest.raises((TypeError, ValueError)):
            ridge(model, y, regularization=weight)
    with pytest.raises(ValueError, match="tolerance"):
        ridge(model, y, regularization=1., tolerance=0.)
    assert not ridge(Matrix(model.matrix, differentiable=False), y, regularization=1.).requires_grad
    empty = ridge(model, y[:0], regularization=1.)
    assert empty.shape == (0, 2, 3)


@pytest.mark.parametrize("streamed", [True, False])
def test_implicit_fixed_input_mutation(streamed):
    system = Matrix(torch.randn(9, 6))
    prior = torch.randn(2, 2, 3, requires_grad=True)
    y = torch.randn(2, 9)
    weights = torch.ones(2, 9)
    if streamed:
        system = partition(system, axis="B", chunk_size=1)
        y = BlockSource.from_array(y)
    image = ridge(system, y, prior=prior, regularization=10., weights=weights)
    if streamed:
        weights.add_(1)
    else:
        system.matrix.mul_(2)
    with pytest.raises(RuntimeError, match="modified|version"):
        image.sum().backward()
    with pytest.raises(ValueError, match="fixed weights"):
        torch.func.jvp(lambda w: ridge(system, y, regularization=10., weights=w), (weights,), (weights,))
