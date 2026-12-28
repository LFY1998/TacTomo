"""Poisson PDHG against analytic optima, independent derivatives and count operators."""

import math

import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig, TensorLinearSystem
from tactomo.pet import PETTimeOfFlight, RingGeometry, RingPET
from tactomo.solvers import FISTA, L1, PDHG, TV, Poisson, solve
from tactomo.spect import ParallelHoleGeometry, ParallelHoleSPECT


class _Diagonal(TensorLinearSystem):
    layout = "BCHW"
    measurement_layout = "BCN"
    image_shape = (2, 3)
    measurement_shape = (6,)

    def __init__(self, device="cpu", gain=1.0):
        super().__init__()
        self.device = torch.device(device)
        self.execution = ExecutionConfig(device=device, differentiable=True)
        self.gain = gain

    def simulate(self, image):
        return image.flatten(-2) * self.gain

    def adjoint(self, counts):
        return counts.unflatten(-1, self.image_shape) * self.gain


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return torch.device(request.param)


def test_poisson_weighted_l1_closed_form_and_gradient(device):
    model = _Diagonal(device)
    weights = torch.tensor([[1., 0.5, 0.75, 1.5, 2., 0.], [0.] * 6], device=device, dtype=torch.float64)
    background = torch.where(weights > 0, 0.2, torch.nan).double().requires_grad_()
    data = torch.tensor([2., 3., 5., 0., 1., 4.], dtype=weights.dtype, device=device)
    counts = torch.where(weights > 0, data, torch.nan)[None].requires_grad_()
    weights.requires_grad_()
    x, info = solve(model, counts, algorithm=PDHG(150, nonnegative=True), fidelity=Poisson(background, weights),
                    regularizer=L1(0.2), return_info=True)
    # With A=I, stationarity of the positive part gives x + b = y w / (w + lambda).
    expected = (data * weights / (weights + 0.2) - background.nan_to_num()).clamp_min(0)
    torch.testing.assert_close(x[0].flatten(-2), expected, atol=1e-8, rtol=1e-8)
    rate = expected + background.nan_to_num()
    kl = rate - data + torch.xlogy(data, data / rate.clamp_min(0.01))
    torch.testing.assert_close(info.data_fidelity[0], (weights * kl).sum(-1))
    torch.testing.assert_close(info.regularization[0], expected.sum(-1) * 0.2)
    torch.testing.assert_close(info.objective, info.regularization + info.data_fidelity)
    assert all(value.shape == (1, 2) and not value.requires_grad for value in info)
    dy, db, dw = torch.autograd.grad(x.sum(), (counts, background, weights), allow_unused=True)
    assert db is None and dw is None
    torch.testing.assert_close(dy[0], (expected > 0) * weights / (weights + 0.2), atol=1e-7, rtol=1e-7)
    assert not dy[0][weights == 0].count_nonzero() and counts.isnan().any()


def test_tv_constructed_solution_and_known_background(device):
    model = _Diagonal(device)
    x = torch.tensor([[[[0.5, 1.2, 3.1], [0.8, 4.1, 2.2]]]], dtype=torch.float64, device=device, requires_grad=True)
    dy = torch.nn.functional.pad((x[..., 1:, :] - x[..., :-1, :]) / 0.7, (0, 0, 0, 1))
    dx = torch.nn.functional.pad((x[..., 1:] - x[..., :-1]) / 1.5, (0, 1))
    penalty = 0.1 * torch.linalg.vector_norm(torch.stack((dx, dy)), dim=0).sum()
    # gradient KL = 1 - y / (x + b). Choose counts to cancel the TV gradient.
    counts = ((x.detach() + 0.3) * (1 + torch.autograd.grad(penalty, x)[0])).flatten(-2)
    result, info = solve(model, counts, algorithm=PDHG(250, operator_norm=1, nonnegative=True),
                         fidelity=Poisson(0.3), regularizer=TV(0.1, spacing=(0.7, 1.5)), return_info=True)
    torch.testing.assert_close(result, x, atol=1e-7, rtol=1e-7)
    torch.testing.assert_close(info.regularization.squeeze(), penalty)


@pytest.mark.parametrize("kind", ["pet", "tof", "spect"])
def test_masked_count_operators_and_gradients(device, kind):
    execution = ExecutionConfig(device=device, differentiable=True)
    if kind == "spect":
        geometry = ParallelHoleGeometry((1, 1), 1, 1., (0., math.pi), dwell_time=(1., 2.))
        model = ParallelHoleSPECT(geometry, execution=execution)
    else:
        geometry = RingGeometry((1, 1), 4, 2., detector_pairs=((0, 2), (1, 3)))
        tof = PETTimeOfFlight((-math.inf, 0., math.inf), 100.) if kind == "tof" else None
        model = RingPET(geometry, sensitivity=(1., 2.), tof=tof, execution=execution)
    expected = torch.tensor([1., 9.], device=device).reshape(2, 1, 1, 1)
    counts = model(expected) + 0.5
    mask = torch.ones_like(counts, dtype=torch.bool)
    mask[0, 0, 0] = False
    mask[1, 0, 1] = False
    y = counts.masked_fill(~mask, torch.nan).requires_grad_()
    x = solve(model, y, algorithm=PDHG(65, nonnegative=True), fidelity=Poisson(0.5, mask.cpu().numpy()))
    torch.testing.assert_close(x, expected, atol=2e-5, rtol=2e-5)
    dy, = torch.autograd.grad(x.sum(), y)
    assert not dy[~mask].count_nonzero() and torch.isfinite(dy).all() and (dy[mask] > 0).all()


def test_unrolled_derivatives_and_checkpoint():
    model = _Diagonal()
    y = torch.linspace(2., 5., 6, dtype=torch.float64, requires_grad=True).view(1, 1, 6)
    x = torch.linspace(3., 2., 6, dtype=torch.float64, requires_grad=True).view(1, 1, 2, 3)

    def loss(y, x, interval=None):
        image = solve(model, y, algorithm=PDHG(5, operator_norm=1., nonnegative=True), initial=x,
                      fidelity=Poisson(0.2), regularizer=TV(0.07), checkpoint_interval=interval)
        return image.square().mean()

    assert torch.autograd.gradcheck(loss, (y, x))
    assert torch.autograd.gradgradcheck(loss, (y, x))
    expected = torch.autograd.grad(loss(y, x), (y, x))
    actual = torch.autograd.grad(loss(y, x, 2), (y, x))
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("gain", [1e-22, 1e22])
def test_count_scaling_extreme_operator_gain_and_gradient(gain):
    model = _Diagonal(gain=gain)
    counts = torch.tensor([1., 1e6]).reshape(2, 1, 1).expand(2, 1, 6).requires_grad_()
    result = solve(model, counts, algorithm=PDHG(45, nonnegative=True), fidelity=Poisson())
    torch.testing.assert_close(model(result), counts, rtol=2e-5, atol=0)
    dy, = torch.autograd.grad(result.sum(), counts)
    torch.testing.assert_close(gain * dy, torch.ones_like(dy), rtol=2e-5, atol=0)


def test_zero_counts_differ_from_missing_and_have_finite_gradients():
    model = _Diagonal()
    counts = torch.zeros(1, 1, 6, dtype=torch.float64, requires_grad=True)
    weights = torch.tensor([1., 0., 1., 0., 1., 0.])
    initial = torch.full((1, 1, 2, 3), 4 / 3, dtype=counts.dtype)
    x, info = solve(model, counts, initial=initial, algorithm=PDHG(1, operator_norm=1, nonnegative=True),
                    fidelity=Poisson(weights=weights), return_info=True)
    torch.testing.assert_close(x, initial - weights.reshape_as(initial))
    torch.testing.assert_close(info.data_fidelity, (model(x) * weights).sum(-1))
    dy, = torch.autograd.grad(x.sum(), counts)
    assert torch.isfinite(dy).all() and not dy[..., 1::2].count_nonzero()


def test_validation_empty_batches_and_invalid_rates():
    model = _Diagonal()
    algorithm = PDHG(3, nonnegative=True)
    counts = torch.ones(1, 1, 6)
    for bad in (FISTA(nonnegative=True), PDHG()):
        with pytest.raises(ValueError, match="PDHG"):
            solve(model, counts, algorithm=bad, fidelity=Poisson())
    for bad in (Poisson(-1.), Poisson(np.ones(8)), Poisson(weights=torch.tensor(-1.))):
        with pytest.raises(ValueError):
            solve(model, counts, algorithm=algorithm, fidelity=bad)
    with pytest.raises(ValueError, match="Counts"):
        solve(model, -counts, algorithm=algorithm, fidelity=Poisson())
    with pytest.raises(ValueError, match="Poisson"):
        solve(_Diagonal(gain=0.), counts, algorithm=algorithm, fidelity=Poisson())
    empty = counts[:0].requires_grad_()
    output, info = solve(model, empty, fidelity=Poisson(), algorithm=algorithm, return_info=True)
    assert output.shape == (0, 1, 2, 3) and info.objective.shape == (0, 1)
    assert torch.autograd.grad(output.sum(), empty)[0].shape == empty.shape


def test_trainable_measurement_correction(device):
    # Fit a scalar upstream correction through six unrolled PET steps.
    geometry = RingGeometry((1, 1), 4, 2., detector_pairs=((0, 2), (1, 3)))
    scanner = RingPET(geometry, layout="HW", execution=ExecutionConfig(device=device, differentiable=True))
    reference = torch.tensor([[2.]], device=device)
    counts = scanner(reference) + 0.5
    gain = torch.nn.Parameter(counts.new_tensor(0.5))
    optimizer = torch.optim.SGD([gain], lr=0.05)
    history = []
    for _ in range(8):
        optimizer.zero_grad(set_to_none=True)
        estimate = solve(scanner, counts * gain, algorithm=PDHG(6, operator_norm=1.5, nonnegative=True),
                         fidelity=Poisson(0.5), checkpoint_interval=2)
        loss = (estimate - reference).square().mean()
        loss.backward()
        optimizer.step()
        history.append(loss.detach())
    assert history[-1] < 1e-4 * history[0] and torch.isfinite(gain.grad)
