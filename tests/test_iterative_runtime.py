"""CGLS scratch ownership, stationarity and checkpoint boundaries."""

import weakref

import pytest
import torch

from tactomo import ExecutionConfig, TensorLinearSystem
from tactomo.solvers import cgls


_DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA",
))]


class _ViewSystem(TensorLinearSystem):
    """Both directions return an alias of their input, including non-contiguous views."""

    layout = measurement_layout = "BHW"
    image_shape = measurement_shape = (4, 4)

    def __init__(self, device, dtype):
        super().__init__()
        self.device = torch.device(device)
        self.is_complex = dtype.is_complex
        self.execution = ExecutionConfig(device=self.device, differentiable=True)

    def simulate(self, image):
        return image.transpose(-1, -2)

    def adjoint(self, data):
        return data.transpose(-1, -2)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_view_system_first_last_step_and_checkpoint_gradients(device, dtype):
    system = _ViewSystem(device, dtype)
    data = torch.randn(3, 4, 4, dtype=dtype, generator=torch.Generator().manual_seed(304)).to(device)
    weight = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64, device=device).view(3, 1, 1)
    data[0] = torch.nan
    saved_data, saved_weight = data.clone(), weight.clone()
    data.requires_grad_()
    weight.requires_grad_()
    expected = (torch.where(weight > 0, data, 0) * (weight / (weight + 0.25))).transpose(-1, -2)
    expected_grad, = torch.autograd.grad(expected.abs().square().sum(), data, create_graph=True)
    expected_hvp, = torch.autograd.grad(expected_grad.real.sum(), data)
    for count, checkpoint in ((1, None), (1, 1), (5, 2)):
        result, info = cgls(
            system, data, weights=weight, regularization=0.25, max_iterations=count,
            checkpoint_interval=checkpoint, return_info=True,
        )
        assert info.iterations.tolist() == [0, 1, 1] and info.converged.all()
        torch.testing.assert_close(result, expected)
        grad, dw = torch.autograd.grad(result.abs().square().sum(), (data, weight), create_graph=True,
                                       allow_unused=True)
        assert dw is None
        torch.testing.assert_close(grad, expected_grad)
        hvp, = torch.autograd.grad(grad.real.sum(), data)
        torch.testing.assert_close(hvp, expected_hvp)
    torch.testing.assert_close(data, saved_data, equal_nan=True)
    torch.testing.assert_close(weight, saved_weight)


@pytest.mark.parametrize("device", _DEVICES)
def test_last_residual_is_checked_without_requesting_diagnostics(device):
    system = _ViewSystem(device, torch.float32)
    calls = []

    def adjoint(data):
        calls.append(True)
        return data if len(calls) == 1 else data * torch.nan

    system.adjoint = adjoint
    with pytest.raises(RuntimeError, match="nonfinite reconstruction"):
        cgls(system, torch.ones(2, 4, 4, device=device), max_iterations=1)
    assert len(calls) == 2


def test_inference_drops_projection_before_computing_normal_residual():
    system = _ViewSystem("cpu", torch.float32)
    projected = []

    def forward(image):
        values = image.transpose(-1, -2).contiguous()
        projected.append(weakref.ref(values))
        return values

    def adjoint(data):
        assert all(ref() is None for ref in projected)
        return data.transpose(-1, -2)

    system.simulate, system.adjoint = forward, adjoint
    out = cgls(system, torch.ones(2, 4, 4), max_iterations=4)
    assert len(projected) == 4
    torch.testing.assert_close(out, torch.ones_like(out))


@pytest.mark.parametrize("bad", [torch.nan, torch.inf, -torch.inf])
def test_nonfinite_complex_components_propagate_through_per_image_peak(bad):
    system = _ViewSystem("cpu", torch.complex64)
    data = torch.ones(2, 4, 4, dtype=torch.complex64)
    data[0, 0, 0] = complex(2, bad)
    with pytest.raises(ValueError, match="positive weights"):
        cgls(system, data)
    weights = torch.ones(4, 4)
    weights[0, 0] = 0
    assert cgls(system, data, weights=weights, max_iterations=1).isfinite().all()


def test_complex_weighted_recurrence_keeps_reduction_order_on_cpu():
    # A strided real view and a contiguous weighted array can reduce in
    # different orders. Check the actual unrolled iterations and their VJP.
    generator = torch.Generator().manual_seed(120)
    matrix = torch.randn((16, 16), dtype=torch.complex64, generator=generator)
    system = _ViewSystem("cpu", torch.complex64)
    system.simulate = lambda x: (x.flatten(1) @ matrix.T).view_as(x)
    system.adjoint = lambda y: (y.flatten(1) @ matrix.conj()).view_as(y)
    data = torch.randn((3, 4, 4), dtype=torch.complex64, generator=generator) * 0.1
    data[:, 0, 0] = 1
    data.requires_grad_()
    weights = torch.rand((1, 4, 4), generator=generator)
    weights[:, 0, 0] = 1

    def energy(x):
        return (x.conj() * x).real.sum((1, 2))

    scale = torch.view_as_real(data.detach()).abs().amax((1, 2, 3))[:, None, None]
    residual = data / scale
    peak = weights.amax((1, 2))[:, None, None]
    normalized = weights / peak
    penalty = 0.25 / peak
    direction = system.adjoint(normalized * residual)
    estimate = torch.zeros_like(direction)
    gamma = energy(direction)
    for _ in range(8):
        projected = system(direction)
        curvature = (normalized * (projected.conj() * projected).real).sum((1, 2))
        curvature = curvature + penalty.reshape(1) * energy(direction)
        step = (gamma / curvature)[:, None, None]
        estimate = estimate + step * direction
        residual = residual - step * projected
        normal = system.adjoint(normalized * residual) - penalty * estimate
        next_gamma = energy(normal)
        direction = normal + (next_gamma / gamma)[:, None, None] * direction
        gamma = next_gamma

    estimate = estimate * scale
    result, info = cgls(system, data, weights=weights, regularization=0.25, max_iterations=8,
                        tolerance=0.0, return_info=True)
    assert (info.iterations == 8).all()
    torch.testing.assert_close(result, estimate, rtol=0, atol=0)
    grad, = torch.autograd.grad(result.abs().square().sum(), data)
    expected_grad, = torch.autograd.grad(estimate.abs().square().sum(), data)
    torch.testing.assert_close(grad, expected_grad, rtol=0, atol=0)
