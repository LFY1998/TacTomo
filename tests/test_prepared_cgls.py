"""Whole-solve replay, eager training and input-dependent safeguards."""

import pytest
import torch

from tactomo import ExecutionConfig, TensorLinearSystem
from tactomo.acceleration import prepare_cgls
from tactomo.ct import CTSimulator, FanBeamGeometry
from tactomo.mri import CartesianMRI
from tactomo.solvers import cgls


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    return request.param


@pytest.mark.parametrize("kind", ["ct", "mri"])
@pytest.mark.parametrize("weighted", [True, False])
def test_cgls_fixed_plan(device, kind, weighted):
    torch.manual_seed(12)
    execution = ExecutionConfig(device=device, differentiable=True)
    if kind == "ct":
        model = CTSimulator(FanBeamGeometry(14, 19, 27, 65, 42), layout="BCHW", execution=execution)
    else:
        model = CartesianMRI((12, 17), layout="BCHW", execution=execution)
    dtype = model.compute_dtype(torch.float32)
    shape = model.measurement_spec.full_shape((2, 1))
    data = torch.randn(shape, dtype=dtype)
    weights = torch.rand(shape[-1], dtype=torch.float64) if weighted else None
    if weighted:
        weights[0] = 0
        data[..., 0] = torch.nan
    kwargs = dict(max_iterations=3, regularization=0.1, checkpoint_interval=2)
    ref = cgls(model, data, weights=weights, **kwargs)
    with prepare_cgls(model, batch_shape=(2, 1), weights=weights, **kwargs) as solve:
        assert solve.backend == ("cuda_graph" if device == "cuda" else "eager")
        if weighted:
            weights.add_(1)
        saved = solve(data)
        opts = dict(rtol=2e-4, atol=3e-6)
        torch.testing.assert_close(solve(data * 3), ref * 3, **opts)
        torch.testing.assert_close(saved, ref, **opts)
        zeros = torch.zeros_like(data)
        torch.testing.assert_close(solve(zeros), torch.zeros_like(ref))
        with pytest.raises(ValueError, match="batch_shape"):
            solve(zeros[:1])
        zeros[1, 0, 0, 1] = torch.inf
        with pytest.raises(ValueError, match="finite"):
            solve(zeros)
        x = data.requires_grad_()
        out = solve(x)
        expected = cgls(model, x, weights=weights - 1 if weighted else None, **kwargs)
        probe = torch.randn_like(ref)
        torch.testing.assert_close(torch.autograd.grad(out, x, probe)[0],
                                   torch.autograd.grad(expected, x, probe)[0], **opts)
        torch.testing.assert_close(out, ref, **opts)
    assert solve.closed
    with pytest.raises(RuntimeError, match="closed"):
        solve(data)


class _Gain(TensorLinearSystem):
    supports_cuda_graph = True
    layout = measurement_layout = "HW"
    image_shape = measurement_shape = (9, 7)

    def __init__(self, device, gain):
        super().__init__()
        self.register_buffer("gain", torch.tensor(gain, device=device))
        self.device = self.gain.device
        self.execution = ExecutionConfig(device=device)

    def simulate(self, x):
        return self.gain * x

    adjoint = simulate


def test_cgls_replay_extreme_and_streams(device):
    source = _Gain(device, 1e13)
    data = torch.randn(9, 7, device=device)
    with prepare_cgls(source, max_iterations=2) as solve:
        source.gain.zero_()
        torch.testing.assert_close(solve(data) * 1e13, data)
        if device == "cuda":
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                torch.testing.assert_close(solve(data * 2) * 1e13, data * 2)
    with prepare_cgls(_Gain(device, torch.inf), max_iterations=1) as solve:
        with pytest.raises(RuntimeError, match="nonfinite"):
            solve(data)


def test_fixed_weight_validation_and_dtype():
    system = _Gain("cpu", 2)
    for kwargs in (dict(weights=torch.tensor(-1)), dict(weights=torch.ones(3)),
                   dict(tolerance=-1), dict(max_iterations=0), dict(backend="cuda_graph")):
        with pytest.raises(ValueError):
            prepare_cgls(system, **kwargs)
    with prepare_cgls(system, dtype=torch.float64) as solve:
        x = torch.randn(9, 7, requires_grad=True)
        result = solve(x)
        assert not result.requires_grad
        torch.testing.assert_close(result, x.double() / 2)


def test_fixed_precision_integer_data_and_forward_ad(device):
    model = _Gain(device, 2.0)
    model.execution = ExecutionConfig(device=device, differentiable=True)
    weights = torch.ones(9, 7, dtype=torch.uint16)
    with prepare_cgls(model, weights=weights, max_iterations=2, dtype=torch.float64) as solve:
        integer = torch.full((9, 7), 2 ** 24 + 1, dtype=torch.int64)
        torch.testing.assert_close(solve(integer), integer.double() / 2, atol=1e-8, rtol=0)
        x = torch.randn(9, 7, device=device, dtype=torch.float64)
        dx = torch.randn_like(x)
        primal, tangent = torch.func.jvp(solve, (x,), (dx,))
        torch.testing.assert_close(primal, x / 2)
        torch.testing.assert_close(tangent, dx / 2)
        torch.testing.assert_close(solve(x), x / 2)
