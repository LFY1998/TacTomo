"""Lifecycle, data ownership, transformations and concurrency of prepared systems."""

from concurrent.futures import ThreadPoolExecutor
import pickle

import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig, TensorLinearSystem
from tactomo.acceleration import prepare
from tactomo.acceleration import _plan
from tactomo.mri import CartesianMRI
from tactomo.operators import select_measurements, weight_measurements

cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


class _Scale(TensorLinearSystem):
    layout = measurement_layout = "HW"
    image_shape = measurement_shape = (7, 11)

    def __init__(self, device="cpu", **options):
        super().__init__()
        self.execution = ExecutionConfig(device=device, **options)
        self.register_buffer("factor", torch.tensor(2.0, device=device))

    @property
    def device(self):
        return self.factor.device

    def simulate(self, data):
        return self.factor * data

    adjoint = simulate


class _CapturableScale(_Scale):
    supports_cuda_graph = True


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return request.param


def _scanner(device, **kwargs):
    return CartesianMRI(
        (7, 11), layout="HW",
        execution=ExecutionConfig(device=device, differentiable=True), **kwargs,
    )


def test_explicit_layout_and_defaults():
    scanner = CartesianMRI((5, 7), execution=ExecutionConfig(device="cpu"))
    x = torch.ones(1, 1, 5, 7, requires_grad=True)
    with prepare(scanner) as p:
        assert p.backend == "eager" and "CUDA" in p.reason and p.batch_shape == (1, 1)
        assert not p(x).requires_grad
        with pytest.raises(ValueError, match="batch_shape"):
            p(x.expand(2, 1, 5, 7))
        with pytest.raises(ValueError, match="shape"):
            p.adjoint(x.squeeze())
        with pytest.raises(AttributeError):
            p.batch_shape = ()
    for shape in ((0, 1), (-2, 1), (True, 1), (2,), (1, 1, 1)):
        with pytest.raises(ValueError):
            prepare(scanner, batch_shape=shape)
    with pytest.raises(ValueError, match="CUDA"):
        prepare(scanner, backend="cuda_graph")
    with pytest.raises(ValueError, match="dtype"):
        prepare(scanner, dtype=torch.int32)
    with pytest.raises(ValueError, match="backend"):
        prepare(scanner, backend="jit")


def test_invalid_system_and_trainable_state():
    with pytest.raises(TypeError, match="TensorLinearSystem"):
        prepare(torch.nn.Linear(2, 2))
    with pytest.raises(ValueError, match="output"):
        prepare(_Scale(output="numpy"))
    for kind in ("buffer", "parameter"):
        model = _Scale()
        if kind == "buffer":
            model.factor.requires_grad_()
        else:
            model.factor = torch.nn.Parameter(model.factor)
        with pytest.raises(ValueError, match="fixed"):
            prepare(model)
    system = select_measurements(_Scale(), [1, 0])
    with system.source.register_forward_hook(lambda *args: None), pytest.raises(ValueError, match="hooks"):
        prepare(system)
    with prepare(_Scale()) as p:
        with pytest.raises(TypeError):
            prepare(p)
        with pytest.raises(TypeError):
            prepare(select_measurements(p, [0, 1]))


def test_context_closes_on_error_and_does_not_serialize():
    with pytest.raises(ArithmeticError), prepare(_Scale()) as p:
        with pytest.raises(TypeError, match="process-local"):
            pickle.dumps(p)
        with pytest.raises(RuntimeError, match="device-bound"):
            p.to("cpu")
        with pytest.raises(TypeError, match="real"):
            p(torch.zeros(7, 11, dtype=torch.complex64))
        raise ArithmeticError
    assert p.closed
    p.close()
    with pytest.raises(RuntimeError, match="closed"):
        p(torch.zeros(7, 11))
    with pytest.raises(RuntimeError, match="closed"):
        with p:
            pass


def test_custom_system_fallback_and_fixed_snapshot(device):
    system = _Scale(device=device, differentiable=True)
    with prepare(system) as p:
        assert p.backend == "eager" and p.reason
        system.factor.fill_(3)
        x = torch.ones(7, 11, requires_grad=True)
        assert (p(x) == 2).all()
        assert (torch.autograd.grad(p(x).sum(), x)[0] == 2).all()
        assert torch.equal(p(np.ones((7, 11), dtype=np.float32)[:, ::-1]).cpu(), 2 * x)
    with pytest.raises(ValueError):
        prepare(system, backend="cuda_graph")


def test_inference_preparation_snapshot_and_overlapping_backwards(device):
    scanner = _scanner(device, sampling_mask=torch.ones(7, 11))
    system = weight_measurements(scanner, torch.linspace(0.2, 0.8, 11))
    with torch.inference_mode():
        p = prepare(system, dtype=torch.complex128)
    with p:
        assert p.dtype == torch.complex128
        x = torch.randn(11, 7, device=device, dtype=p.dtype).T.conj().requires_grad_()
        y = torch.randn_like(x).requires_grad_()
        first, second = p(x), p(y)
        assert first.data_ptr() != second.data_ptr()
        torch.testing.assert_close(first, system(x))
        ref = first.detach().clone()
        second.detach().zero_()
        g, = torch.autograd.grad(first.abs().square().sum(), x)
        expected = 2 * system.adjoint(system(x))
        torch.testing.assert_close(g, expected)
        # The original system can be recalibrated and moved after preparation.
        system.stages[-1].calibration.zero_()
        system.cpu()
        torch.testing.assert_close(p(x), ref)
        torch.testing.assert_close(first, ref)
        assert p(x.cpu()).device.type == "cpu"


def test_public_transforms_and_hessian(device):
    scanner = _scanner(device)
    x = torch.randn(7, 11, device=device, requires_grad=True)
    direction = torch.randn_like(x)
    with prepare(scanner) as p:
        _, tangent = torch.func.jvp(p, (x,), (direction,))
        torch.testing.assert_close(tangent, scanner(direction))
        stacked = torch.stack((x, direction))
        torch.testing.assert_close(torch.func.vmap(p)(stacked), torch.stack((scanner(x), scanner(direction))))
        gradient, = torch.autograd.grad(p(x).abs().square().sum(), x, create_graph=True)
        second, = torch.autograd.grad(gradient, x, direction)
        torch.testing.assert_close(second, 2 * direction)


@cuda_only
def test_cuda_replay_ownership_and_threaded_streams():
    system = _CapturableScale("cuda", differentiable=True)
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    with prepare(system, backend="cuda_graph") as p:
        assert p.backend == "cuda_graph" and p.reason is None

        def run(index):
            with torch.cuda.stream(streams[index]):
                outputs = []
                for i in range(20):
                    value = torch.full((7, 11), float(100 * index + i), device="cuda", requires_grad=True)
                    z = p(value)
                    derivative, = torch.autograd.grad(z.square().sum(), value)
                    outputs.append((z.detach(), derivative, value.detach()))
                streams[index].synchronize()
                for z, derivative, value in outputs:
                    assert torch.equal(z, 2 * value)
                    assert torch.equal(derivative, 8 * value)

        with ThreadPoolExecutor(2) as pool:
            list(pool.map(run, [0, 1]))
        # A reverse pass must not replay a freed graph.
        x = torch.ones(7, 11, device="cuda", requires_grad=True)
        pending = p(x)
    with pytest.raises(RuntimeError, match="closed"):
        pending.sum().backward()


@cuda_only
def test_cuda_memory_fallback_does_not_swallow_unrelated_errors(monkeypatch):
    source = _CapturableScale("cuda")

    def fail(*args):
        raise torch.cuda.OutOfMemoryError("no space for graph")

    monkeypatch.setattr(_plan, "GraphPair", fail)
    with prepare(source) as p:
        assert p.backend == "eager" and "memory" in p.reason
        x = torch.ones(7, 11, device="cuda")
        torch.testing.assert_close(p(x), source(x))
    with pytest.raises(torch.cuda.OutOfMemoryError):
        prepare(source, backend="cuda_graph")

    def faulty(*args):
        raise RuntimeError("invalid kernel")

    monkeypatch.setattr(_plan, "GraphPair", faulty)
    with pytest.raises(RuntimeError, match="invalid kernel"):
        prepare(source)


@cuda_only
def test_determinism_changes_cannot_bypass_replay_guards():
    previous = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(False)
        scanner = _scanner("cuda")
        with prepare(scanner) as p:
            torch.use_deterministic_algorithms(True)
            with pytest.raises(RuntimeError, match="Determinism"):
                p(torch.ones(7, 11, device="cuda"))
            with prepare(scanner) as fallback:
                assert fallback.backend == "eager" and "deterministic" in fallback.reason
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn)
