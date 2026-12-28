"""Check eager CT metadata caching without relying on timing."""

import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, FanBeamGeometry
from tactomo.ct.kernels import _cuda


def test_native_scalar_cache_preserves_abi_types_and_zero_sign():
    abi = (np.int32, np.float32)
    values = (1, 0.0)
    packed = _cuda._pack_scalars("test", values, abi)
    assert _cuda._pack_scalars("test", values, abi) is packed
    for wrong in (1.0, True, np.int64(1), [1], torch.tensor(1)):
        with pytest.raises(TypeError, match="int32 scalar"):
            _cuda._pack_scalars("test", (wrong, 0.0), abi)
    for wrong in (0, False, np.float64(0), [], torch.tensor(0.0)):
        with pytest.raises(TypeError, match="float32 scalar"):
            _cuda._pack_scalars("test", (1, wrong), abi)
    negative = _cuda._pack_scalars("test", (1, -0.0), abi)
    assert np.signbit(negative[1]) and not np.signbit(packed[1])
    assert _cuda._pack_scalars("test", (np.int32(1), np.float32(0)), abi) == packed
    with pytest.raises(ValueError, match="int32 range"):
        _cuda._pack_scalars("test", (2**31, 0.0), abi)
    with pytest.raises(ValueError, match="finite float32"):
        _cuda._pack_scalars("test", (1, float("nan")), abi)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_eager_calls_alternate_views_shapes_and_gradients(device):
    if device == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("requires CUDA")
    execution = ExecutionConfig(device=device, differentiable=True)
    models = [
        CTSimulator(FanBeamGeometry((15, 21), angles, 31, 42.0, 15.0, detector_offset=offset),
                    layout="BCHW", execution=execution)
        for angles, offset in ((33, 0.25), (33, -0.5), (13, 0.25))
    ]
    image = torch.randn((3, 1, 15, 21), generator=torch.Generator().manual_seed(105)).to(device)
    reference = [model(image) for model in models]
    assert not torch.equal(reference[0], reference[1])
    for i, batch in ((0, 1), (1, 3), (2, 2), (0, 3)):
        model = models[i]
        x = image[:batch].requires_grad_()
        output = model(x)
        torch.testing.assert_close(output, reference[i][:batch])
        gradient, = torch.autograd.grad(output.square().sum(), x, create_graph=True)
        direction = x.detach()
        second, = torch.autograd.grad(gradient, x, direction)
        torch.testing.assert_close(gradient, 2 * model.adjoint(output.detach()), rtol=1e-5, atol=1e-4)
        torch.testing.assert_close(second, gradient, rtol=1e-5, atol=1e-4)


def test_warmed_projector_keeps_tensor_subclass_dispatch():
    class Image(torch.Tensor):
        pass

    model = CTSimulator(
        FanBeamGeometry((16, 25), 19, 31, 100, 60), layout="HW",
        execution=ExecutionConfig(device="cpu", differentiable=True),
    )
    x = torch.ones(16, 25)
    projection = model.project(x)
    gradient = model.adjoint(projection)
    actual = model.project(x.as_subclass(Image))
    adjoint = model.adjoint(actual)
    assert isinstance(actual, Image) and isinstance(adjoint, Image)
    torch.testing.assert_close(actual, projection)
    torch.testing.assert_close(adjoint, gradient)


def test_jit_trace_uses_registered_op_and_replays_new_inputs():
    from tactomo.ct.kernels import _operators, _planar

    def project(data, cosine, sine):
        settings = ((2, 2), (3,), (1.0, 1.0, 0.0, 0.0, 0.0, 1.0))
        return _operators.apply_linear(_planar.RAYS, data, settings, False, cosine, sine)

    args = (torch.ones(1, 2, 2), torch.ones(1), torch.zeros(1))
    traced = torch.jit.trace(project, args)
    assert "tactomo_ct::planar_rays" in str(traced.graph)
    other = (torch.arange(4.0).view(1, 2, 2), args[2], args[1])
    torch.testing.assert_close(traced(*other), project(*other))


def test_plain_tensors_respect_active_dispatch_mode():
    from torch.utils._python_dispatch import TorchDispatchMode

    class Trace(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.ops = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            self.ops.append(func)
            return func(*args, **(kwargs or {}))

    model = CTSimulator(FanBeamGeometry(8, 13, 11, 20, 15), layout="HW",
                        execution=ExecutionConfig(device="cpu", differentiable=True))
    image = torch.ones(8, 8)
    expected = model(image)
    with Trace() as mode:
        output = model(image)
    assert torch.ops.tactomo_ct.planar_rays.default in mode.ops
    torch.testing.assert_close(output, expected)


@pytest.mark.parametrize("layout,leading", [("HW", ()), ("BHW", (3,)), ("BCHW", (2, 3))])
@pytest.mark.parametrize("transpose", [False, True])
def test_plain_linear_backward_reuses_contiguous_probe(monkeypatch, layout, leading, transpose):
    """Dropping layout axes must not scatter into a full-sized temporary."""
    from tactomo.ct.kernels import _operators, _planar

    model = CTSimulator(
        FanBeamGeometry((8, 12), 19, 25, 40, 30),
        layout=layout, execution=ExecutionConfig(device="cpu", differentiable=True),
    )
    invoke, reverse = (model.adjoint, model.project) if transpose else (model.project, model.adjoint)
    spatial = model.projection_shape if transpose else model.image_shape
    data = torch.randn(*leading, *spatial, requires_grad=True)
    probe = torch.randn_like(invoke(data))
    reference = reverse(probe)
    pointers = []
    run = _operators._EAGER[_planar.RAYS]

    def record(value, *args):
        pointers.append(value.data_ptr())
        return run(value, *args)

    monkeypatch.setitem(_operators._EAGER, _planar.RAYS, record)
    gradient, = torch.autograd.grad(invoke(data), data, probe)
    torch.testing.assert_close(gradient, reference)
    assert pointers == [data.data_ptr(), probe.data_ptr()]


def test_eager_backward_accepts_changed_dispatch_mode():
    from torch.utils._python_dispatch import TorchDispatchMode

    calls = []

    class Trace(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            calls.append(func)
            return func(*args, **(kwargs or {}))

    model = CTSimulator(
        FanBeamGeometry((8, 12), 19, 25, 40, 30),
        layout="HW", execution=ExecutionConfig(device="cpu", differentiable=True),
    )
    x = torch.randn(8, 12, requires_grad=True)
    y = model.project(x)
    probe = torch.randn_like(y)
    with Trace():
        grad, = torch.autograd.grad(y, x, probe)
    assert torch.ops.tactomo_ct.planar_rays.default in calls
    torch.testing.assert_close(grad, model.adjoint(probe))
