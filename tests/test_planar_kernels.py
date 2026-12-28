"""Exercise CUDA image staging and FBP tails against independent execution paths."""

import math

import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, FanBeamGeometry, ParallelBeamGeometry
from tactomo.ct.kernels import _planar
from tactomo.ct.kernels._operators import apply_linear


@pytest.fixture
def cuda():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return ExecutionConfig(device="cuda", differentiable=True)


@pytest.mark.parametrize("beam", ["fan", "parallel", "calibrated", "focal"])
def test_staged_forward_and_tiled_adjoint_match_direct_traversal(cuda, monkeypatch, beam):
    height, width = 191, 257
    shape = (height, width)
    fan = FanBeamGeometry(shape, 263, 401, 480, 220, pixel_size=0.72, detector_offset=-0.38)
    if beam == "parallel":
        geometry = ParallelBeamGeometry(shape, 263, 401, pixel_size=0.72, detector_spacing=0.65)
    elif beam == "calibrated":
        vectors = fan.view_vectors.copy()
        vectors[::2, 3] += 0.37
        geometry = FanBeamGeometry.from_vectors(shape, 401, vectors, pixel_size=0.72)
    else:
        geometry = fan
    model = CTSimulator(geometry, layout="BCHW", execution=cuda)
    project = model.project
    if beam == "focal":
        plan = _planar.make_plan(geometry)
        settings = (shape, plan.detector_shape, (*plan.ray_parameters, -0.7, 1.8))
        angles = torch.as_tensor(geometry.angles, device="cuda")

        def project(image):
            values = apply_linear(
                _planar.FOCAL_RAYS, image.flatten(0, 1).contiguous(), settings, False, angles.cos(), angles.sin(),
            )
            return values.unflatten(0, (2, 2))

    rng = torch.Generator(device="cuda").manual_seed(53)
    x = torch.randn(2, 2, width, height, device="cuda", generator=rng).transpose(-1, -2).requires_grad_()
    probe = torch.randn(2, 2, 263, 401, device="cuda", generator=rng)
    saved = x.detach().clone(), probe.clone()
    original = _planar._transposed_image
    calls = []

    def record(image, rays, transpose):
        buffer = original(image, rays, transpose)
        assert buffer is not None and buffer.shape == (4, width, height)
        calls.append(transpose)
        return buffer

    monkeypatch.setattr(_planar, "_transposed_image", record)
    y = project(x)
    grad, = torch.autograd.grad(y, x, probe)
    # Only the forward path needs an auxiliary image. Compare the tiled
    # transpose against the independent, global-atomic traversal as well.
    assert calls == [False]
    monkeypatch.setattr(_planar, "_adjoint_choices", lambda *args: ())
    monkeypatch.setattr(_planar, "_transposed_image", lambda *args: None)
    reference = project(x)
    reference_grad, = torch.autograd.grad(reference, x, probe)
    assert torch.equal(y, reference)
    assert (grad - reference_grad).norm() < 5e-6 * reference_grad.norm()
    assert torch.equal(x, saved[0]) and torch.equal(probe, saved[1])


@pytest.mark.parametrize("transpose", [False, True])
def test_image_staging_is_optional_under_memory_pressure(cuda, monkeypatch, transpose):
    image = torch.empty(1, 512, 512, device="cuda")
    assert _planar._transposed_image(image, 30 * 912, transpose) is None
    assert (_planar._transposed_image(image, 60 * 912, transpose) is None) == transpose
    assert _planar._transposed_image(image.expand(65, -1, -1), 1200 * 912, transpose) is None

    def exhausted(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("No room for transpose staging")

    monkeypatch.setattr(torch.Tensor, "new_zeros" if transpose else "contiguous", exhausted)
    assert _planar._transposed_image(image, 1200 * 912, transpose) is None


@pytest.mark.parametrize("geometry", [
    FanBeamGeometry((23, 37), 79, 33, 57, 31, detector_spacing=0.77, detector_offset=1.3),
    ParallelBeamGeometry((23, 37), 79, 33, angle_range=(0.0, 2 * math.pi)),
    ParallelBeamGeometry((23, 37), 79, 33, angle_range=(0.0, 4.0), angle_endpoint=True),
])
def test_fbp_view_tails_and_truncated_detector_gradients(cuda, geometry):
    rng = torch.Generator().manual_seed(79)
    y = torch.randn(79, 33, generator=rng)
    probe = torch.randn(23, 37, generator=rng)

    def evaluate(execution):
        scanner = CTSimulator(geometry, layout="HW", execution=execution)
        data = y.to(scanner.device).requires_grad_()
        with torch.inference_mode():
            scanner.reconstruct(data)
        image = scanner.reconstruct(data)
        gradient, = torch.autograd.grad(image, data, probe.to(scanner.device))
        return image.cpu(), gradient.cpu()

    expected = evaluate(ExecutionConfig(device="cpu", differentiable=True))
    actual = evaluate(cuda)
    for value, ref in zip(actual, expected):
        torch.testing.assert_close(value, ref, atol=1e-5, rtol=3e-5)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_fan_detector_table_respects_geometry_dtype_and_scan_mode(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from tactomo.ct.components.filters import FanBeamFilter, ParallelBeamFilter, RedundancyWeighter

    fan, ramp = FanBeamFilter(), ParallelBeamFilter()
    rng = torch.Generator().manual_seed(15)
    for offset, angle, dtype in (
        (-0.7, math.tau, torch.float32), (0.4, math.tau, torch.float64),
        (0.4, 4.6, torch.float64), (0.4, math.tau, torch.float32),
    ):
        geometry = FanBeamGeometry(24, 57, 43, 39.0, 25.0, 1.2, (0.0, angle), offset)
        data = torch.randn(1, 2, 57, 43, generator=rng, dtype=dtype).to(device).requires_grad_()
        u = (torch.arange(43, device=device, dtype=dtype) - 21) * 1.2 + offset
        weights = RedundancyWeighter.compute_weights(data, geometry) * torch.rsqrt(1.0 + (u / 64.0).square())
        reference = ramp(data * weights, 1.2)
        with torch.inference_mode():
            fan(data, geometry)
        actual = fan(data, geometry)
        torch.testing.assert_close(actual, reference)
        gradient, = torch.autograd.grad(actual.square().sum(), data)
        expected, = torch.autograd.grad(reference.square().sum(), data)
        torch.testing.assert_close(gradient, expected)
