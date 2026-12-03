import math

import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig, LinearImagingSystem
from tactomo.spect import ParallelHoleGeometry, ParallelHoleSPECT


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    return torch.device(request.param)


def _intersect_pixel(origin, direction, pixel_center, pixel_size):
    entry, exit = -math.inf, math.inf
    for o, d, c, size in zip(origin, direction, pixel_center, pixel_size):
        lower, upper = c - size / 2.0, c + size / 2.0
        if abs(d) < 1e-12:
            if not lower <= o < upper:
                return None
        else:
            a, b = sorted(((lower - o) / d, (upper - o) / d))
            entry, exit = max(entry, a), min(exit, b)
    return (entry, exit) if exit > entry else None


def _independent_matrix(geometry, attenuation, response=None):
    """Trace each ray against each pixel box independently, with no sorted crossings."""
    height, width = geometry.image_shape
    dy, dx = geometry.pixel_spacing
    n_det = geometry.n_detectors
    per_bin = geometry.rays_per_bin
    pixel_centers = [
        ((x - (width - 1) / 2) * dx, (y - (height - 1) / 2) * dy)
        for y in range(height) for x in range(width)
    ]
    matrix = np.zeros((geometry.n_angles, n_det, height * width), dtype=np.float64)
    attenuation = np.asarray(attenuation, dtype=np.float64).reshape(-1)
    for view, (theta, dwell) in enumerate(zip(geometry.angles, geometry.dwell_time)):
        cosine, sine = math.cos(theta), math.sin(theta)
        calibration = geometry.detector_efficiency * dwell * geometry.detector_spacing / (per_bin * dx * dy)
        for bin_index in range(n_det):
            for sample in range(per_bin):
                u = (
                    bin_index - (n_det - 1) / 2 + ((sample + 0.5) / per_bin - 0.5)
                ) * geometry.detector_spacing + geometry.detector_offset
                hits = []
                for pixel, center in enumerate(pixel_centers):
                    interval = _intersect_pixel((-sine * u, cosine * u), (cosine, sine), center, (dx, dy))
                    if interval is not None:
                        hits.append((pixel, *interval))
                for pixel, entry, exit in hits:
                    depth = sum(
                        attenuation[other] * max(0.0, high - max(low, exit))
                        for other, low, high in hits
                    )
                    length = exit - entry
                    mu = attenuation[pixel]
                    integral = -math.expm1(-mu * length) / mu if mu else length
                    matrix[view, bin_index, pixel] += calibration * math.exp(-depth) * integral

    if response is not None:
        blurred = np.zeros_like(matrix)
        for index, fraction in enumerate(np.asarray(response) / sum(response)):
            offset = index - len(response) // 2
            for ideal in range(n_det):
                measured = ideal + offset
                if 0 <= measured < n_det:
                    blurred[:, measured] += fraction * matrix[:, ideal]
        matrix = blurred
    return torch.tensor(matrix.reshape(-1, height * width), dtype=torch.float32)


def test_exact_directional_attenuation_and_count_units(device):
    geometry = ParallelHoleGeometry(
        (1, 2), 1, 2.0, (0.0, math.pi), pixel_spacing=(2.0, 1.0),
        dwell_time=(2.0, 3.0), detector_efficiency=0.5, rays_per_bin=3,
    )
    mu = math.log(2.0)
    spect = ParallelHoleSPECT(
        geometry, layout="HW", attenuation=mu, execution=ExecutionConfig(device=device)
    )
    activity = torch.tensor([[2.0, 4.0]], device=device)
    # The source pixel nearest the detector integrates exp(-mu*t) over one
    # mm. The far pixel contributes another factor exp(-mu) = 1/2.
    segment = 0.5 / mu
    expected = torch.tensor([[5.0 * segment], [6.0 * segment]], device=device)
    torch.testing.assert_close(spect.simulate(activity), expected, rtol=1e-6, atol=1e-6)

    transparent = ParallelHoleSPECT(geometry, layout="HW", execution=ExecutionConfig(device=device))
    torch.testing.assert_close(transparent(activity), torch.tensor([[6.0], [9.0]], device=device))


def test_forward_adjoint_and_gradients_match_independent_system_matrix(device):
    geometry = ParallelHoleGeometry(
        (3, 4), 7, 0.77, (0.28, 0.94, 2.07, 3.73, 5.27), pixel_spacing=(0.83, 1.1),
        detector_offset=0.23, dwell_time=(2.3, 1.7, 0.7, 0.9, 1.3), detector_efficiency=0.64, rays_per_bin=3,
    )
    attenuation = torch.linspace(0.0, 0.32, steps=12).reshape((3, 4))
    response = (0.1, 0.25, 0.65)
    reference = _independent_matrix(geometry, attenuation, response).to(device)
    spect = ParallelHoleSPECT(
        geometry, attenuation=attenuation, detector_response=response,
        execution=ExecutionConfig(device=device, differentiable=True),
    )
    assert isinstance(spect, LinearImagingSystem)
    generator = torch.Generator(device=device).manual_seed(71)
    activity = torch.randn((2, 2, 4, 3), device=device, generator=generator).transpose(-1, -2).requires_grad_()
    measurements = torch.randn((2, 2, *geometry.measurement_shape), device=device, generator=generator)
    expected = (activity.flatten(-2) @ reference.T).reshape(measurements.shape)
    expected_adjoint = (measurements.flatten(-2) @ reference).reshape(activity.shape)
    actual = spect(activity)
    adjoint = spect.adjoint(measurements)
    torch.testing.assert_close(actual, expected, rtol=5e-5, atol=5e-6)
    torch.testing.assert_close(adjoint, expected_adjoint, rtol=5e-5, atol=5e-6)
    score = (actual * measurements).sum()
    torch.testing.assert_close(score, (activity * adjoint).sum(), rtol=5e-5, atol=5e-6)
    torch.testing.assert_close(torch.autograd.grad(score, activity)[0], adjoint, rtol=5e-5, atol=5e-6)


def test_independent_poisson_observations_are_count_valued_and_reproducible(device):
    geometry = ParallelHoleGeometry((1, 1), 1, 1.0, (0.0,))
    spect = ParallelHoleSPECT(geometry, execution=ExecutionConfig(device=device, differentiable=True))
    activity = torch.full((4096, 1, 1, 1), 2.0, device=device, requires_grad=True)
    expected = spect(activity)
    first = spect.observe(activity, background=1.0, generator=torch.Generator(device=device).manual_seed(12))
    second = spect.observe(activity, background=1.0, generator=torch.Generator(device=device).manual_seed(12))
    assert first.dtype == torch.float32
    assert not first.requires_grad
    assert torch.equal(first, second)
    assert torch.equal(first, first.round())
    assert (first >= 0).all()
    assert first.mean().item() == pytest.approx(3.0, abs=0.12)
    assert first.var().item() == pytest.approx(3.0, abs=0.22)
    torch.testing.assert_close(expected, torch.full_like(expected, 2.0))


def test_mixed_precision_keeps_sparse_transport_and_gradients_in_float32(device):
    geometry = ParallelHoleGeometry((2, 3), 6, 0.75, (0.3, 0.7))
    model = ParallelHoleSPECT(
        geometry, layout="HW", detector_response=(0.1, 0.8, 0.1),
        execution=ExecutionConfig(device="cpu", differentiable=True),
    ).to(device)
    activity = torch.ones((2, 3), device=device, requires_grad=True)
    lo = torch.float16 if device.type == "cuda" else torch.bfloat16
    with torch.autocast(device.type, dtype=lo):
        result = model(activity)
    assert result.dtype == torch.float32
    gradient = torch.autograd.grad(result.sum(), activity)[0]
    torch.testing.assert_close(gradient, model.adjoint(torch.ones_like(result)))


def test_mlem_recovers_an_independently_simulated_activity_pattern(device):
    image_shape = (5, 6)
    geometry = ParallelHoleGeometry(
        image_shape, 10, 0.76, np.linspace(0.11, 2.0 * math.pi + 0.11, 12, endpoint=False),
        pixel_spacing=(0.8, 0.9), dwell_time=1.9, detector_efficiency=0.7,
    )
    attenuation = torch.linspace(0.0, 0.2, steps=math.prod(image_shape)).reshape(image_shape)
    reference = _independent_matrix(geometry, attenuation).to(device)
    model = ParallelHoleSPECT(
        geometry, layout="HW", attenuation=attenuation, execution=ExecutionConfig(device=device)
    )
    truth = torch.full(image_shape, 0.2, device=device)
    truth[1:4, 1:3] = 2.7
    truth[2:4, 4:6] = 1.7
    background = 0.15
    data = (reference @ truth.flatten()).reshape(geometry.measurement_shape) + background

    initial = torch.ones_like(truth)

    def objective(image):
        mean = (reference @ image.flatten()).reshape(data.shape) + background
        return (mean - data * torch.log(mean)).sum()

    after_one = model.reconstruct(data, iterations=1, initial=initial, background=background)
    result = model.reconstruct(data, iterations=20, initial=initial, background=background)
    assert torch.isfinite(result).all()
    assert (result >= 0).all()
    assert objective(result) < objective(after_one) < objective(initial)
    assert (result - truth).square().mean() < 0.12 * (initial - truth).square().mean()


def test_numpy_output_empty_batch_and_zero_counts():
    geometry = ParallelHoleGeometry((2, 3), 4, 1.0, (0.0, math.pi / 2))
    model = ParallelHoleSPECT(geometry, execution=ExecutionConfig(device="cpu", output="numpy"))
    source = np.ones((2, 3, 2, 3), dtype=np.float32)[..., ::-1]
    expected = model.simulate(source)
    assert isinstance(expected, np.ndarray)
    np.testing.assert_array_equal(source, 1.0)
    assert expected.shape == (2, 3, 2, 4)
    assert model.simulate(source[:0]).shape == (0, 3, 2, 4)
    reconstruction = model.reconstruct(np.zeros_like(expected), iterations=4)
    np.testing.assert_array_equal(reconstruction, np.zeros_like(source))


def test_rejects_invalid_physical_inputs_and_unsupported_counts():
    geometry = ParallelHoleGeometry((2, 2), 3, 1.0, (0.0,), detector_offset=50.0)
    config = ExecutionConfig(device="cpu")
    with pytest.raises(ValueError, match="finite and nonnegative"):
        ParallelHoleSPECT(geometry, attenuation=-0.1, execution=config)
    with pytest.raises(ValueError, match="positive mass"):
        ParallelHoleSPECT(geometry, detector_response=(0.0, 0.0, 0.0), execution=config)
    model = ParallelHoleSPECT(geometry, layout="HW", execution=config)
    with pytest.raises(ValueError, match="positive prediction"):
        model.reconstruct(torch.ones(1, 3))
    with pytest.raises(ValueError, match="Activity must be finite and nonnegative"):
        model.observe(torch.full((2, 2), -1.0))
    with pytest.raises(ValueError, match="HW"):
        model.simulate(torch.zeros(1, 1, 2, 2))
