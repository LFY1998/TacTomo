import math

import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.pet import PETTimeOfFlight, RingGeometry, RingPET


SPEED_MM_PER_PS = 0.299792458


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return torch.device(request.param)


def _normal_mass(lower, upper):
    root_two = math.sqrt(2)
    if lower >= 0:
        return (math.erfc(lower / root_two) - math.erfc(upper / root_two)) / 2
    return (math.erfc(-upper / root_two) - math.erfc(-lower / root_two)) / 2


def _independent_tof_matrix(geometry, tof, *, attenuation=0.0, sensitivity=1.0):
    """Intersect each cell separately and quadrature-integrate Gaussian bin masses."""
    height, width = geometry.image_shape
    dy, dx = geometry.pixel_spacing
    angles = geometry.angle_offset + np.arange(geometry.n_detectors) * math.tau / geometry.n_detectors
    detectors = geometry.detector_radius * np.stack((np.cos(angles), np.sin(angles)), axis=1)
    time_bins = list(zip(tof.bin_edges_ps[:-1], tof.bin_edges_ps[1:]))
    sigma = tof.coincidence_fwhm_ps / math.sqrt(8 * math.log(2))
    nodes, quadrature = np.polynomial.legendre.leggauss(64)
    coefficients = np.broadcast_to(attenuation, geometry.image_shape)
    gains = np.broadcast_to(sensitivity, (geometry.n_lors,))
    offsets = np.broadcast_to(tof.timing_offset_ps, (geometry.n_lors,))
    weights = np.zeros((geometry.n_lors, len(time_bins), height, width))
    for ray, (first, second) in enumerate(geometry.detector_pairs):
        start, end = detectors[first], detectors[second]
        direction = end - start
        optical_depth = 0.0
        for row in range(height):
            for column in range(width):
                low = ((column - width / 2) * dx, (row - height / 2) * dy)
                high = (low[0] + dx, low[1] + dy)
                enter, leave = 0.0, 1.0
                for axis in range(2):
                    if abs(direction[axis]) < 1e-12:
                        if not low[axis] <= start[axis] < high[axis]:
                            leave = enter
                            break
                        continue
                    first_hit, second_hit = sorted((
                        (low[axis] - start[axis]) / direction[axis],
                        (high[axis] - start[axis]) / direction[axis],
                    ))
                    enter, leave = max(enter, first_hit), min(leave, second_hit)
                if enter >= leave:
                    continue
                chord = (leave - enter) * np.linalg.norm(direction)
                optical_depth += chord * coefficients[row, column]
                parameter = (enter + leave + (leave - enter) * nodes) / 2
                points = start + parameter[:, None] * direction
                times = (np.linalg.norm(points - start, axis=1) - np.linalg.norm(points - end, axis=1)) / SPEED_MM_PER_PS
                times += offsets[ray]
                for timing, (lower, upper) in enumerate(time_bins):
                    probabilities = [_normal_mass((lower - t) / sigma, (upper - t) / sigma) for t in times]
                    weights[ray, timing, row, column] = chord / 2 * (quadrature @ probabilities)
        weights[ray] *= geometry.dwell_time * gains[ray] * math.exp(-optical_depth)
    return torch.from_numpy(weights.reshape(geometry.n_lors * len(time_bins), -1)).float()


def test_tof_sign_canonical_pairs_and_infinite_bin_partition(device):
    geometry = RingGeometry((1, 2), 4, 120.0, pixel_spacing=(5.0, 80.0), detector_pairs=((2, 0),))
    assert geometry.detector_pairs == ((0, 2),)
    config = ExecutionConfig(device=device)
    tof = PETTimeOfFlight(bin_edges_ps=(-math.inf, -100.0, 0.0, 100.0, math.inf), coincidence_fwhm_ps=110.0)
    timed = RingPET(geometry, tof=tof, execution=config)
    untimed = RingPET(geometry, execution=config)
    activity = torch.eye(2, device=device).reshape(2, 1, 1, 2)
    counts = timed.simulate(activity)
    assert timed.measurement_layout == "BCLT"
    assert timed.measurement_shape == (1, 4)
    assert counts.shape == (2, 1, 1, 4)

    # Detector 0 is at +X, so the -X cell arrives earlier at detector 2.
    assert counts[0, 0, 0].argmax().item() == 3
    assert counts[1, 0, 0].argmax().item() == 0
    torch.testing.assert_close(counts[0], counts[1].flip(-1))
    torch.testing.assert_close(counts.sum(dim=-1), untimed.simulate(activity))
    torch.testing.assert_close(timed.adjoint(torch.ones_like(counts)), untimed.adjoint(torch.ones_like(counts[..., 0])))

    whole = RingPET(
        geometry, layout="HW", tof=PETTimeOfFlight(bin_edges_ps=(-math.inf, math.inf), coincidence_fwhm_ps=110.0),
        execution=config,
    )
    assert whole.measurement_layout == "LT"
    torch.testing.assert_close(whole.simulate(activity[0, 0]), untimed.simulate(activity)[0, 0, :, None])


def test_tof_forward_adjoint_and_autograd_match_independent_integrals(device):
    geometry = RingGeometry(
        (3, 4), 12, 23.0, pixel_spacing=(8.0, 9.0), angle_offset=0.129, dwell_time=1.4,
        detector_pairs=((11, 4), (0, 6), (2, 5), (9, 1), (5, 8), (7, 3), (3, 11)),
    )
    tof = PETTimeOfFlight(bin_edges_ps=(-115.0, -30.0, 12.0, 100.0), coincidence_fwhm_ps=81.0)
    attenuation = np.linspace(0, 0.027, num=12).reshape(3, 4)
    sensitivity = np.array([0.65, 1.1, 0.7, 0.0, 0.32, 1.0, 0.58])
    reference = _independent_tof_matrix(geometry, tof, attenuation=attenuation, sensitivity=sensitivity).to(device)
    model = RingPET(
        geometry, tof=tof, attenuation=torch.as_tensor(attenuation, device=device),
        sensitivity=torch.as_tensor(sensitivity, device=device),
        execution=ExecutionConfig(device=device, differentiable=True),
    )
    generator = torch.Generator(device=device).manual_seed(182)
    source = torch.randn((2, 3, 4, 3), generator=generator, device=device).transpose(-2, -1).requires_grad_()
    target = torch.randn((2, 3, 3, geometry.n_lors), generator=generator, device=device).transpose(-2, -1)
    dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
    with torch.autocast(device_type=device.type, dtype=dtype):
        actual = model(source)
    adjoint = model.adjoint(target)

    torch.testing.assert_close(actual, (source.flatten(-2) @ reference.T).reshape(target.shape))
    torch.testing.assert_close(adjoint.flatten(-2), target.flatten(-2) @ reference)
    inner = (actual * target).sum()
    torch.testing.assert_close(inner, (source * adjoint).sum())
    torch.testing.assert_close(torch.autograd.grad(inner, source)[0], adjoint)
    assert model.simulate(source[:0]).shape == (0, 3, geometry.n_lors, 3)
    assert model.adjoint(target[:0]).shape == (0, 3, *geometry.image_shape)


def test_tof_applies_scalar_and_pair_calibration_to_measured_time(device):
    geometry = RingGeometry((1, 1), 4, 60.0, pixel_spacing=(5.0, 5.0), detector_pairs=((2, 0), (3, 1)))
    edges = (-math.inf, -60.0, 0.0, 60.0, math.inf)
    config = ExecutionConfig(device=device)
    tof = PETTimeOfFlight(bin_edges_ps=edges, coincidence_fwhm_ps=70.0, timing_offset_ps=(-80.0, 95.0))
    model = RingPET(geometry, layout="HW", tof=tof, execution=config)
    source = torch.ones(1, 1, device=device)
    values = model.simulate(source)
    assert values.argmax(dim=-1).tolist() == [0, 3]
    torch.testing.assert_close(values, _independent_tof_matrix(geometry, tof).to(device).reshape_as(values))

    scalar = PETTimeOfFlight(bin_edges_ps=edges, coincidence_fwhm_ps=70.0, timing_offset_ps=27.0)
    shifted = PETTimeOfFlight(bin_edges_ps=tuple(edge - 27.0 for edge in edges), coincidence_fwhm_ps=70.0)
    scalar_values = RingPET(geometry, layout="HW", tof=scalar, execution=config).simulate(source)
    shifted_values = RingPET(geometry, layout="HW", tof=shifted, execution=config).simulate(source)
    torch.testing.assert_close(scalar_values, shifted_values)


def test_tof_vmap_preserves_explicit_batch_and_channel_dimensions(device):
    geometry = RingGeometry((2, 3), 8, 23.0, pixel_spacing=(7.0, 8.0), angle_offset=0.129)
    tof = PETTimeOfFlight(bin_edges_ps=(-120.0, -30.0, 12.0, 100.0), coincidence_fwhm_ps=81.0)
    model = RingPET(geometry, tof=tof, execution=ExecutionConfig(device=device, differentiable=True))
    generator = torch.Generator(device=device).manual_seed(468)
    # Axis 1 is mapped while each invocation still accepts a BCHW or BCLT tensor.
    image = torch.randn((2, 4, 3, *geometry.image_shape), generator=generator, device=device)
    data = torch.randn((2, 4, 3, *model.measurement_shape), generator=generator, device=device)
    projected = torch.func.vmap(model.simulate, in_dims=1, out_dims=1)(image)
    backprojected = torch.func.vmap(model.adjoint, in_dims=1, out_dims=1)(data)
    torch.testing.assert_close(projected, torch.stack([model.simulate(item) for item in image.unbind(1)], dim=1))
    torch.testing.assert_close(backprojected, torch.stack([model.adjoint(item) for item in data.unbind(1)], dim=1))


def test_tof_jvp_and_second_backward_are_matched(device):
    geometry = RingGeometry((2, 3), 8, 23.0, pixel_spacing=(7.0, 8.0), angle_offset=0.129)
    tof = PETTimeOfFlight(bin_edges_ps=(-120.0, -30.0, 12.0, 100.0), coincidence_fwhm_ps=81.0)
    model = RingPET(geometry, tof=tof, execution=ExecutionConfig(device=device, differentiable=True))
    generator = torch.Generator(device=device).manual_seed(142)
    image = torch.randn((2, 3, *geometry.image_shape), generator=generator, device=device, requires_grad=True)
    direction = torch.randn(image.shape, generator=generator, device=device)
    counts, tangent = torch.func.jvp(model.simulate, (image,), (direction,))
    torch.testing.assert_close(counts, model.simulate(image))
    torch.testing.assert_close(tangent, model.simulate(direction))

    value = 0.5 * model.simulate(image).square().sum()
    gradient = torch.autograd.grad(value, image, create_graph=True)[0]
    curvature = torch.autograd.grad((gradient * direction).sum(), image)[0]
    torch.testing.assert_close(curvature, model.adjoint(tangent))


def test_tof_narrow_resolution_integrates_partial_segments_and_finite_gate(device):
    geometry = RingGeometry((1, 1), 2, 60.0, pixel_spacing=(4.0, 20.0))
    config = ExecutionConfig(device=device)
    activity = torch.ones(1, 1, device=device)
    wide = RingPET(
        geometry, layout="HW", execution=config,
        tof=PETTimeOfFlight(bin_edges_ps=(-math.inf, -25.0, 25.0, math.inf), coincidence_fwhm_ps=0.005),
    )
    finite = RingPET(
        geometry, layout="HW", execution=config,
        tof=PETTimeOfFlight(bin_edges_ps=(-25.0, 25.0), coincidence_fwhm_ps=0.005),
    )
    # The sharp bin edges map to two interior points in the same 20 mm voxel.
    central_length = 25.0 * SPEED_MM_PER_PS
    outer_length = (20.0 - central_length) / 2
    torch.testing.assert_close(wide.simulate(activity), activity.new_tensor([[outer_length, central_length, outer_length]]))
    torch.testing.assert_close(finite.simulate(activity), activity.new_tensor([[central_length]]))


@pytest.mark.parametrize("lower, upper", [(400.0, 430.0), (410.0, 410.001)])
def test_tof_resolves_representable_gaussian_tail_bins(device, lower, upper):
    geometry = RingGeometry((1, 1), 2, 60.0, pixel_spacing=(4.0, 12.0))
    tof = PETTimeOfFlight(bin_edges_ps=(-upper, -lower, lower, upper), coincidence_fwhm_ps=100.0)
    model = RingPET(geometry, layout="HW", tof=tof, execution=ExecutionConfig(device=device))
    activity = torch.ones(1, 1, device=device)
    expected = _independent_tof_matrix(geometry, tof).squeeze(-1).to(device)
    actual = model.simulate(activity)[0]
    assert torch.all(expected[[0, -1]] > 0)
    torch.testing.assert_close(actual, expected, rtol=3e-4, atol=0)
    torch.testing.assert_close(actual[0], actual[-1], rtol=3e-4, atol=0)


def test_tof_mlem_and_sampling_with_time_dependent_background(device):
    geometry = RingGeometry((1, 2), 2, 60.0, pixel_spacing=(4.0, 30.0))
    tof = PETTimeOfFlight(bin_edges_ps=(-100.0, -35.0, 25.0, 165.0), coincidence_fwhm_ps=92.0)
    model = RingPET(geometry, tof=tof, execution=ExecutionConfig(device=device))
    reference = _independent_tof_matrix(geometry, tof).to(device)
    truth = torch.tensor([[[[3.0, 0.65]], [[1.0, 2.5]]]], device=device)
    background = torch.tensor([[1.0, 0.4, 2.0]], device=device)

    def expected(image):
        signal = (image.flatten(-2) @ reference.T).unflatten(-1, (1, 3))
        return signal + background

    measured = expected(truth)

    def objective(image):
        prediction = expected(image)
        return (prediction - measured * prediction.log()).sum()

    initial = torch.ones_like(truth)
    one = model.reconstruct(measured, iterations=1, background=background)
    result = model.reconstruct(measured, iterations=40, background=background)
    assert objective(result) < objective(one) < objective(initial)
    torch.testing.assert_close(result, truth, rtol=2e-3, atol=1e-3)

    samples = truth.expand(8192, -1, -1, -1)
    first = model.observe(samples, background=background, generator=torch.Generator(device=device).manual_seed(725))
    second = model.observe(samples, background=background, generator=torch.Generator(device=device).manual_seed(725))
    assert torch.equal(first, second)
    assert torch.equal(first, first.round())
    torch.testing.assert_close(first.mean(dim=0, keepdim=True), measured, rtol=0.03, atol=0.08)


@pytest.mark.parametrize("pairs, edges", [(((0, 1),), (-100.0, 100.0)), (((0, 4),), (1e6, 1e6 + 100.0))])
def test_tof_zero_support_yields_zero_signal_and_sensitivity(device, pairs, edges):
    geometry = RingGeometry((1, 1), 8, 60.0, detector_pairs=pairs)
    model = RingPET(
        geometry, layout="HW", execution=ExecutionConfig(device=device, differentiable=True),
        tof=PETTimeOfFlight(bin_edges_ps=edges, coincidence_fwhm_ps=90.0),
    )
    source = torch.ones(1, 1, device=device, requires_grad=True)
    signal = model(source)
    torch.testing.assert_close(signal, torch.zeros_like(source))
    torch.testing.assert_close(torch.autograd.grad(signal.sum(), source)[0], torch.zeros_like(source))
    torch.testing.assert_close(model.reconstruct(torch.ones_like(signal), background=1.0), torch.zeros_like(source))


@pytest.mark.parametrize("edges", [(), (0,), (0, 0), (1, 0), (0, math.nan), (0, math.inf, math.inf), (False, 1)])
def test_tof_rejects_invalid_edges(edges):
    with pytest.raises((TypeError, ValueError)):
        PETTimeOfFlight(bin_edges_ps=edges, coincidence_fwhm_ps=90.0)


@pytest.mark.parametrize("fwhm", [0.0, -1.0, math.nan, math.inf, False])
def test_tof_rejects_invalid_coincidence_resolution(fwhm):
    with pytest.raises((TypeError, ValueError)):
        PETTimeOfFlight(bin_edges_ps=(-15, 15), coincidence_fwhm_ps=fwhm)


@pytest.mark.parametrize("offset", [False, math.inf, (0.0, math.nan), (0.0, 1.0, 2.0)])
def test_tof_rejects_invalid_timing_offsets(offset):
    geometry = RingGeometry((1, 1), 4, 60.0, detector_pairs=((0, 2), (1, 3)))
    with pytest.raises((TypeError, ValueError)):
        tof = PETTimeOfFlight(bin_edges_ps=(-15.0, 15.0), coincidence_fwhm_ps=90.0, timing_offset_ps=offset)
        RingPET(geometry, tof=tof, execution=ExecutionConfig(device="cpu"))
