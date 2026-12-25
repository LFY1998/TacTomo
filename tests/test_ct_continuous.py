"""Physical and optimization checks for continuous planar CT."""

import math
from dataclasses import replace

import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.ct import ContinuousCTProjector, CTSimulator, FanBeamGeometry, ParallelBeamGeometry


_CUDA = pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))


@pytest.mark.parametrize("device", ["cpu", _CUDA])
@pytest.mark.parametrize("beam", ["parallel", "fan"])
def test_constant_field_integrates_physical_distance_through_fov(device, beam):
    options = dict(pixel_size=1.25, detector_spacing=2.0, unit="cm", image_center=(3.0, -4.0))
    if beam == "parallel":
        geometry = ParallelBeamGeometry((6, 8), 1, 15, detector_offset=0.38, **options)
        offsets = (torch.arange(15, dtype=torch.float64) - 7) * 2.0 + 0.38
        lengths = torch.where(offsets.abs() < 5.0, offsets.new_tensor(7.5), 0.0)
    else:
        geometry = FanBeamGeometry((6, 8), 1, 15, 20.0, 13.0, **options)
        slope = ((torch.arange(15, dtype=torch.float64) - 7) * 2.0 / 33.0).abs()
        last_x = (3.75 / slope - 20).clamp(max=5.0)
        lengths = (last_x + 5).clamp_min(0) * (1 + slope.square()).sqrt()

    expected = (1.7 * lengths).to(device=device, dtype=torch.float64)[None]
    for coordinates in ("physical", "normalized"):
        projector = ContinuousCTProjector(geometry, device=device, coordinates=coordinates, dtype=torch.float64)
        actual = projector.project(lambda xy: xy.new_full((len(xy), 1), 1.7), samples_per_ray=17)
        torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-11)
        assert actual[0, 0] == actual[0, -1] == 0
        assert actual[0, 7] > 0
    if beam == "fan":
        assert 0 < lengths[4] < lengths[7]


@pytest.mark.parametrize("device", ["cpu", _CUDA])
def test_calibrated_fan_rays_are_finite_source_to_panel_segments(device):
    geometry = FanBeamGeometry.from_vectors(
        (4, 6), 1, [
            (1, 0, 10, 0, 0, 1),
            (-10, 0, 1, 0, 0, 1),
            (-10, 10, -5, 10, 0, 1),
            (-5, 0, 0, 5, 0, 1),
        ],
    )
    projector = ContinuousCTProjector(geometry, device=device)
    actual = projector.project(lambda xy: xy.new_ones(len(xy)), samples_per_ray=5)
    torch.testing.assert_close(actual, actual.new_tensor([[2.0], [4.0], [0.0], [0.0]]))


@pytest.mark.parametrize("device", ["cpu", _CUDA])
@pytest.mark.parametrize("beam", ["parallel", "fan"])
def test_asymmetric_object_agrees_with_native_ct_at_changed_pitch_and_offset(device, beam):
    if device == "cuda":
        pytest.importorskip("cupy")
    geometry_type = ParallelBeamGeometry if beam == "parallel" else FanBeamGeometry
    distances = {} if beam == "parallel" else dict(source_distance=32.0, detector_distance=19.0)
    geometry = geometry_type(
        (44, 54), 5, 67, **distances, pixel_size=0.18, unit="cm", image_center=(8.4, -3.7),
        angle_range=(0.0, 0.83 * math.pi), detector_spacing=0.18, detector_offset=0.39,
    )
    center_xy = torch.tensor(geometry.image_center, device=device)

    def attenuation(xy):
        local = xy - center_xy
        main = ((local - local.new_tensor([1.6, -1.25])) / local.new_tensor([0.62, 0.5])).square().sum(-1)
        secondary = ((local - local.new_tensor([-0.8, 0.8])) / local.new_tensor([0.44, 0.7])).square().sum(-1)
        return (-0.5 * main).exp() + 0.25 * (-0.5 * secondary).exp()

    peaks = []
    for scan in (geometry, replace(geometry, detector_spacing=0.27, detector_offset=0.62)):
        continuous = ContinuousCTProjector(scan, device=device)
        native = CTSimulator(scan, layout="HW", execution=ExecutionConfig(device=device))
        raster = continuous.render(attenuation)
        row, column = torch.unravel_index(raster.argmax(), raster.shape)
        expected_column = (scan.img_size_2d[1] - 1) / 2 + 1.6 / scan.pixel_size
        expected_row = (scan.img_size_2d[0] - 1) / 2 - 1.25 / scan.pixel_size
        assert abs(column.item() - expected_column) <= 0.6
        assert abs(row.item() - expected_row) <= 0.6

        predicted = continuous.project(attenuation, samples_per_ray=256)
        measured = native.project(raster)
        assert (predicted - measured).norm() / measured.norm() < 0.015
        detector_coordinate = 1.6 if beam == "parallel" else -1.25 * 51.0 / 33.6
        detector_peak = scan.detector_center + (detector_coordinate - scan.detector_offset) / scan.detector_spacing
        peaks.append(predicted[0].argmax().item())
        assert abs(peaks[-1] - detector_peak) < 1.0
    assert peaks[0] != peaks[1]


@pytest.mark.parametrize("device", ["cpu", _CUDA])
def test_render_holds_image_center_fov_and_xy_order_at_new_resolution(device):
    geometry = ParallelBeamGeometry((6, 8), 3, 10, pixel_size=1.25, image_center=(3.0, -4.0))
    height, width = 5, 7
    u = (2 * torch.arange(width, device=device, dtype=torch.float64) + 1) / width - 1
    v = (2 * torch.arange(height, device=device, dtype=torch.float64) + 1) / height - 1
    physical = ContinuousCTProjector(geometry, device=device, dtype=torch.float64)
    normalized = ContinuousCTProjector(geometry, device=device, coordinates="normalized", dtype=torch.float64)
    coefficients = torch.tensor([4.0, 0.3, -0.65], device=device, dtype=torch.float64, requires_grad=True)

    def attenuation(xy):
        return coefficients[0] + xy @ coefficients[1:]

    first = physical.render(attenuation, (height, width))
    second = normalized.render(
        lambda xy: attenuation(xy * xy.new_tensor([5, 3.75]) + xy.new_tensor([3, -4])),
        (height, width), point_chunk_size=11, checkpoint=True,
    )
    expected = 4 + 0.3 * (3 + 5 * u[None, :]) - 0.65 * (-4 + 3.75 * v[:, None])
    torch.testing.assert_close(first, expected)
    torch.testing.assert_close(second, expected)
    first_gradient, = torch.autograd.grad(first.square().sum(), coefficients)
    second_gradient, = torch.autograd.grad(second.square().sum(), coefficients)
    torch.testing.assert_close(first_gradient, second_gradient, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("device", ["cpu", _CUDA])
def test_seeded_pairs_jitter_and_projection_gradients_survive_chunking(device):
    geometry = ParallelBeamGeometry((8, 10), 7, 9, detector_spacing=0.7, pixel_size=0.8)
    projector = ContinuousCTProjector(geometry, device=device, coordinates="normalized", dtype=torch.float64)
    measurements = torch.arange(63, device=device, dtype=torch.float64).reshape(7, 9)
    valid = measurements.remainder(4) != 0
    measurements = measurements.masked_fill(~valid, float("nan"))

    def select():
        rng = torch.Generator(device=device).manual_seed(71)
        return projector.sample_rays(measurements, 79, valid_mask=valid, generator=rng)

    batch = select()
    repeated = select()
    assert batch.ray_indices.unique().numel() < batch.ray_indices.numel()
    torch.testing.assert_close(batch.ray_indices, repeated.ray_indices)
    torch.testing.assert_close(batch.measurements, repeated.measurements)
    torch.testing.assert_close(batch.measurements, measurements.flatten()[batch.ray_indices])
    parameters = torch.tensor([0.8, 0.3, -0.23], device=device, dtype=torch.float64, requires_grad=True)

    def simulate(seed, chunk, checkpoint):
        rng = torch.Generator(device=device).manual_seed(seed)
        call_sizes = []

        def attenuation(xy):
            call_sizes.append(xy.shape[0])
            return parameters[0] + parameters[1] * xy[:, 0].square() + parameters[2] * xy[:, 1].sin()

        projections = projector.project(
            attenuation, batch.ray_indices, samples_per_ray=19, jitter=True, generator=rng,
            ray_chunk_size=chunk, checkpoint=checkpoint,
        )
        gradient, = torch.autograd.grad(projections.square().sum(), parameters)
        return projections, gradient, max(call_sizes)

    baseline, baseline_gradient, _ = simulate(79, 79, False)
    chunked, chunked_gradient, largest_call = simulate(79, 5, True)
    other_jitter, _, _ = simulate(80, 5, False)
    assert largest_call <= 5 * 19
    torch.testing.assert_close(chunked, baseline, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(chunked_gradient, baseline_gradient, rtol=1e-12, atol=1e-12)
    assert not torch.allclose(baseline, other_jitter)


@pytest.mark.parametrize("device", ["cpu", _CUDA])
@pytest.mark.parametrize("domain", ["projection", "image"])
def test_each_loss_can_train_an_external_continuous_field(device, domain):
    geometry = FanBeamGeometry((8, 10), 7, 13, 18.0, 11.0, detector_spacing=1.1)
    projector = ContinuousCTProjector(geometry, device=device, coordinates="normalized")
    truth = torch.tensor([0.72, -0.17, 0.26, 0.09], device=device)
    parameters = torch.nn.Parameter(torch.zeros_like(truth))
    optimizer = torch.optim.Adam([parameters], lr=0.055)

    def field(xy, coefficients):
        x, y = xy.unbind(-1)
        return coefficients[0] + coefficients[1] * x + coefficients[2] * y + coefficients[3] * x * y

    target_field = lambda xy: field(xy, truth)
    model = lambda xy: field(xy, parameters)
    target_sinogram = projector.project(target_field, samples_per_ray=20)
    target_image = projector.render(target_field, (11, 13))
    rng = torch.Generator(device=device).manual_seed(14)

    def error():
        return (projector.render(model, target_image.shape) - target_image).square().mean()

    initial = error().item()
    if domain == "projection":
        with torch.no_grad():
            initial_projection_error = (projector.project(model, samples_per_ray=20) - target_sinogram).square().mean()
    for step in range(65):
        optimizer.zero_grad(set_to_none=True)
        if domain == "projection":
            batch = projector.sample_rays(target_sinogram, 48, generator=rng)
            prediction = projector.project(model, batch.ray_indices, samples_per_ray=20, ray_chunk_size=17)
            loss = (prediction - batch.measurements).square().mean()
        else:
            prediction = projector.render(model, target_image.shape, point_chunk_size=37, checkpoint=True)
            loss = (prediction - target_image).square().mean()
        loss.backward()
        if step == 0:
            assert torch.isfinite(parameters.grad).all() and parameters.grad.norm() > 0
        optimizer.step()
    assert error().item() < 0.015 * initial
    if domain == "projection":
        with torch.no_grad():
            final_projection_error = (projector.project(model, samples_per_ray=20) - target_sinogram).square().mean()
        assert final_projection_error < 0.015 * initial_projection_error
