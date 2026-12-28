"""Check direct helical rebinning against independently evaluated physical rays."""

import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from tactomo.ct import ConeBeamGeometry, FanBeamGeometry, ParallelBeamGeometry
from tactomo.ct.tools import HelicalRebinPlan, helical_to_fan_slice, helical_to_parallel_slice


_CUDA = pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))


def _gaussian_projection(origin, direction):
    """Infinite-line integrals of two offset, anisotropic 3D Gaussians."""
    direction = direction / np.linalg.norm(direction, axis=-1, keepdims=True)
    result = 0.0
    for center, scale, amplitude in (
        ((4.3, -4.7, 7.6), (1.3, 2.2, 2.7), 0.9),
        ((-0.7, -1.4, 8.9), (2.1, 1.1, 3.8), 0.55),
    ):
        point = (origin - center) / scale
        ray = direction / scale
        a = np.sum(ray**2, axis=-1)
        b = np.sum(point * ray, axis=-1)
        c = np.sum(point**2, axis=-1)
        result += amplitude * np.sqrt(math.tau / a) * np.exp(-0.5 * (c - b**2 / a))
    return result


def _cone_projection(geometry):
    origin, panel, step_u, step_v = geometry.view_vectors.reshape(-1, 4, 3).transpose(1, 0, 2)
    n_u, n_v = geometry.detector_size
    u = np.arange(n_u) - (n_u - 1) / 2
    v = np.arange(n_v) - (n_v - 1) / 2
    source = origin[:, None, None, :]
    detector = panel[:, None, None, :] + step_u[:, None, None, :] * u[None, :, None, None]
    detector = detector + step_v[:, None, None, :] * v[None, None, :, None]
    return _gaussian_projection(source, detector - source)


def _axial_projection(geometry, z):
    first, panel, step = geometry.view_vectors.reshape(-1, 3, 2).transpose(1, 0, 2)
    u = np.arange(geometry.n_detectors) - geometry.detector_center
    detector = panel[:, None, :] + step[:, None, :] * u[None, :, None]
    if isinstance(geometry, FanBeamGeometry):
        origin, direction = first[:, None, :], detector - first[:, None, :]
    else:
        origin, direction = detector, first[:, None, :]
    origin = np.concatenate((origin, np.full((*origin.shape[:-1], 1), z)), axis=-1)
    direction = np.pad(direction, ((0, 0), (0, 0), (0, 1)))
    return _gaussian_projection(origin, direction)


@pytest.mark.parametrize("rotation,travel", [(1, 1.5), (-1, -1.5)])
@pytest.mark.parametrize("target_type", ["fan", "parallel"])
def test_helical_rebin_matches_independent_axial_line_integrals(rotation, travel, target_type):
    source = ConeBeamGeometry.from_helix(
        (16, 14, 11), 361, (51, 17), detector_spacing=(0.55, 0.60),
        source_distance=95.0, detector_distance=55.0, axial_travel_per_turn=travel,
        angle_range=(0.27, 0.27 + rotation * 3 * math.tau), angle_endpoint=True,
        detector_offset=(0.39, -0.42), volume_center=(2.0, -3.0, 8.0),
    )
    if target_type == "fan":
        target = FanBeamGeometry(
            (14, 16), 41, 33, 88.0, 48.0, detector_spacing=0.52, detector_offset=-0.26,
            angle_range=(-0.29, -0.29 + math.tau), image_center=(2.0, -3.0),
        )
        rebin = helical_to_fan_slice
    else:
        target = ParallelBeamGeometry(
            (14, 16), 37, 35, detector_spacing=0.32, detector_offset=0.19,
            angle_range=(0.46, 0.46 - math.pi), image_center=(2.0, -3.0),
        )
        rebin = helical_to_parallel_slice
    z = 8.23
    values, covered = rebin(_cone_projection(source), source, target, z=z, return_mask=True)
    expected = _axial_projection(target, z)
    assert isinstance(values, np.ndarray) and values.dtype == np.float64
    assert covered.shape == values.shape == expected.shape
    assert covered.dtype == np.bool_ and covered.all()
    assert np.linalg.norm(values - expected) / np.linalg.norm(expected) < 0.015


@pytest.mark.parametrize("method,other_view,first_weight", [("180li", 18, 0.5), ("360li", 36, 0.75)])
def test_single_row_axial_weights_use_the_selected_view_family(method, other_view, first_weight):
    phase = 0.27
    source = ConeBeamGeometry.from_helix(
        (16, 14, 11), 73, (1, 1), detector_spacing=(1.0, 1.0),
        source_distance=95.0, detector_distance=55.0, axial_travel_per_turn=-4.0,
        angle_range=(phase, phase - 2 * math.tau), angle_endpoint=True, start_z=2.0,
    )
    fan = FanBeamGeometry((14, 16), 1, 1, 95.0, 55.0, angle_range=(phase, phase - 0.3))
    target = FanBeamGeometry.from_vectors((14, 16), 1, fan.view_vectors)
    height = source.view_vectors[:, 2]
    data = torch.from_numpy(9.0 + height).reshape(-1, 1, 1).requires_grad_()
    output = helical_to_fan_slice(data, source, target, z=1.0, method=method)
    torch.testing.assert_close(output, torch.full_like(output, 10.0), atol=1e-12, rtol=0)
    gradient, = torch.autograd.grad(output.sum(), data)
    expected_gradient = torch.zeros_like(data)
    expected_gradient[0] = first_weight
    expected_gradient[other_view] = 1 - first_weight
    torch.testing.assert_close(gradient, expected_gradient, atol=1e-12, rtol=0)


def test_helical_rebin_corrects_oblique_path_length_for_axially_invariant_field():
    phase = 0.19
    source = ConeBeamGeometry.from_helix(
        (16, 14, 31), 61, (1, 9), detector_spacing=(1.0, 4.0),
        source_distance=30.0, detector_distance=20.0, axial_travel_per_turn=4.0,
        angle_range=(phase, phase + 2 * math.tau), angle_endpoint=True, start_z=-4.0,
    )
    target = FanBeamGeometry((14, 16), 1, 1, 30.0, 20.0, angle_range=(phase, phase + 0.2))
    origin, panel, _, step_v = source.view_vectors.reshape(-1, 4, 3).transpose(1, 0, 2)
    row = np.arange(source.detector_size[1]) - (source.detector_size[1] - 1) / 2
    ray = (panel - origin)[:, None, :] + row[None, :, None] * step_v[:, None, :]
    data = np.linalg.norm(ray, axis=-1) / np.linalg.norm(ray[..., :2], axis=-1)
    # All measured rays share a unit central XY path integral, but the target
    # height can only be reached by oblique rows near the end of the scan.
    output = helical_to_fan_slice(data[:, None, :], source, target, z=10.8, method="360li")
    np.testing.assert_allclose(output, [[1.0]], atol=1e-12, rtol=0)


def _affine_cylinder_projection(geometry):
    """Integrate a cylinder centered at (5, 0) whose attenuation is 3 + 0.07 z."""
    origin, panel, _, step_v = geometry.view_vectors.reshape(-1, 4, 3).transpose(1, 0, 2)
    rows = np.arange(geometry.detector_size[1]) - geometry.detector_center[1]
    ray = (panel - origin)[:, None, :] + rows[None, :, None] * step_v[:, None, :]
    transverse_length = np.linalg.norm(ray[..., :2], axis=-1)
    direction = ray[..., :2] / transverse_length[..., None]
    center = np.array((5.0, 0.0)) - origin[:, None, :2]
    along = np.sum(center * direction, axis=-1)
    perpendicular = center - along[..., None] * direction
    chord = 2 * np.sqrt(np.maximum(0.0, 2.0**2 - np.sum(perpendicular**2, axis=-1)))
    midpoint_z = origin[:, None, 2] + along * ray[..., 2] / transverse_length
    physical_length = chord * np.linalg.norm(ray, axis=-1) / transverse_length
    return (physical_length * (3.0 + 0.07 * midpoint_z))[:, None, :]


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("target_type", ["fan", "parallel"])
def test_cone_linear_cancels_affine_obliquity(sign, target_type):
    source = ConeBeamGeometry.from_helix(
        (32, 30, 41), 73, (1, 17), detector_spacing=(1.0, 2.0),
        source_distance=30.0, detector_distance=20.0, axial_travel_per_turn=sign * 8.0,
        angle_range=(0, sign * 2 * math.tau), angle_endpoint=True, start_z=-sign * 11.0,
    )
    if target_type == "fan":
        target = FanBeamGeometry((30, 32), 1, 1, 30.0, 20.0)
        rebin = helical_to_fan_slice
    else:
        target = ParallelBeamGeometry((30, 32), 1, 1, angle_range=(math.pi / 2, math.pi))
        rebin = helical_to_parallel_slice
    data = _affine_cylinder_projection(source)

    # The target central ray crosses a four-unit chord. The source poses for
    # this line include both slope signs at Z=0 and only one at Z=±11.
    legacy, legacy_mask = rebin(data, source, target, z=0, method="180li", return_mask=True)
    corrected, mask = rebin(data, source, target, z=0, method="cone-linear", return_mask=True)
    assert abs(legacy.item() - 12.0) > 0.04
    np.testing.assert_array_equal(mask, legacy_mask)
    np.testing.assert_allclose(corrected, [[12.0]], atol=1e-10, rtol=0)

    legacy = rebin(data, source, target, z=sign * 11.0, method="180li")
    corrected = rebin(data, source, target, z=sign * 11.0, method="cone-linear")
    np.testing.assert_array_equal(corrected, legacy)


@pytest.fixture
def narrow_helix():
    return ConeBeamGeometry.from_helix(
        (12, 10, 15), 73, (13, 5), detector_spacing=(0.9, 0.8),
        source_distance=27.0, detector_distance=14.0, axial_travel_per_turn=1.6,
        angle_range=(0.3, 0.3 + 3 * math.tau), angle_endpoint=True,
        detector_offset=(0.18, 0.12), volume_center=(1.8, -0.5, 6.0),
    )


@pytest.mark.parametrize("method", ["180li", "cone-linear"])
@pytest.mark.parametrize("device", ["cpu", _CUDA])
def test_helical_rebin_keeps_leading_axes_and_backpropagates_covered_rays(narrow_helix, device, method):
    target = ParallelBeamGeometry(
        (10, 12), 23, 19, detector_spacing=0.75, image_center=(1.8, -0.5),
    )
    shape = (3, 2, narrow_helix.n_views, *narrow_helix.detector_size)
    generator = torch.Generator().manual_seed(67)
    sample = torch.rand(shape, dtype=torch.float64, generator=generator).transpose(0, 1)
    cpu_input = sample.requires_grad_()
    options = dict(z=6.17, method=method, fill_value=-2.0, return_mask=True)
    expected, expected_mask = helical_to_parallel_slice(cpu_input, narrow_helix, target, **options)
    expected_gradient, = torch.autograd.grad(expected.sum(), cpu_input)

    data = sample.detach().to(device).requires_grad_()
    output, covered = helical_to_parallel_slice(data, narrow_helix, target, ray_chunk_size=127, **options)
    assert output.shape == (2, 3, 23, 19) and output.dtype == data.dtype
    assert output.device == covered.device == data.device
    assert covered.any() and not covered.all()
    torch.testing.assert_close(covered.cpu(), expected_mask)
    torch.testing.assert_close(output.cpu(), expected, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(output[..., ~covered], torch.full_like(output[..., ~covered], -2.0))
    gradient, = torch.autograd.grad(output.sum(), data)
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    torch.testing.assert_close(gradient.cpu(), expected_gradient, atol=1e-9, rtol=1e-9)


def test_rebin_uses_calibrated_detector_directions_and_source_orbit_center(narrow_helix):
    target = FanBeamGeometry(
        (10, 12), 18, 11, 27.0, 14.0, detector_spacing=0.71, image_center=(1.8, -0.5),
    )
    data = np.random.default_rng(47).random((narrow_helix.n_views, *narrow_helix.detector_size))
    vectors = narrow_helix.view_vectors.reshape(-1, 4, 3)
    vectors[::2, 3] *= -1
    vectors[1::3, 2] *= -1
    measured_data = data.copy()
    measured_data[::2] = measured_data[::2, :, ::-1].copy()
    measured_data[1::3] = measured_data[1::3, ::-1, :].copy()
    calibrated = ConeBeamGeometry.from_vectors(
        narrow_helix.volume_size, narrow_helix.detector_size, vectors.reshape(-1, 12),
        volume_center=(2.4, -1.75, 6.0),
    )
    expected = helical_to_fan_slice(data, narrow_helix, target, z=6.17)
    output = helical_to_fan_slice(measured_data, calibrated, target, z=6.17)
    np.testing.assert_allclose(output, expected, atol=1e-10, rtol=0)


def test_helical_rebin_reports_unmeasured_rays_and_checks_units_and_axis_order(narrow_helix):
    target = FanBeamGeometry(
        (10, 12), 18, 19, 27.0, 14.0, detector_spacing=1.1, image_center=(1.8, -0.5),
    )
    data = np.ones((narrow_helix.n_views, *narrow_helix.detector_size), dtype=np.float32)
    with pytest.raises(ValueError, match="cover|outside|measured"):
        helical_to_fan_slice(data, narrow_helix, target, z=6.0)
    output, covered = helical_to_fan_slice(data, narrow_helix, target, z=11.0, fill_value=np.nan, return_mask=True)
    assert not covered.any() and np.isnan(output).all()
    with pytest.raises(ValueError, match="unit"):
        helical_to_fan_slice(data, narrow_helix, replace(target, unit="cm"), z=6.0)
    with pytest.raises(ValueError, match="trailing|shape"):
        helical_to_fan_slice(data.swapaxes(-1, -2), narrow_helix, target, z=6.0)
    with pytest.raises(ValueError, match="finite|z|Z"):
        helical_to_fan_slice(data, narrow_helix, target, z=np.nan)


@pytest.mark.parametrize("device", ["cpu", _CUDA])
@pytest.mark.parametrize("method", ["180li", "360li", "cone-linear", "cone-consistency"])
def test_repeated_plan_reuses_only_geometry_and_supports_higher_gradients(narrow_helix, device, method):
    target = FanBeamGeometry((10, 12), 14, 17, 27.0, 14.0, image_center=(1.8, -0.5))
    options = dict(z=6.17, method=method)
    with torch.inference_mode():
        plan = HelicalRebinPlan(narrow_helix, target, device=device, ray_chunk_size=89, **options)
    shape = (2, narrow_helix.n_views, *narrow_helix.detector_size)
    for dtype in (torch.float32, torch.float64):
        samples = torch.randn(*shape, device=device, dtype=dtype).requires_grad_()
        output, mask = plan(samples, fill_value=0, return_mask=True)
        expected, coverage = helical_to_fan_slice(
            samples.detach(), narrow_helix, target, fill_value=0, return_mask=True, **options,
        )
        torch.testing.assert_close(output, expected)
        torch.testing.assert_close(mask, coverage)
        mask.fill_(False)
        assert plan(samples, fill_value=0, return_mask=True)[1].any()
        derivative, = torch.autograd.grad(output.square().sum() / 2, samples, create_graph=True)
        hessian_product, = torch.autograd.grad(derivative, samples, samples.detach())
        torch.testing.assert_close(hessian_product, derivative)
        torch.testing.assert_close((derivative * samples).sum(), output.square().sum())
    with pytest.raises(ValueError, match="coverage"):
        plan(samples)


def test_helical_plan_preserves_numpy_dispatch_and_zero_length_batch(narrow_helix):
    target = ParallelBeamGeometry((10, 12), 11, 13, image_center=(1.8, -0.5))
    plan = HelicalRebinPlan(narrow_helix, target, z=6)
    samples = np.zeros((0, narrow_helix.n_views, *narrow_helix.detector_size), np.float32)
    output, mask = plan(samples, fill_value=0, return_mask=True)
    assert isinstance(output, np.ndarray) and output.shape == (0, 11, 13)
    assert isinstance(mask, np.ndarray) and mask.shape == (11, 13)
