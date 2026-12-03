"""Check physical 2D rays, projection transposes, and reconstruction view order."""

import math

import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.ct import (
    CTSimulator,
    FBPConfig,
    FanBeamGeometry,
    OSSARTConfig,
    ParallelBeamGeometry,
    PhotonCountingDetector,
    SpectralCT,
    XRaySpectrum,
)


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("CUDA is unavailable")
        pytest.importorskip("cupy")
    return torch.device(request.param)


_GEOMETRIES = pytest.mark.parametrize("geometry_type", (FanBeamGeometry, ParallelBeamGeometry), ids=("fan", "parallel"))


def _calibrated(geometry_type):
    angle = np.array([0.17, 0.34, 0.68, 0.91, 1.28, 1.46, 1.69, 2.10, 2.43, 2.81, 3.02])
    normal = np.column_stack((np.cos(angle), np.sin(angle)))
    tangent = np.column_stack((-normal[:, 1], normal[:, 0]))
    change = np.linspace(-1.0, 1.0, len(angle))[:, None]
    image_center = (12.2, -18.5)
    if geometry_type is FanBeamGeometry:
        first = image_center - (26.0 + change) * normal + 0.4 * tangent
        center = image_center + 14.0 * normal + change * tangent
        step = (0.9 + 0.03 * change) * tangent + 0.08 * normal
    else:
        first = (1.6 + 0.3 * change) * tangent + 0.08 * normal
        center = image_center + change * normal + 13.0 * tangent
        step = (0.72 + 0.04 * change) * normal + 0.06 * tangent
    vectors = np.concatenate((first, center, step), axis=-1)
    return geometry_type.from_vectors((9, 14), 23, vectors, pixel_size=0.7, image_center=image_center)


def _box_lengths(geometry):
    first, center, step = geometry.view_vectors.reshape(-1, 3, 2).transpose(1, 0, 2)
    detector_index = np.arange(geometry.n_detectors) - (geometry.n_detectors - 1) / 2
    detector_points = center[:, None, :] + detector_index[None, :, None] * step[:, None, :]
    if isinstance(geometry, FanBeamGeometry):
        start = first[:, None, :]
        direction = detector_points - start
        entry, exit = 0.0, 1.0
    else:
        start = detector_points
        direction = first[:, None, :]
        entry, exit = -np.inf, np.inf
    half_extent = np.asarray(geometry.img_size_2d[::-1]) * (geometry.pixel_size / 2)
    lower = geometry.image_center - half_extent
    upper = geometry.image_center + half_extent
    parallel = direction == 0
    outside = ((start < lower) | (start > upper)) & parallel
    with np.errstate(divide="ignore", invalid="ignore"):
        low, high = (lower - start) / direction, (upper - start) / direction
    start_t = np.maximum(entry, np.where(parallel, -np.inf, np.minimum(low, high)).max(-1))
    stop_t = np.minimum(exit, np.where(parallel, np.inf, np.maximum(low, high)).min(-1))
    return np.where(outside.any(-1), 0, np.maximum(0, stop_t - start_t) * np.linalg.norm(direction, axis=-1))


@_GEOMETRIES
def test_calibrated_rays_match_analytic_box_and_adjoint(device, geometry_type):
    geometry = _calibrated(geometry_type)
    system = CTSimulator(geometry, layout="HW", execution=ExecutionConfig(device=device, differentiable=True))
    image = torch.ones(geometry.img_size_2d, device=device, requires_grad=True)
    actual = system.project(image)
    expected = torch.from_numpy(_box_lengths(geometry)).to(device=device, dtype=image.dtype)
    assert (expected == 0).any() and (expected > 1).any()
    torch.testing.assert_close(actual, expected, atol=3e-5, rtol=2e-5)
    assert isinstance(system.reconstruction_config, OSSARTConfig)

    probe = torch.rand(actual.shape, generator=torch.Generator(device).manual_seed(9), device=device)
    adjoint = system.adjoint(probe)
    gradient, = torch.autograd.grad(actual, image, probe)
    torch.testing.assert_close(gradient, adjoint, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close((actual * probe).sum(), (image * adjoint).sum(), atol=2e-6, rtol=3e-6)


@_GEOMETRIES
def test_ideal_vectors_preserve_operator_and_acquisition_order(device, geometry_type):
    fan = geometry_type is FanBeamGeometry
    ideal = geometry_type(
        (10, 13), 13, 24, detector_spacing=0.91, detector_offset=0.3, pixel_size=0.64,
        angle_range=(0.17, 0.17 + (math.tau if fan else math.pi)),
        **({"source_distance": 29., "detector_distance": 20.} if fan else {}),
    )
    order = np.array([9, 1, 12, 0, 7, 1])
    vectors = ideal.view_vectors[order]
    geometry = geometry_type.from_vectors(ideal.img_size_2d, ideal.n_detectors, vectors, pixel_size=ideal.pixel_size)
    np.testing.assert_array_equal(geometry.view_vectors, vectors)
    vectors.fill(0)
    execution = ExecutionConfig(device=device)
    base = CTSimulator(ideal, execution=execution)
    calibrated = CTSimulator(geometry, execution=execution)
    generator = torch.Generator(device).manual_seed(62)
    image = torch.rand((2, 2, *ideal.img_size_2d), generator=generator, device=device)
    full = base.project(image)
    rows = torch.as_tensor(order, device=device)
    torch.testing.assert_close(calibrated.project(image), full.index_select(2, rows), atol=3e-5, rtol=3e-5)
    probe = torch.rand((2, 2, len(order), ideal.n_detectors), generator=generator, device=device)
    padded = torch.zeros_like(full).index_add_(2, rows, probe)
    torch.testing.assert_close(calibrated.adjoint(probe), base.adjoint(padded), atol=3e-5, rtol=3e-5)


def test_fan_segments_stop_at_source_and_detector():
    geometry = FanBeamGeometry.from_vectors((1, 4), 1, [[-10, 0, 0, 0, 0, 1], [0, 0, 10, 0, 0, 1]])
    system = CTSimulator(geometry, layout="HW", execution=ExecutionConfig(device="cpu"))
    torch.testing.assert_close(system.project(torch.tensor([[1.0, 1.0, 3.0, 3.0]])), torch.tensor([[2.0], [6.0]]))


@_GEOMETRIES
def test_calibrated_os_sart_refines_projections_and_propagates_gradients(device, geometry_type):
    geometry = _calibrated(geometry_type)
    system = CTSimulator(
        geometry, layout="HW", execution=ExecutionConfig(device=device, differentiable=True),
        reconstruction=OSSARTConfig(max_iterations=6, n_subsets=3, tolerance=0, shuffle_subsets=False),
    )
    image = torch.zeros(geometry.img_size_2d, device=device)
    image[2:7, 3:8] = 0.9
    image[4:6, 7:10] += 0.4
    projections = system.project(image)
    scale = torch.nn.Parameter(projections.new_tensor(0.7))
    measurements = projections * scale
    estimate = system.reconstruct(measurements)
    residual = (system.project(estimate) - measurements).norm() / measurements.norm()
    assert residual < 0.15
    loss = estimate.square().mean()
    gradient, = torch.autograd.grad(loss, scale)
    torch.testing.assert_close(gradient, (2 * loss / scale).detach(), atol=2e-6, rtol=2e-5)


@_GEOMETRIES
def test_calibrated_planar_checks_analytic_compatibility_and_spectral_paths(geometry_type):
    geometry = _calibrated(geometry_type)
    with pytest.raises(ValueError, match="FBP requires a parameterized scan"):
        CTSimulator(geometry, layout="HW", reconstruction=FBPConfig())

    photons = torch.tensor([800.0, 200.0])
    coeff = torch.tensor([0.031, 0.018])
    scanner = SpectralCT(
        geometry, spectrum=XRaySpectrum(torch.tensor([40.0, 80.0]), photons[None]),
        attenuation_mm_inv=coeff[None], detector=PhotonCountingDetector(),
        execution=ExecutionConfig(device="cpu", differentiable=True),
    )
    image = torch.ones((1, 1, *geometry.img_size_2d), requires_grad=True)
    raw = scanner.simulate(image)
    lengths = torch.from_numpy(_box_lengths(geometry)).float()
    expected = (torch.exp(-lengths[..., None] * coeff) * photons).sum(-1)
    torch.testing.assert_close(raw[0, 0, 0], expected, atol=2e-4, rtol=3e-6)
    assert torch.autograd.grad(raw.sum(), image)[0].abs().sum() > 0
