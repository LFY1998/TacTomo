import importlib.util
import math

import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.ct import ConeBeamGeometry, ConeBeamProjector, FDKReconstructor
from tactomo.ct.components.filters import FDKFilter


DEVICES = (
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            not torch.cuda.is_available() or importlib.util.find_spec("cupy") is None,
            reason="CUDA and CuPy are required",
        ),
    ),
)


@pytest.mark.parametrize("device", DEVICES)
def test_cone_joseph_handles_singleton_axes_and_physical_lengths(device):
    geometry = ConeBeamGeometry(
        volume_size=(5, 9, 1),
        n_angles=3,
        detector_size=(1, 1),
        detector_spacing=(1, 1),
        source_distance=30,
        detector_distance=20,
        angle_range=(0.0, 0.1),
        voxel_size=(0.8, 0.9, 2.3),
    )
    projector = ConeBeamProjector(geometry, layout="XYZ", execution=ExecutionConfig(device=device, differentiable=True))
    volume = torch.ones(geometry.volume_size, device=device, requires_grad=True)
    projection = projector(volume)
    # Each central ray enters and exits through the two X faces of the object.
    expected = torch.as_tensor(4.0 / np.cos(geometry.angles), device=device)
    torch.testing.assert_close(projection[:, 0, 0], expected, rtol=1e-6, atol=1e-6)
    projection.sum().backward()
    torch.testing.assert_close(volume.grad.sum(), expected.sum())


@pytest.mark.parametrize("device", DEVICES)
def test_cone_projector_transpose_and_fdk_gradient(device):
    geometry = ConeBeamGeometry(
        volume_size=(7, 9, 6),
        n_angles=18,
        detector_size=(17, 12),
        detector_spacing=(0.91, 1.13),
        source_distance=36.4,
        detector_distance=17.8,
        detector_offset=(-0.63, 1.19),
        voxel_size=(0.62, 0.81, 1.17),
        angle_range=(0.31, 0.31 + math.tau),
    )
    projector = ConeBeamProjector(geometry, layout="BCXYZ", execution=ExecutionConfig(device=device, differentiable=True))
    fdk = FDKReconstructor(projector)
    generator = torch.Generator(device=device).manual_seed(21)
    volume = torch.randn((2, 1, *geometry.volume_size), generator=generator, device=device)
    volume.requires_grad_()
    random_projections = torch.randn(
        (2, 1, *projector.projection_shape), generator=generator, device=device
    )
    projections = projector(volume)
    adjoint = projector.adjoint(random_projections)
    torch.testing.assert_close(
        (projections * random_projections).sum(), (volume * adjoint).sum(), rtol=2e-5, atol=5e-5
    )
    torch.testing.assert_close(torch.autograd.grad(projections, volume, random_projections)[0], adjoint)

    random_projections.requires_grad_()
    reconstructed = fdk.reconstruct(random_projections)
    grad = torch.autograd.grad(reconstructed, random_projections, volume)[0]
    torch.testing.assert_close(
        (reconstructed * volume).sum(), (random_projections * grad).sum(), rtol=2e-5, atol=5e-5
    )


def _sphere_projections(geometry, center, radius):
    """Independent analytic ray/sphere intersections on the physical detector grid."""
    cos = np.cos(geometry.angles.astype(np.float64))[:, None, None]
    sin = np.sin(geometry.angles.astype(np.float64))[:, None, None]
    nu, nv = geometry.detector_size
    du, dv = geometry.detector_spacing
    ou, ov = geometry.detector_offset
    u = ((np.arange(nu) - (nu - 1) / 2) * du + ou)[None, :, None]
    v = ((np.arange(nv) - (nv - 1) / 2) * dv + ov)[None, None, :]
    sdd = geometry.source_distance + geometry.detector_distance
    ray_length = np.sqrt(sdd**2 + u**2 + v**2)
    x, y, z = center
    rx = x + geometry.source_distance * cos
    ry = y + geometry.source_distance * sin
    dot = (rx * (sdd * cos - u * sin) + ry * (sdd * sin + u * cos) + z * v) / ray_length
    impact_squared = rx**2 + ry**2 + z**2 - dot**2
    return torch.from_numpy((2 * np.sqrt(np.maximum(0.0, radius**2 - impact_squared))).astype(np.float32))


@pytest.mark.parametrize("scan_range", [math.tau, math.radians(232)])
def test_cone_fdk_recovers_attenuation_and_orientation(scan_range):
    start = 0.31
    params = dict(
        volume_size=(30, 32, 17),
        n_angles=100,
        detector_size=(72, 39),
        detector_spacing=(0.64, 0.84),
        source_distance=44,
        detector_distance=26,
        detector_offset=(1.28, -0.84),
        voxel_size=(0.72, 0.80, 0.86),
    )
    geometry = ConeBeamGeometry(**params, angle_range=(start, start + scan_range))
    reverse = ConeBeamGeometry(**params, angle_range=(start + scan_range, start))
    sphere_center = (2.55, -3.0, 1.10)
    radius = 5.6
    measurements = _sphere_projections(geometry, sphere_center, radius)
    original = measurements.clone()
    result = FDKReconstructor(ConeBeamProjector(geometry, layout="XYZ", execution=ExecutionConfig(device="cpu"))).reconstruct(measurements)
    reversed_result = FDKReconstructor(ConeBeamProjector(reverse, layout="XYZ", execution=ExecutionConfig(device="cpu"))).reconstruct(
        _sphere_projections(reverse, sphere_center, radius)
    )
    axes = [
        (torch.arange(size) - (size - 1) / 2) * step - center
        for size, step, center in zip(geometry.volume_size, geometry.voxel_size, sphere_center)
    ]
    grid = torch.meshgrid(*axes, indexing="ij")
    squared_distance = sum(component.square() for component in grid)
    interior = squared_distance < (radius - 1.2) ** 2
    exterior = squared_distance > (radius + 1.6) ** 2
    assert (result[interior].mean() - 1).abs() < 0.04
    assert (reversed_result[interior].mean() - 1).abs() < 0.04
    assert result[exterior].abs().mean() < 0.04
    torch.testing.assert_close(measurements, original, rtol=0, atol=0)
    if geometry.includes_endpoint:
        torch.testing.assert_close(reversed_result, result, rtol=2e-4, atol=2e-5)


def test_fdk_filter_rejects_insufficient_scan():
    geometry = ConeBeamGeometry(
        volume_size=(4, 4, 4),
        n_angles=4,
        detector_size=(8, 7),
        detector_spacing=(1.0, 1.0),
        source_distance=10,
        detector_distance=5,
        angle_range=(0, math.pi),
    )
    with pytest.raises(ValueError, match="FDK requires at least .* degrees"):
        FDKFilter()(torch.zeros((geometry.n_angles, *geometry.detector_size)), geometry)
