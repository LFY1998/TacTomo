"""Verify 3D CT projection tools against independently generated acquisitions."""

from dataclasses import replace
import math

import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.ct import CTSimulator, ConeBeamGeometry, OSSARTConfig, ParallelBeamGeometry
from tactomo.ct.tools import cone_to_fan_slice, reproject


_CUDA = pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))


@pytest.mark.parametrize("device", ["cpu", _CUDA])
def test_central_cone_ray_integrals_match_the_same_transverse_fan_slice(device):
    geometry = ConeBeamGeometry(
        (11, 9, 5), 24, (17, 7), (0.95, 1.2), 28.0, 14.0, voxel_size=(0.8, 0.8, 1.0),
        detector_offset=(0.21, 1.2), volume_center=(2.2, -1.1, 6.0),
        angle_range=(0.17, 0.17 - math.tau), angle_endpoint=True,
    )
    execution = ExecutionConfig(device=device)
    cone = CTSimulator(geometry, layout="XYZ", execution=execution)
    volume = torch.zeros(geometry.volume_size, device=device)
    volume[2:7, 1:4, 2] = 1
    volume[3:9, 4:8, 2] = 0.7
    cone_data = cone.project(volume)
    line_integrals, fan_geometry = cone_to_fan_slice(cone_data, geometry)
    assert (fan_geometry.image_size, fan_geometry.image_center) == ((9, 11), (2.2, -1.1))
    fan = CTSimulator(fan_geometry, layout="HW", execution=execution)
    torch.testing.assert_close(line_integrals, fan.project(volume[:, :, 2].T), atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(line_integrals, cone_data[..., 2], atol=0, rtol=0)


def test_calibrated_panel_can_select_a_different_row_in_each_view():
    circular = ConeBeamGeometry((6, 8, 4), 3, (5, 7), (0.7, 1.0), 20.0, 10.0)
    vectors = circular.view_vectors.reshape(3, 4, 3)
    vectors[:, 1, 2] += [1.0, -2.0, 0.0]
    vectors[:, 3, :2] += [0.1, 0.06]
    measured = ConeBeamGeometry.from_vectors(circular.volume_size, circular.detector_size, vectors.reshape(3, 12))
    data = np.broadcast_to(np.arange(7, dtype=np.float64), (2, 3, 5, 7)).copy()
    values, fan = cone_to_fan_slice(data, measured)
    np.testing.assert_array_equal(values, np.broadcast_to(np.array([2.0, 5.0, 3.0])[None, :, None], (2, 3, 5)))
    expected_centers = vectors[:, 1, :2] + np.array([[-1], [2], [0]]) * vectors[:, 3, :2]
    np.testing.assert_allclose(fan.view_vectors[:, 2:4], expected_centers, atol=1e-14)


@pytest.mark.parametrize("device", ["cpu", _CUDA])
def test_virtual_fan_row_is_explicit_and_uses_matching_gradient_weights(device):
    geometry = ConeBeamGeometry((6, 6, 5), 4, (7, 4), (0.8, 1.0), 20.0, 10.0)
    data = torch.arange(4, dtype=torch.float64, device=device).expand(2, 4, 7, 4).clone().requires_grad_()
    with pytest.raises(ValueError, match="virtual row"):
        cone_to_fan_slice(data, geometry)
    plane, _ = cone_to_fan_slice(data, geometry, interpolation="linear")
    torch.testing.assert_close(plane, torch.full_like(plane, 1.5))
    gradient, = torch.autograd.grad(plane.sum(), data)
    torch.testing.assert_close(gradient, data.new_tensor((0.0, 0.5, 0.5, 0.0)).expand_as(data))
    with pytest.raises(ValueError, match="outside the acquired"):
        cone_to_fan_slice(data, replace(geometry, detector_offset=(0.0, 7.0)), interpolation="linear")


@pytest.mark.parametrize("device", ["cpu", _CUDA])
def test_helical_and_circular_acquisitions_can_be_reprojected_on_a_shared_grid(device):
    geometry = ConeBeamGeometry((10, 10, 9), 36, (15, 15), (1.0, 1.0), 25.0, 12.0)
    helix = ConeBeamGeometry.from_helix(
        geometry.volume_size, 48, geometry.detector_size, detector_spacing=(1.0, 1.0),
        source_distance=25.0, detector_distance=12.0, axial_travel_per_turn=2.5,
        angle_range=(0.0, 2 * math.tau),
    )
    execution = ExecutionConfig(device=device, differentiable=True)
    config = OSSARTConfig(max_iterations=6, n_subsets=6, tolerance=0, nonnegative=False)
    circular = CTSimulator(geometry, layout="XYZ", execution=execution, reconstruction=config)
    spiral = CTSimulator(helix, layout="XYZ", execution=execution, reconstruction=config)
    volume = torch.zeros(geometry.volume_size, device=device)
    volume[3:7, 3:6, 2:5] = 1.0
    volume[4:8, 6:8, 5:7] = 0.5
    for source, target in ((circular, spiral), (spiral, circular)):
        source_data = source.project(volume).requires_grad_()
        expected = target.project(volume)
        estimate = reproject(source_data, source, target)
        assert estimate.shape == expected.shape
        assert torch.linalg.vector_norm(estimate - expected) / torch.linalg.vector_norm(expected) < 0.10
        gradient, = torch.autograd.grad(estimate.square().sum(), source_data)
        assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    with pytest.raises(ValueError, match="shared XY plane"):
        cone_to_fan_slice(spiral.project(volume), helix)
    shifted = CTSimulator(replace(geometry, volume_center=(0.25, 0.0, 0.0)), layout="XYZ", execution=execution)
    with pytest.raises(ValueError, match="matching image grids"):
        reproject(spiral.project(volume), spiral, shifted)


@pytest.mark.parametrize("device", ["cpu", _CUDA])
def test_reproject_helical_axial_volume_index_on_a_rectangular_parallel_grid(device):
    helix = ConeBeamGeometry.from_helix(
        (10, 8, 7), 48, (15, 13), detector_spacing=(1.0, 1.0), source_distance=25.0, detector_distance=12.0,
        axial_travel_per_turn=1.7, angle_range=(0.0, 2 * math.tau), volume_center=(2.0, -3.0, 5.0),
    )
    execution = ExecutionConfig(device=device)
    spiral = CTSimulator(
        helix, layout="BXYZ", execution=execution,
        reconstruction=OSSARTConfig(max_iterations=7, n_subsets=6, tolerance=0),
    )
    parallel = CTSimulator(
        ParallelBeamGeometry((8, 10), 40, 15, image_center=(2.0, -3.0)), layout="BHW", execution=execution,
    )
    volume = torch.zeros((2, *helix.volume_size), device=device)
    volume[0, 2:7, 1:3, 3:6] = 1.0
    volume[1, 5:8, 2:6, 2:5] = 0.9
    data = spiral.project(volume)
    estimate = reproject(data, spiral, parallel, axial_slice=3)
    expected = parallel.project(volume[..., 3].transpose(-2, -1))
    assert estimate.shape == expected.shape == (2, 40, 15)
    assert (estimate - expected).norm() / expected.norm() < 0.13
    with pytest.raises(ValueError, match="Z index"):
        reproject(data, spiral, parallel, axial_slice=7)
