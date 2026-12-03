"""Check measured-view geometry against physical rays and the circular model."""

import math

import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.ct import (
    CTSimulator,
    ConeBeamGeometry,
    FDKConfig,
    OSSARTConfig,
    PhotonCountingDetector,
    SpectralCT,
    XRaySpectrum,
)


_CUDA = pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))


def _circular():
    return ConeBeamGeometry(
        (12, 10, 9), 18, (19, 15), (1.1, 1.3), 42.0, 23.0,
        voxel_size=(0.7, 1.0, 0.85), detector_offset=(0.31, -0.82),
        angle_range=(0.23, 0.23 + math.tau), volume_center=(3.5, -2.5, 1.8),
    )


def _calibrated(ideal, vectors):
    return ConeBeamGeometry.from_vectors(
        ideal.volume_size, ideal.detector_size, vectors, voxel_size=ideal.voxel_size,
        volume_center=ideal.volume_center,
    )


def _tilted():
    ideal = _circular()
    vectors = ideal.view_vectors
    change = np.linspace(-1, 1, len(vectors))
    vectors[:, 2] += 3 * change
    vectors[:, 5] -= 4 * change
    vectors[:, 6:9] *= 1 + 0.04 * change[:, None]
    vectors[:, 8] += 0.07
    vectors[:, 9:12] += 0.08 * vectors[:, 6:9]
    return _calibrated(ideal, vectors[::-1])


def _helix():
    return ConeBeamGeometry.from_helix(
        (12, 10, 9), 48, (19, 15),
        detector_spacing=(1.1, 1.3), source_distance=42.0, detector_distance=23.0,
        axial_travel_per_turn=3.0, angle_range=(0.23, 0.23 + 2 * math.tau),
        voxel_size=(0.7, 1.0, 0.85), detector_offset=(0.31, -0.82),
        volume_center=(3.5, -2.5, 1.8),
    )


@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("advance", [-4.0, 4.0])
@pytest.mark.parametrize("include_last", [False, True])
def test_helical_view_poses_follow_rotation_and_axial_motion(direction, advance, include_last):
    cx, cy, cz = 3.0, -2.0, 7.0
    geometry = ConeBeamGeometry.from_helix(
        (5, 7, 9), 8 + include_last, (11, 13),
        detector_spacing=(1.25, 1.5), source_distance=20.0, detector_distance=10.0,
        axial_travel_per_turn=advance, angle_range=(0.0, direction * 2 * math.tau),
        angle_endpoint=include_last, volume_center=(cx, cy, cz), detector_offset=(0.5, -0.25),
    )
    source, panel, step_u, step_v = geometry.view_vectors.reshape(-1, 4, 3).transpose(1, 0, 2)
    z = cz + (np.arange(geometry.n_views) - (geometry.n_views - 1) / 2) * advance / 4
    np.testing.assert_allclose(source[:, 2], z, atol=1e-13)
    np.testing.assert_allclose(panel[:, 2], z - 0.25, atol=1e-13)
    np.testing.assert_allclose(source[:2, :2], ((cx - 20, cy), (cx, cy - 20 * direction)), atol=1e-13)
    np.testing.assert_allclose(panel[:2, :2], ((cx + 10, cy + 0.5), (cx - 0.5 * direction, cy + 10 * direction)),
                               atol=1e-13)
    np.testing.assert_allclose(step_u[:2], ((0, 1.25, 0), (-1.25 * direction, 0, 0)), atol=1e-13)
    np.testing.assert_allclose(step_v, np.tile((0, 0, 1.5), (geometry.n_views, 1)))
    np.testing.assert_allclose(source[4:, :2], source[:-4, :2], atol=1e-13)


def test_helical_start_z_and_reconstruction_dispatch():
    geometry = ConeBeamGeometry.from_helix(
        (4, 3, 7), 5, (5, 3), detector_spacing=(1.0, 1.0),
        source_distance=20.0, detector_distance=12.0, axial_travel_per_turn=-10.0,
        start_z=19.0, volume_center=(2.0, 3.0, 11.0),
    )
    np.testing.assert_allclose(geometry.view_vectors[:, 2], (19, 17, 15, 13, 11))
    system = CTSimulator(geometry, layout="XYZ", execution=ExecutionConfig(device="cpu"))
    assert isinstance(system.reconstruction_config, OSSARTConfig)
    with pytest.raises(ValueError, match="FDK requires a circular scan"):
        CTSimulator(geometry, layout="XYZ", reconstruction=FDKConfig(), execution=system.execution)


@pytest.mark.parametrize("overrides, message", [
    ({"n_angles": 1}, "at least two views"),
    ({"angle_range": (0.2, 0.2)}, "angle_range"),
    ({"axial_travel_per_turn": 0.0}, "axial_travel_per_turn"),
    ({"start_z": float("nan")}, "start_z"),
])
def test_helical_scan_rejects_invalid_acquisition(overrides, message):
    settings = {
        "n_angles": 5, "detector_size": (5, 3), "detector_spacing": (1.0, 1.0),
        "source_distance": 20.0, "detector_distance": 12.0, "axial_travel_per_turn": 10.0,
    }
    with pytest.raises(ValueError, match=message):
        ConeBeamGeometry.from_helix((4, 3, 7), **(settings | overrides))


def _box_lengths(geometry):
    source, center, du, dv = geometry.view_vectors.reshape(-1, 4, 3).transpose(1, 0, 2)
    u, v = [np.arange(size) - (size - 1) / 2 for size in geometry.detector_size]
    start = source[:, None, None, :]
    end = center[:, None, None, :] + u[None, :, None, None] * du[:, None, None, :] + v[None, None, :, None] * dv[:, None, None, :]
    direction = end - start
    half = np.asarray(geometry.fov) / 2
    low = geometry.volume_center - half
    high = geometry.volume_center + half
    parallel = direction == 0
    outside = ((start < low) | (start > high)) & parallel
    with np.errstate(divide="ignore", invalid="ignore"):
        first, second = (low - start) / direction, (high - start) / direction
    enter = np.maximum(0, np.where(parallel, -np.inf, np.minimum(first, second)).max(-1))
    leave = np.minimum(1, np.where(parallel, np.inf, np.maximum(first, second)).min(-1))
    return np.where(outside.any(-1), 0, np.maximum(0, leave - enter) * np.linalg.norm(direction, axis=-1))


def test_matrix_and_intrinsic_imports_share_physical_vectors():
    intrinsics = np.array([
        [[49.0, 4.0, 2.25], [0, 57.0, 4.5], [0, 0, 1]],
        [[61.0, -2.0, 4.6], [0, 56.0, 5.3], [0, 0, 1]],
    ])
    theta = np.array([0.25, -0.34])
    rotations = np.repeat(np.eye(3)[None, ...], 2, axis=0)
    rotations[:, 1, 1] = rotations[:, 2, 2] = np.cos(theta)
    rotations[:, 2, 1] = np.sin(theta)
    rotations[:, 1, 2] = -np.sin(theta)
    source = np.array([[3.0, -1.0, -20.0], [-4.0, 2.0, -17.0]])
    translation = -(rotations @ source[..., None])
    poses = np.concatenate((rotations, translation), axis=-1)
    panel = (8, 11)
    distance = np.array([32.0, 41.0])
    calibrated = ConeBeamGeometry.from_intrinsics(
        (5, 7, 3), panel, intrinsics=intrinsics, world_to_source=poses, source_to_detector=distance,
    )
    projection_matrices = intrinsics @ poses
    projective = ConeBeamGeometry.from_projection_matrices(
        (5, 7, 3), panel, np.array([-5.0, 0.02])[:, None, None] * projection_matrices, source_to_detector=distance,
    )
    np.testing.assert_allclose(calibrated.view_vectors, projective.view_vectors, atol=2e-14)
    homogeneous = np.concatenate((poses, np.tile((0, 0, 0, 1), (2, 1, 1))), axis=1)
    pitch_geometry = ConeBeamGeometry.from_intrinsics(
        (5, 7, 3), panel, intrinsics=intrinsics, world_to_source=homogeneous,
        detector_u_spacing=distance / intrinsics[:, 0, 0],
    )
    np.testing.assert_allclose(calibrated.view_vectors, pitch_geometry.view_vectors, atol=2e-14)
    vectors = calibrated.view_vectors.reshape(2, 4, 3)
    np.testing.assert_allclose(vectors[:, 0], source, atol=1e-13)
    for u, v in ((0, 0), (7, 9), (1.6, 5.9)):
        pixel = vectors[:, 1] + (u - 3.5) * vectors[:, 2] + (v - 5.0) * vectors[:, 3]
        xyz = np.column_stack((pixel, np.ones(2)))
        detector = (projection_matrices @ xyz[..., None])[..., 0]
        np.testing.assert_allclose(detector[:, 2], distance, atol=1e-13)
        np.testing.assert_allclose(detector[:, :2] / detector[:, 2:], np.tile((u, v), (2, 1)), atol=1e-13)


@pytest.mark.parametrize("device", ["cpu", _CUDA])
@pytest.mark.parametrize("make_geometry", [_tilted, _helix], ids=["tilted", "helical"])
def test_calibrated_non_circular_rays_match_box_intersections_and_adjoint(device, make_geometry):
    geometry = make_geometry()
    system = CTSimulator(geometry, layout="XYZ", execution=ExecutionConfig(device=device, differentiable=True))
    uniform = torch.ones(geometry.volume_size, device=device, requires_grad=True)
    projections = system.project(uniform)
    torch.testing.assert_close(projections.detach().cpu(), torch.from_numpy(_box_lengths(geometry)).float(),
                               atol=3e-5, rtol=2e-5)
    probe = torch.rand_like(projections)
    adjoint = system.adjoint(probe)
    gradient, = torch.autograd.grad(projections, uniform, probe)
    torch.testing.assert_close(gradient, adjoint, atol=1e-5, rtol=3e-5)
    torch.testing.assert_close((projections * probe).sum(), (uniform * adjoint).sum(), rtol=3e-6, atol=2e-6)
    assert isinstance(system.reconstruction_config, OSSARTConfig)


def test_calibrated_rays_stop_at_the_panel_and_source():
    vectors = [[-10, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1], [0, 0, 0, 10, 0, 0, 0, 1, 0, 0, 0, 1]]
    geometry = ConeBeamGeometry.from_vectors((4, 1, 1), (1, 1), vectors)
    system = CTSimulator(geometry, layout="XYZ", execution=ExecutionConfig(device="cpu"))
    volume = torch.tensor([[[1.0]], [[1.0]], [[3.0]], [[3.0]]])
    torch.testing.assert_close(system.project(volume), torch.tensor([[[2.0]], [[6.0]]]))


def test_circular_vector_form_matches_specialized_projection():
    ideal = _circular()
    vectors = ideal.view_vectors
    geometry = _calibrated(ideal, vectors)
    vectors.fill(0)
    configuration = dict(layout="BCXYZ", execution=ExecutionConfig(device="cpu", differentiable=True))
    circular = CTSimulator(ideal, **configuration)
    calibrated = CTSimulator(geometry, **configuration)
    rng = torch.Generator().manual_seed(24)
    image = torch.rand(2, 2, *geometry.volume_size, generator=rng)
    expected = circular.project(image)
    torch.testing.assert_close(calibrated.project(image), expected, rtol=3e-5, atol=3e-5)
    sinogram = torch.rand(expected.shape, generator=rng)
    torch.testing.assert_close(calibrated.adjoint(sinogram), circular.adjoint(sinogram), rtol=3e-5, atol=3e-5)


@pytest.mark.parametrize("device", ["cpu", _CUDA])
@pytest.mark.parametrize("make_geometry", [_tilted, _helix], ids=["tilted", "helical"])
def test_calibrated_sart_uses_ordered_view_pairs_and_replays_gradients(device, make_geometry):
    geometry = make_geometry()
    system = CTSimulator(
        geometry, layout="XYZ", execution=ExecutionConfig(device=device, differentiable=True),
        reconstruction=OSSARTConfig(max_iterations=4, n_subsets=3, tolerance=0, shuffle_subsets=False),
    )
    truth = torch.zeros(geometry.volume_size, device=device)
    truth[3:8, 2:7, 3:6] = 1
    truth[6:9, 4:8, 2:6] += 0.7
    measurements = system.project(truth)
    scale = torch.nn.Parameter(measurements.new_tensor(0.7))
    estimate = system.reconstruct(measurements * scale)
    prediction = system.project(estimate)
    assert (prediction - measurements * scale).norm() / (measurements * scale).norm() < 0.20
    loss = estimate.square().mean()
    gradient, = torch.autograd.grad(loss, scale)
    torch.testing.assert_close(gradient.detach(), (2 * loss / scale).detach(), atol=2e-6, rtol=2e-5)


def test_calibrated_spectral_primary_uses_physical_path_lengths():
    geometry = _tilted()
    coefficient = torch.tensor([0.03, 0.018])
    photons = torch.tensor([800., 200.])
    scanner = SpectralCT(
        geometry, spectrum=XRaySpectrum(torch.tensor([40., 80.]), photons[None]),
        attenuation_mm_inv=coefficient[None], detector=PhotonCountingDetector(), layout="BCXYZ",
        execution=ExecutionConfig(device="cpu", differentiable=True),
    )
    material = torch.ones((1, 1, *geometry.volume_size), requires_grad=True)
    raw = scanner.simulate(material)
    path_mm = torch.from_numpy(_box_lengths(geometry)).float()
    expected = (torch.exp(-path_mm[..., None] * coefficient) * photons).sum(-1)
    torch.testing.assert_close(raw[0, 0, 0], expected, rtol=3e-6, atol=2e-4)
    assert torch.autograd.grad(raw.sum(), material)[0].abs().sum() > 0


def test_calibration_error_paths():
    ideal = _circular()
    vectors = ideal.view_vectors
    vectors[2, 6:9] = vectors[2, 9:12]
    with pytest.raises(ValueError, match="linearly independent"):
        _calibrated(ideal, vectors)
    vectors = ideal.view_vectors
    vectors[2, :3] = vectors[2, 3:6] + vectors[2, 6:9]
    with pytest.raises(ValueError, match="outside the detector plane"):
        _calibrated(ideal, vectors)
    with pytest.raises(ValueError, match="invertible left"):
        ConeBeamGeometry.from_projection_matrices(
            ideal.volume_size, ideal.detector_size, np.zeros((3, 4)), source_to_detector=50,
        )
    with pytest.raises(ValueError, match="Supply exactly one"):
        ConeBeamGeometry.from_projection_matrices(ideal.volume_size, ideal.detector_size, np.eye(3, 4))
    with pytest.raises(ValueError, match="FDK requires a circular scan"):
        CTSimulator(_tilted(), layout="XYZ", reconstruction=FDKConfig())


def test_calibrated_dispatcher_transforms():
    system = CTSimulator(_tilted(), layout="XYZ", execution=ExecutionConfig(device="cpu", differentiable=True))
    image = torch.rand(system.image_shape)
    direction = torch.rand_like(image)
    projected = system.project(image)
    result, tangent = torch.func.jvp(system.project, (image,), (direction,))
    torch.testing.assert_close(result, projected)
    torch.testing.assert_close(tangent, system.project(direction))
    torch.testing.assert_close(torch.func.vmap(system.project)(image[None]), projected[None])
    compiled = torch.compile(system.project, backend="aot_eager", fullgraph=True)
    torch.testing.assert_close(compiled(image), projected)
