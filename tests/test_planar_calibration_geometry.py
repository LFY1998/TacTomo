"""Physical geometry and data contracts for planar view calibration."""

import numpy as np
import pytest

from tactomo.ct import FanBeamGeometry, ParallelBeamGeometry, ReconstructionMethod


@pytest.mark.parametrize("beam", [FanBeamGeometry, ParallelBeamGeometry])
def test_planar_circular_vectors_follow_native_world_coordinates(beam):
    distances = {"source_distance": 40.0, "detector_distance": 18.0} if beam is FanBeamGeometry else {}
    ideal = beam(
        (8, 11), 2, 17, **distances, pixel_size=0.8, detector_spacing=0.6, detector_offset=-2.0,
        angle_range=(0, np.pi / 2), angle_endpoint=True, image_center=(6.0, -3.0),
    )
    expected = (
        [[-34.0, -3.0, 24.0, -5.0, 0, 0.6], [6.0, -43.0, 8.0, 15.0, -0.6, 0.0]]
        if beam is FanBeamGeometry
        else [[0.0, -1.0, 4.0, -3.0, 0.6, 0.0], [1.0, 0.0, 6.0, -5.0, 0.0, 0.6]]
    )
    np.testing.assert_allclose(ideal.view_vectors, expected, rtol=0, atol=2e-6)
    measured = beam.from_vectors(
        ideal.image_size, ideal.n_detectors, ideal.view_vectors,
        pixel_size=ideal.pixel_size, image_center=ideal.image_center,
    )
    assert measured.n_views == 2
    assert measured.detector_spacing == pytest.approx(ideal.detector_spacing)
    assert measured.get_compatible_methods() == [ReconstructionMethod.SART, ReconstructionMethod.CGLS]
    assert measured.is_calibrated
    assert not ideal.is_calibrated
    with pytest.raises(ValueError):
        _ = measured.angles


@pytest.mark.parametrize("beam", [FanBeamGeometry, ParallelBeamGeometry])
def test_planar_calibration_snapshots_rows_and_keeps_variable_pitch(beam):
    vectors = np.array([[0, 1, 0, 10, 1, 0], [1, 0, 11, 2, 0, 0.7]], dtype=np.float64)
    expected = vectors.copy()
    measured = beam.from_vectors((8, 11), 17, vectors)
    vectors.fill(0)
    returned = measured.view_vectors
    returned[0] = -1
    np.testing.assert_array_equal(measured.view_vectors, expected)
    assert measured.detector_spacing is None


@pytest.mark.parametrize("beam", [FanBeamGeometry, ParallelBeamGeometry])
def test_planar_geometry_rejects_grazing_or_unrepresentable_panel(beam):
    first = (0.0, 1.0)
    grazing = (*first, 0.0, 30.0, 0.0, 1.0)
    with pytest.raises(ValueError, match="detector line|cross it"):
        beam.from_vectors(8, 8, [grazing])
    step = (*first, 0.0, 10.0, 1e38, 0.0)
    with pytest.raises(ValueError, match="representable.*pixel units"):
        beam.from_vectors(8, 1, [step], pixel_size=0.1)


def test_fan_projection_matrices_accept_viewwise_physical_scale():
    angles = np.array([0.1, -0.32])
    lateral = np.column_stack((np.cos(angles), np.sin(angles)))
    depth = np.column_stack((-np.sin(angles), np.cos(angles)))
    rotations = np.stack((lateral, depth), axis=1)
    center = np.array([9.0, -3.0])
    source = center - np.array([45.0, 50.0])[:, None] * depth + 4 * lateral
    extrinsics = np.concatenate((rotations, -(rotations @ source[..., None])), axis=-1)
    focal = np.array([56.0, 62.0])
    principal = np.array([4.2, 6.7])
    intrinsics = np.stack((focal, principal, np.zeros(2), np.ones(2)), axis=-1).reshape(-1, 2, 2)
    matrices = intrinsics @ extrinsics
    distance = np.array([72.0, 68.0])
    spacing = distance / focal
    panel_center = source + distance[:, None] * depth + ((5 - principal) * spacing)[:, None] * lateral
    expected = np.concatenate((source, panel_center, spacing[:, None] * lateral), axis=-1)

    metric = FanBeamGeometry.from_projection_matrices(
        (12, 10), 11, matrices, source_to_detector=distance, image_center=center,
    )
    scaled = FanBeamGeometry.from_projection_matrices(
        (12, 10), 11, np.array([-6.0, 0.1])[:, None, None] * matrices,
        detector_u_spacing=spacing, image_center=center,
    )
    np.testing.assert_allclose(metric.view_vectors, expected, atol=2e-13)
    np.testing.assert_allclose(scaled.view_vectors, expected, atol=2e-13)
    detector_pixels = scaled.view_vectors[:, 2:4] + scaled.view_vectors[:, 4:6] * 3.8
    pixels = (matrices @ np.column_stack((detector_pixels, np.ones(2)))[..., None])[..., 0]
    np.testing.assert_allclose(pixels[:, 0] / pixels[:, 1], 8.8, atol=2e-13)


def test_fan_projection_matrices_require_scale_and_forward_orientation():
    matrix = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]])
    with pytest.raises(ValueError, match="exactly one"):
        FanBeamGeometry.from_projection_matrices(8, 7, matrix)
    with pytest.raises(ValueError, match="source plane"):
        FanBeamGeometry.from_projection_matrices(8, 7, matrix, source_to_detector=2.0, image_center=(0, -1))
    with pytest.raises(ValueError, match="invertible left"):
        FanBeamGeometry.from_projection_matrices(8, 7, np.ones_like(matrix), detector_u_spacing=0.5)
