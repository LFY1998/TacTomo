"""Check explicit-view recognition, analytical reconstruction and its measurement gradient."""

import math

import numpy as np
import pytest
import torch

from tactomo import ExecutionConfig
from tactomo.ct import (
    CTSimulator,
    ConeBeamGeometry,
    FBPConfig,
    FDKConfig,
    FanBeamGeometry,
    OSSARTConfig,
    ParallelBeamGeometry,
    ReconstructionMethod,
)


def _ideal(kind, *, direction=-1, endpoint=True, full=False, start=0.33):
    span = math.pi if kind == "parallel" and not full else math.tau
    scan = dict(
        n_angles=37, angle_range=(start, start + direction * span), angle_endpoint=endpoint, unit="cm",
    )
    distances = dict(source_distance=36.0, detector_distance=22.0)
    if kind == "cone":
        return ConeBeamGeometry(
            (14, 11, 7), detector_size=(31, 15), volume_center=(4.1, -3.2, 7.0),
            voxel_size=(0.8, 0.6, 0.75), detector_spacing=(0.87, 0.81),
            detector_offset=(-0.37, 0.61), **distances, **scan,
        )
    planar = dict(
        image_size=(11, 14), n_detectors=31, pixel_size=0.75, image_center=(4.1, -3.2),
        detector_spacing=0.87, detector_offset=-0.37,
    )
    if kind == "parallel":
        return ParallelBeamGeometry(**planar, **scan)
    return FanBeamGeometry(**planar, **distances, **scan)


def _measured(ideal, vectors):
    if isinstance(ideal, ConeBeamGeometry):
        return ConeBeamGeometry.from_vectors(
            ideal.volume_size, ideal.detector_size, vectors, voxel_size=ideal.voxel_size,
            volume_center=ideal.volume_center, unit=ideal.unit,
        )
    return type(ideal).from_vectors(
        ideal.image_size, ideal.n_detectors, vectors, pixel_size=ideal.pixel_size,
        image_center=ideal.image_center, unit=ideal.unit,
    )


@pytest.mark.parametrize("kind,full", [("parallel", False), ("parallel", True), ("fan", True), ("cone", True)])
@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("endpoint", [False, True])
def test_recover_signed_sweep_and_endpoint_in_acquisition_order(kind, full, direction, endpoint):
    ideal = _ideal(kind, direction=direction, endpoint=endpoint, full=full, start=3.2)
    assert ideal.as_parametric() is ideal
    vectors = np.asfortranarray(ideal.view_vectors, dtype=np.float32)
    measured = _measured(ideal, vectors)
    fitted = measured.as_parametric()
    assert measured.is_calibrated and not fitted.is_calibrated
    assert fitted.unit == ideal.unit
    assert fitted.includes_endpoint is endpoint
    assert fitted.scan_mode == ideal.scan_mode
    assert np.sign(np.diff(fitted.angle_range)[0]) == direction
    np.testing.assert_allclose(fitted.detector_offset, ideal.detector_offset, rtol=0, atol=2e-6)
    np.testing.assert_allclose(fitted.detector_spacing, ideal.detector_spacing, rtol=0, atol=2e-6)
    np.testing.assert_allclose(fitted.view_vectors, vectors, rtol=0, atol=5e-5)
    np.testing.assert_allclose(fitted.angular_weights, ideal.angular_weights)
    np.testing.assert_array_equal(measured.view_vectors, vectors)


def test_parallel_lines_are_invariant_to_longitudinal_translation_and_direction_sign():
    ideal = _ideal("parallel")
    vectors = ideal.view_vectors
    vectors[:, 2:4] += np.arange(len(vectors))[:, None] * vectors[:, :2]
    vectors[::2, :2] *= -2.35
    fitted = _measured(ideal, vectors).as_parametric()
    np.testing.assert_allclose(fitted.view_vectors, ideal.view_vectors, atol=1e-12)


@pytest.mark.parametrize("kind", ["fan", "cone"])
def test_world_to_detector_calibration_is_independent_of_projective_sign_and_scale(kind):
    ideal = _ideal(kind)
    cone = kind == "cone"
    dim = 3 if cone else 2
    center = ideal.volume_center if cone else ideal.image_center
    distance = ideal.source_distance + ideal.detector_distance
    pitches = np.atleast_1d(ideal.detector_spacing)
    principal = np.atleast_1d(ideal.detector_center) - np.atleast_1d(ideal.detector_offset) / pitches
    intrinsics = np.diag([*(distance / pitches), 1.0])
    intrinsics[:-1, -1] = principal
    rotations = np.zeros((ideal.n_views, dim, dim))
    angles = ideal.angles.astype(float)
    rotations[:, 0, :2] = np.column_stack((-np.sin(angles), np.cos(angles)))
    rotations[:, -1, :2] = np.column_stack((np.cos(angles), np.sin(angles)))
    if cone:
        rotations[:, 1, 2] = 1
    sources = center - ideal.source_distance * rotations[:, -1]
    matrices = intrinsics @ np.concatenate((rotations, -(rotations @ sources[..., None])), axis=2)
    matrices[::2] *= -3.4
    if cone:
        calibrated = ConeBeamGeometry.from_projection_matrices(
            ideal.volume_size, ideal.detector_size, matrices, source_to_detector=distance,
            volume_center=center, voxel_size=ideal.voxel_size,
        )
    else:
        calibrated = FanBeamGeometry.from_projection_matrices(
            ideal.image_size, ideal.n_detectors, matrices, detector_u_spacing=pitches[0],
            image_center=center, pixel_size=ideal.pixel_size,
        )
    np.testing.assert_allclose(calibrated.as_parametric().view_vectors, ideal.view_vectors, atol=2e-6)


@pytest.mark.parametrize(
    "kind,issue",
    [("parallel", "order"), ("parallel", "short"), ("parallel", "few"),
     ("fan", "pitch"), ("fan", "flipped_u"), ("fan", "source"),
     ("cone", "offset"), ("cone", "tilt"), ("cone", "flipped_v"), ("cone", "helix")],
)
def test_irregular_poses_require_iterative_reconstruction(kind, issue):
    ideal = _ideal(kind)
    vectors = ideal.view_vectors
    if issue == "order":
        vectors[[3, 4]] = vectors[[4, 3]]
    elif issue == "short":
        vectors = vectors[:-4]
    elif issue == "few":
        vectors = vectors[:2]
    elif issue == "pitch":
        vectors[5, 4:] *= 1.0002  # A tiny step error becomes significant at the panel edge.
    elif issue == "flipped_u":
        vectors[:, 4:] *= -1
    elif issue == "source":
        vectors[7, 0] += 0.01
    elif issue == "offset":
        vectors[6, 5] += 0.04
    elif issue == "tilt":
        vectors[4, 8] += 0.007
    elif issue == "flipped_v":
        vectors[:, 11] *= -1
    elif issue == "helix":
        vectors[:, [2, 5]] += np.linspace(0, 0.3, len(vectors))[:, None]
    measured = _measured(ideal, vectors)
    assert measured.get_compatible_methods() == [ReconstructionMethod.SART, ReconstructionMethod.CGLS]
    with pytest.raises(ValueError, match="OSSARTConfig or CGLSConfig"):
        measured.as_parametric()
    config = FDKConfig() if kind == "cone" else FBPConfig()
    with pytest.raises(ValueError, match="OSSARTConfig or CGLSConfig"):
        CTSimulator(measured, reconstruction=config, layout="XYZ" if kind == "cone" else "HW",
                    execution=ExecutionConfig(device="cpu"))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable",
))])
@pytest.mark.parametrize("kind,mode", [("parallel", None), ("fan", None), ("cone", "full"), ("cone", "stream")])
def test_reconstruction_and_measurement_gradient_match_reference(kind, mode, device):
    ideal = _ideal(kind)
    measured = _measured(ideal, ideal.view_vectors.astype(np.float32))
    cfg = FDKConfig(memory_mode=mode, workspace_bytes=65536) if mode else FBPConfig()
    args = dict(layout="XYZ" if mode else "HW", execution=ExecutionConfig(device=device, differentiable=True))
    explicit = CTSimulator(measured, reconstruction=cfg, **args)
    default = CTSimulator(measured, **args)
    reference = CTSimulator(ideal, **args)
    assert isinstance(default.reconstruction_config, OSSARTConfig)
    assert explicit.geometry is measured
    assert explicit.reconstructor.analytic_projector.geometry is measured.as_parametric()
    assert reference.reconstructor.analytic_projector is reference.projector
    assert (ReconstructionMethod.FDK if mode else ReconstructionMethod.FBP) in measured.get_compatible_methods()

    phantom = torch.zeros(explicit.image_shape, device=device)
    phantom[2:6, 4:9] = 0.8
    phantom[7:10, 3:5] = 0.4
    if mode:
        phantom[..., 4:] *= 0.2
    data = explicit.project(phantom)
    torch.testing.assert_close(data, default.project(phantom))
    torch.testing.assert_close(explicit.adjoint(data), default.adjoint(data), rtol=2e-5, atol=2e-5)
    # Force noncanonical storage without changing the order of the measurements.
    data = torch.stack((data, data), dim=-1)[..., 0].requires_grad_()
    assert not data.is_contiguous()
    actual = explicit.reconstruct(data)
    target = reference.reconstruct(data)
    grad, = torch.autograd.grad(actual, data, phantom)
    expected, = torch.autograd.grad(target, data, phantom)
    assert actual.norm() > 0 and grad.norm() > 0
    torch.testing.assert_close(actual, target, rtol=5e-5, atol=1e-5)
    torch.testing.assert_close(grad, expected, rtol=5e-5, atol=1e-5)
    relative = lambda x, y: ((x - y).norm() / y.norm()).item()
    print(f"{device} {kind} {mode or 'FBP'} relative errors: "
          f"image={relative(actual, target):.4g}, gradient={relative(grad, expected):.4g}")
