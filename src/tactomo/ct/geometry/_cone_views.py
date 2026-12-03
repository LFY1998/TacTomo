"""Generate or import physical source and detector vectors for cone views."""

from __future__ import annotations

import numpy as np

from ._projective_calibration import camera_array as camera_array
from ._projective_calibration import detector_basis_from_matrices, real_array


def axial_view_vectors(angles, origins, source_distance, detector_distance, detector_spacing, detector_offset):
    """Build cone views around a common axis with fixed or per-view origins."""
    zeros = np.zeros_like(angles)
    radial = np.column_stack((np.cos(angles), np.sin(angles), zeros))
    tangent = np.column_stack((-radial[:, 1], radial[:, 0], zeros))
    axial = np.column_stack((zeros, zeros, np.ones_like(angles)))
    source = origins - source_distance * radial
    offset_u, offset_v = detector_offset
    detector = origins + detector_distance * radial + offset_u * tangent + offset_v * axial
    spacing_u, spacing_v = detector_spacing
    return np.concatenate((source, detector, spacing_u * tangent, spacing_v * axial), axis=-1)


def source_poses(values):
    poses = real_array("world_to_source", values)
    if poses.shape[-2:] == (4, 4):
        if not np.allclose(poses[..., 3, :], (0, 0, 0, 1), atol=1e-8, rtol=0):
            raise ValueError("Homogeneous world_to_source matrices must end with [0, 0, 0, 1].")
        poses = poses[..., :3, :]
    return camera_array("world_to_source", poses, (3, 4))


def vector_array(vectors):
    array = real_array("vectors", vectors)
    if array.ndim != 2 or array.shape[1] != 12 or not len(array):
        raise ValueError("vectors must have shape (views, 12) in source, detector center, U, V order.")
    return array


def validate_vectors(vectors, detector_size, volume_center):
    source, center, step_u, step_v = vectors.reshape(-1, 4, 3).transpose(1, 0, 2)
    limits = np.finfo(np.float32)
    if np.max(np.abs(vectors)) > limits.max:
        raise ValueError("Cone-view coordinates must be representable as float32.")
    pitch_u, pitch_v = (np.linalg.norm(step, axis=-1) for step in (step_u, step_v))
    if (pitch_u < limits.tiny).any() or (pitch_v < limits.tiny).any():
        raise ValueError("Every cone view requires nonzero U and V detector steps.")
    normal = np.cross(step_u / pitch_u[:, None], step_v / pitch_v[:, None])
    normal_length = np.linalg.norm(normal, axis=-1)
    if (normal_length <= 32 * limits.eps).any():
        raise ValueError("U and V detector steps must be linearly independent in every view.")
    delta = center - source
    separation = np.abs(np.sum(delta * normal, axis=-1)) / normal_length
    if (separation <= np.maximum(limits.tiny, 32 * limits.eps * np.linalg.norm(delta, axis=-1))).any():
        raise ValueError("The source must lie outside the detector plane in every view.")
    half_u, half_v = 0.5 * (np.asarray(detector_size) - 1)
    span = np.abs(delta) + half_u * np.abs(step_u) + half_v * np.abs(step_v)
    if (np.linalg.norm(span, axis=-1) > limits.max).any() or (
        np.linalg.norm(source - volume_center, axis=-1) > limits.max
    ).any():
        raise ValueError("Physical ray coordinates exceed the float32 range around the volume center.")


def common_detector_spacing(vectors):
    steps = vectors[:, 6:].reshape(-1, 2, 3)
    pitch = np.linalg.norm(steps, axis=-1)
    unit_u, unit_v = (steps / pitch[..., None]).transpose(1, 0, 2)
    if np.allclose(pitch, pitch[:1], rtol=1e-5, atol=0) and np.all(np.abs((unit_u * unit_v).sum(-1)) <= 1e-5):
        return tuple(map(float, pitch[0]))
    return None


def vectors_from_matrices(matrices, detector_size, *, source_to_detector, detector_u_spacing, facing=None):
    source, detector_basis = detector_basis_from_matrices(
        matrices, source_to_detector=source_to_detector, detector_u_spacing=detector_u_spacing, facing=facing,
    )
    center_pixel = (*((np.asarray(detector_size, dtype=np.float64) - 1) * 0.5), 1.0)
    center = source + detector_basis @ center_pixel
    return np.concatenate((source, center, detector_basis[:, :, 0], detector_basis[:, :, 1]), axis=-1)
