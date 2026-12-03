"""Shared pinhole calibration math for flat 2D and 3D detector geometries."""

import numpy as np


def real_array(name, values):
    array = np.asarray(values)
    if array.dtype.kind not in "uif":
        raise ValueError(f"{name} must contain real numbers.")
    with np.errstate(over="ignore"):
        array = array.astype(np.float64)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite numbers.")
    return array


def camera_array(name, values, shape):
    array = real_array(name, values)
    if array.ndim == 2:
        array = array[None, ...]
    if array.ndim != 3 or array.shape[1:] != shape or not len(array):
        raise ValueError(f"{name} must have shape {shape} or (views, {shape[0]}, {shape[1]}).")
    return array


def detector_basis_from_matrices(matrices, *, source_to_detector, detector_u_spacing, facing):
    """Backproject homogeneous detector coordinates to physical world offsets."""
    if (source_to_detector is None) == (detector_u_spacing is None):
        raise ValueError("Supply exactly one of source_to_detector and detector_u_spacing.")
    if detector_u_spacing is None:
        name, value = "source_to_detector", source_to_detector
    else:
        name, value = "detector_u_spacing", detector_u_spacing
    metric = real_array(name, value)
    if (metric.ndim != 0 and metric.shape != (len(matrices),)) or (metric <= 0).any():
        raise ValueError(f"{name} must be a positive scalar or one positive value per view.")

    rank = matrices.shape[1]
    singular = f"Projection matrices must have an invertible left {rank}×{rank} block."
    normal_scale = np.hypot.reduce(matrices[:, -1, :-1], axis=-1)
    if (normal_scale <= 0).any():
        raise ValueError(singular)
    with np.errstate(over="ignore"):
        normalized = matrices / normal_scale[:, None, None]
    if not np.isfinite(normalized).all():
        raise ValueError("Projection matrices must have finite entries after normalizing the depth row.")
    if facing is not None:
        depth = normalized[:, -1, :-1] @ facing + normalized[:, -1, -1]
        if (depth == 0).any():
            raise ValueError("The reconstruction center must be off the source plane to orient projection matrices.")
        normalized *= np.sign(depth)[:, None, None]
    try:
        basis = np.linalg.inv(normalized[:, :, :-1])
    except np.linalg.LinAlgError as exc:
        raise ValueError(singular) from exc
    source = -(basis @ normalized[:, :, -1:])[..., 0]
    distance = metric if detector_u_spacing is None else metric / np.hypot.reduce(basis[:, :, 0], axis=-1)
    return source, basis * distance[..., None, None]
