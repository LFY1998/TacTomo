"""Validate physical per-view vectors for planar CT geometries."""

import numpy as np

from ._projective_calibration import real_array
from .base import positive_count


def planar_vector_array(vectors):
    array = real_array("vectors", vectors)
    if array.ndim != 2 or array.shape[1] != 6 or not len(array):
        raise ValueError("vectors must have shape (views, 6) in ray or source, detector center, U step order.")
    return array


def validate_planar_views(geometry, *, fan):
    positive_count("n_views", geometry.n_views)
    if geometry.unit not in ("mm", "cm", "normalized"):
        raise ValueError("unit must be 'mm', 'cm' or 'normalized'")
    if any(value is not None for value in (geometry.angle_range, geometry.angle_endpoint, geometry.detector_offset)):
        raise ValueError("Use either the parametric scan settings or the per-view calibration constructor.")
    vectors = planar_vector_array(geometry._calibrated_vectors)
    if len(vectors) != geometry.n_views:
        raise ValueError("The number of views must match the calibration vectors.")
    limits = np.finfo(np.float32)
    max_ray_coordinate = limits.max * (1 - 32 * limits.eps)
    if np.max(np.abs(vectors)) > limits.max:
        raise ValueError("Planar view coordinates must be representable as float32.")

    primary, center, step = np.split(vectors, 3, axis=1)
    delta = center - primary if fan else primary
    delta_length = np.hypot(delta[:, 0], delta[:, 1])
    step_length = np.hypot(step[:, 0], step[:, 1])
    step_in_pixels = step_length / geometry.pixel_size
    if (delta_length == 0).any():
        raise ValueError("Every view requires a nonzero ray from source to detector, or a nonzero parallel direction.")
    if (step_length < limits.tiny).any() or ((step_in_pixels < limits.tiny) | (step_in_pixels > limits.max)).any():
        raise ValueError("Every detector U step must be positive in length and representable as float32 in pixel units.")

    unit_delta, unit_step = delta / delta_length[:, None], step / step_length[:, None]
    normal_projection = np.abs(unit_delta[:, 0] * unit_step[:, 1] - unit_delta[:, 1] * unit_step[:, 0])
    if (normal_projection <= 32 * limits.eps).any():
        raise ValueError("The source must lie outside the detector line, or the ray direction must cross it.")
    if (normal_projection * step_in_pixels < limits.tiny).any():
        raise ValueError("The detector U step projects to an unrepresentable ray spacing.")
    if fan and (normal_projection * delta_length / geometry.pixel_size < limits.tiny).any():
        raise ValueError("The source-to-detector distance is too small in pixel units.")

    half_width = (geometry.n_detectors - 1) * 0.5
    reach = half_width * np.abs(step)
    span = np.abs(center - geometry.image_center) + reach
    if fan:
        span = np.maximum(span, np.abs(delta) + reach)
        span = np.maximum(span, np.abs(primary - geometry.image_center))
    if (np.hypot(span[:, 0], span[:, 1]) / geometry.pixel_size > max_ray_coordinate).any():
        raise ValueError("Physical ray coordinates exceed the float32 range around the image center.")


def common_detector_spacing(vectors):
    pitch = np.hypot(vectors[:, 4], vectors[:, 5])
    if np.allclose(pitch, pitch[:1], rtol=1e-5, atol=0):
        return float(pitch[0])
    return None
