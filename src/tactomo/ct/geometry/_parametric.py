"""Certify explicit views against the analytical kernels' geometry model."""

from __future__ import annotations

from dataclasses import replace
from itertools import product
import math

import numpy as np

from .base import CTGeometry
from .cone import ConeBeamGeometry
from .parallel import ParallelBeamGeometry


# Acquisitions store angles as float32. Never scale the physical tolerance
# with the scanner radius or a (potentially huge) world-coordinate origin.
_ANGLE_TOLERANCE = 1e-6
_SAMPLE_TOLERANCE = 1e-3


def _fit_interval(angles, sweep, endpoint):
    """Recover the phase before float32 quantization, including wraparound."""
    increments = np.linspace(0.0, sweep, len(angles), endpoint=endpoint)
    phase = float(np.mean(angles - increments))
    interval = (phase, phase + sweep)
    best = np.inf
    # Intersect the rounding bins of all samples. Using only the rounded
    # first angle can move later samples across float32 rounding boundaries.
    for shift in (0.0, math.tau, -math.tau):
        observed = angles + shift
        rounded = observed.astype(np.float32)
        with np.errstate(under="ignore"):
            below = np.nextafter(rounded, np.float32(-np.inf))
            above = np.nextafter(rounded, np.float32(np.inf))
        middle = 0.5 * rounded.astype(float) - increments
        low = np.max(middle + 0.5 * below.astype(float))
        high = np.min(middle + 0.5 * above.astype(float))
        start = float(0.5 * (low + high)) if low <= high else phase + shift
        stop = start + sweep
        actual = np.linspace(start, stop, len(angles), endpoint=endpoint, dtype=np.float32)
        error = np.max(np.abs(actual - observed))
        if error < best:
            best, interval = error, (start, stop)
    if best > _ANGLE_TOLERANCE:
        raise ValueError("Quantized view angles do not match the measured angular grid.")
    return interval


def _angle_grid(radial, parallel):
    """Infer direction, coverage and endpoint convention in acquisition order."""
    angles = np.unwrap(np.arctan2(radial[:, 1], radial[:, 0]))
    start = float(angles[0])
    direction = math.copysign(1.0, angles[-1] - start)
    if np.all(direction * np.diff(angles) > 0):
        for span in ((math.pi, math.tau) if parallel else (math.tau,)):
            stop = start + direction * span
            for endpoint in (False, True):
                # Two diametric samples cannot distinguish rotation directions.
                if span == math.tau and len(angles) - int(endpoint) < 3:
                    continue
                grid = np.linspace(start, stop, len(angles), endpoint=endpoint)
                if np.max(np.abs(grid - angles)) <= _ANGLE_TOLERANCE:
                    return _fit_interval(angles, direction * span, endpoint), endpoint
    coverage = "a half or full turn" if parallel else "a full turn"
    raise ValueError(f"Expected uniformly ordered views covering {coverage}.")


def _dot(a, b):
    return np.sum(a * b, axis=1)


def _length(a):
    return np.hypot.reduce(a, axis=1)


def _check(error, tolerance, label):
    i = int(error.argmax())
    if not error[i] <= tolerance:
        raise ValueError(
            f"{label} at view {i} differs by {error[i]:.6g} in physical units "
            f"(limit {tolerance:.6g})."
        )


def fit_parametric(geometry: CTGeometry) -> CTGeometry:
    """Fit fixed radii, panel spacing and offsets, then verify every physical ray."""
    if geometry.n_views < 3:
        raise ValueError("At least three views are required to infer the angular grid.")
    cone = isinstance(geometry, ConeBeamGeometry)
    parallel = isinstance(geometry, ParallelBeamGeometry)
    origin = np.asarray(geometry.volume_center if cone else geometry.image_center)
    size = geometry.detector_size if cone else (geometry.n_detectors,)
    resolution = min(geometry.voxel_size) if cone else geometry.pixel_size
    primary, panel, *steps = np.split(geometry.view_vectors, 4 if cone else 3, axis=1)
    panel = panel - origin
    pitches = tuple(float(np.median(_length(step))) for step in steps)
    tolerance = _SAMPLE_TOLERANCE * min(resolution, *pitches)
    params = {}
    if parallel:
        # Infinite lines are invariant to ray direction sign/scale and panel
        # translation along the ray. Increasing U fixes the normal's sign.
        direction = primary / _length(primary)[:, None]
        radial = np.column_stack((-direction[:, 1], direction[:, 0]))
        radial *= np.sign(_dot(radial, steps[0]))[:, None]
        offsets = _dot(panel, radial)
        panel = radial * offsets[:, None]
    else:
        primary = primary - origin
        radius = _length(primary[:, :2])
        if (radius == 0).any():
            raise ValueError("The source must rotate around the image or volume center.")
        radial = -primary[:, :2] / radius[:, None]
        tangent = np.column_stack((-radial[:, 1], radial[:, 0]))
        offsets = _dot(panel[:, :2], tangent)
        params.update(
            source_distance=float(np.median(radius)),
            detector_distance=float(np.median(_dot(panel[:, :2], radial))),
        )

    interval, endpoint = _angle_grid(radial, parallel)
    offset = float(np.median(offsets))
    fitted = replace(
        geometry, _calibrated_vectors=None, angle_range=interval, angle_endpoint=endpoint,
        detector_spacing=pitches if cone else pitches[0],
        detector_offset=(offset, float(np.median(panel[:, 2]))) if cone else offset,
        **params,
    )

    # Verify the quantized angles actually consumed by projectors. The
    # maximum of the affine panel displacement norm occurs at a corner.
    # Parameterized kernels generate local poses. Avoid losing small offsets
    # by adding a large world center and subtracting it again here.
    local = replace(fitted, volume_center=(0, 0, 0)) if cone else replace(fitted, image_center=(0, 0))
    first, center, *axes = np.split(local.view_vectors, 4 if cone else 3, axis=1)
    if parallel:
        half_diagonal = 0.5 * math.hypot(*geometry.fov_2d)
        aligned = direction * np.sign(_dot(first, direction))[:, None]
        _check(_length(first - aligned) * half_diagonal, tolerance, "Parallel ray direction")
    else:
        _check(_length(primary - first), tolerance, "Source position")
    center_error = panel - center
    edge_errors = [
        max(1.0, (count - 1) * 0.5) * (measured - expected)
        for count, measured, expected in zip(size, steps, axes)
    ]
    for signs in product((-1, 1), repeat=len(axes)):
        corner = center_error + sum(sign * error for sign, error in zip(signs, edge_errors))
        _check(_length(corner), tolerance, "Detector center or U/V step")
    return fitted
