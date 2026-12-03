"""Interpolate between flat fan-beam and parallel-beam line-integral grids."""

from __future__ import annotations

import math
from numbers import Real
from typing import NamedTuple

import numpy as np
import torch

from tactomo.core import TensorType
from tactomo.core.tensors import as_tensor

from .geometry import FanBeamGeometry, ParallelBeamGeometry
from .geometry.base import is_full_turn


_ANGLE_EPS = 32 * np.finfo(np.float64).eps * math.tau
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


class _SamplingGrid(NamedTuple):
    first_view: np.ndarray
    second_view: np.ndarray
    first_detector: np.ndarray
    second_detector: np.ndarray
    fraction: np.ndarray
    covered: np.ndarray


def _validate_geometries(source, target, source_type, target_type):
    if not isinstance(source, source_type) or not isinstance(target, target_type):
        raise TypeError(f"Expected {source_type.__name__} as source and {target_type.__name__} as target.")
    if source.is_calibrated or target.is_calibrated:
        raise ValueError("Direct fan/parallel rebinning requires parameterized scan geometries.")
    if source.unit != target.unit:
        raise ValueError("Source and target geometries must use the same physical unit.")


def _angles(geometry):
    start, stop = geometry.angle_range
    phase = math.remainder(start, math.tau)
    return phase + np.linspace(0.0, stop - start, geometry.n_angles, endpoint=geometry.includes_endpoint)[:, None]


def _detectors(geometry):
    return ((np.arange(geometry.n_detectors) - geometry.detector_center) * geometry.detector_spacing
            + geometry.detector_offset)[None, :]


def _normal_offset(theta, source_center, target_center):
    dx, dy = np.subtract(source_center, target_center)
    return dx * np.cos(theta) + dy * np.sin(theta)


def _detector_index(geometry, distance):
    coordinate = (distance - geometry.detector_offset) / geometry.detector_spacing + geometry.detector_center
    upper = geometry.n_detectors - 1
    tolerance = 32 * np.finfo(np.float64).eps * max(1, upper)
    valid = (coordinate >= -tolerance) & (coordinate <= upper + tolerance)
    return np.clip(coordinate, 0, upper), valid


def _sampling_grid(geometry, theta, distance):
    start, stop = geometry.angle_range
    direction = 1 if stop > start else -1
    phase = np.remainder(direction * (theta - math.remainder(start, math.tau)), math.tau)
    phase = np.where(phase >= math.tau - _ANGLE_EPS, 0.0, phase)

    span = geometry.scan_range
    half_turn = isinstance(geometry, ParallelBeamGeometry) and abs(span - math.pi) <= 1e-4
    period = math.pi if half_turn else math.tau if is_full_turn(span) else None
    count = geometry.n_angles
    if count == 1:
        index = np.zeros(phase.shape, dtype=np.int64)
        fraction = np.zeros_like(phase)
        u, u_valid = _detector_index(geometry, distance)
        return _SamplingGrid(index, index, u, u, fraction, (phase <= _ANGLE_EPS) & u_valid)

    step = span / (count - int(geometry.includes_endpoint))
    end = step * (count - 1)
    scanned = phase <= end + _ANGLE_EPS
    index = np.clip(phase / step, 0, count - 1)
    first_view = index.astype(np.int64)
    second_view = np.minimum(first_view + 1, count - 1)
    fraction = index - first_view

    # Close a complete angular grid with its first measured row. For
    # parallel half scans this virtual row has the opposite line normal.
    if period is not None and period > end:
        seam = ~scanned & (phase <= period + _ANGLE_EPS)
        second_view = np.where(seam, 0, second_view)
        fraction = np.where(seam, np.clip((phase - end) / (period - end), 0, 1), fraction)
        scanned |= seam
    else:
        seam = np.zeros_like(scanned)

    first_detector, first_valid = _detector_index(geometry, distance)
    if half_turn and seam.any():
        second_detector, second_valid = _detector_index(geometry, np.where(seam, -distance, distance))
    else:
        second_detector, second_valid = first_detector, first_valid
    covered = scanned & (first_valid | (fraction == 1)) & (second_valid | (fraction == 0))
    return _SamplingGrid(first_view, second_view, first_detector, second_detector, fraction, covered)


def _read_row(data, view, coordinate, n_detectors):
    low = coordinate.astype(np.int64)
    high = np.minimum(low + 1, n_detectors - 1)
    base = view * n_detectors
    first = data.index_select(-1, torch.as_tensor((base + low).ravel(), device=data.device))
    second = data.index_select(-1, torch.as_tensor((base + high).ravel(), device=data.device))
    weight = torch.as_tensor((coordinate - low).ravel(), dtype=data.dtype, device=data.device)
    return torch.lerp(first, second, weight)


def _rebin(sinogram, geometry, direct, opposite, eligible, fill_value, return_mask):
    data = as_tensor(sinogram)
    if data.layout != torch.strided or data.is_nested or data.dtype not in _SUPPORTED_DTYPES:
        raise TypeError("sinogram must be a dense float16, bfloat16, float32, or float64 array.")
    expected = (geometry.n_angles, geometry.n_detectors)
    if data.ndim < 2 or tuple(data.shape[-2:]) != expected:
        raise ValueError(f"sinogram must have trailing (A,U) axes of shape {expected}.")
    if fill_value is not None and (isinstance(fill_value, bool) or not isinstance(fill_value, Real)):
        raise TypeError("fill_value must be a real scalar or None.")

    grid = _sampling_grid(geometry, *direct)
    if np.any(eligible & ~grid.covered):
        fallback = _sampling_grid(geometry, *opposite)
        use_opposite = ~grid.covered & fallback.covered
        grid = _SamplingGrid(*(np.where(use_opposite, other, own) for own, other in zip(grid, fallback)))
    covered = eligible & grid.covered
    if fill_value is None and not covered.all():
        missed = covered.size - int(np.count_nonzero(covered))
        raise ValueError(f"{missed} target rays are outside the measured sampling grid. Set fill_value to handle gaps.")

    working_dtype = torch.float64 if data.dtype == torch.float64 else torch.float32
    flattened = data.flatten(-2).to(working_dtype)
    first = _read_row(flattened, grid.first_view, grid.first_detector, geometry.n_detectors)
    second = _read_row(flattened, grid.second_view, grid.second_detector, geometry.n_detectors)
    weight = torch.as_tensor(grid.fraction.ravel(), dtype=working_dtype, device=data.device)
    result = torch.lerp(first, second, weight).reshape(*data.shape[:-2], *covered.shape)
    mask = torch.as_tensor(covered, device=data.device)
    if fill_value is not None:
        result = torch.where(mask, result, float(fill_value))
    result = result.to(data.dtype)
    if isinstance(sinogram, np.ndarray):
        result, mask = result.numpy(), mask.numpy()
    return (result, mask) if return_mask else result


def fan_to_parallel(
    sinogram: TensorType, source: FanBeamGeometry, target: ParallelBeamGeometry, *,
    fill_value: float | None = None, return_mask: bool = False,
) -> TensorType | tuple[TensorType, TensorType]:
    """Rebin line integrals from a flat fan beam onto a parallel grid.

    Angles and detector coordinates follow TacTomo conventions. Array axes
    end in (angle, detector), with any leading batch/channel axes retained.
    Interpolation uses measured samples of the ray or its opposite. Inputs
    must be from parameterized scans in the same world coordinate frame and
    unit. The fan segments must contain the scanned object's support.

    Missing samples raise an error unless a real scalar ``fill_value`` is
    provided. Request ``return_mask=True`` to get the unbatched target-grid
    coverage alongside the output. Both preserve the input's array format
    and device. Torch rebinning is differentiable in the line integrals.
    """
    _validate_geometries(source, target, FanBeamGeometry, ParallelBeamGeometry)
    theta = _angles(target)
    distance = _detectors(target) - _normal_offset(theta, source.image_center, target.image_center)
    ratio = distance / source.source_distance
    gamma = np.arcsin(np.clip(ratio, -1.0, 1.0))
    detector = (source.source_distance + source.detector_distance) * np.tan(gamma)
    direct = theta - math.pi / 2 - gamma, detector
    opposite = theta + math.pi / 2 + gamma, -detector
    return _rebin(sinogram, source, direct, opposite, np.abs(ratio) < 1.0, fill_value, return_mask)


def parallel_to_fan(
    sinogram: TensorType, source: ParallelBeamGeometry, target: FanBeamGeometry, *,
    fill_value: float | None = None, return_mask: bool = False,
) -> TensorType | tuple[TensorType, TensorType]:
    """Rebin parallel line integrals onto a flat fan-beam grid.

    Uses the same trailing (angle, detector) axes, coverage policy, and
    array and differentiation conventions as ``fan_to_parallel``. A complete
    180-degree parallel scan wraps through the opposite detector coordinate.
    """
    _validate_geometries(source, target, ParallelBeamGeometry, FanBeamGeometry)
    gamma = np.arctan(_detectors(target) / (target.source_distance + target.detector_distance))
    theta = _angles(target) + gamma + math.pi / 2
    distance = target.source_distance * np.sin(gamma) + _normal_offset(theta, target.image_center, source.image_center)
    direct = theta, distance
    opposite = theta + math.pi, -distance
    return _rebin(sinogram, source, direct, opposite, True, fill_value, return_mask)
