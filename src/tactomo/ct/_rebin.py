"""Interpolate between flat fan-beam and parallel-beam line-integral grids."""

from __future__ import annotations

import math
from numbers import Real
from typing import NamedTuple

import numpy as np
import torch

from tactomo.core import ExecutionConfig, TensorType
from tactomo.core.tensors import as_tensor

from .geometry import FanBeamGeometry, ParallelBeamGeometry
from .geometry.base import is_full_turn


_ANGLE_EPS = 32 * np.finfo(np.float64).eps * math.tau
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


class _SamplingGrid(NamedTuple):
    first_view: TensorType
    second_view: TensorType
    first_detector: TensorType
    second_detector: TensorType
    fraction: TensorType
    covered: TensorType


class _Stencil(NamedTuple):
    first_left: TensorType
    first_right: TensorType
    first_fraction: TensorType
    second_left: TensorType
    second_right: TensorType
    second_fraction: TensorType
    view_fraction: TensorType
    covered: TensorType


class _CachedStencil(NamedTuple):
    device: torch.device
    dtype: torch.dtype
    stencil: _Stencil
    stream: torch.cuda.Stream | None
    ready: torch.cuda.Event | None


def _validate_geometries(source, target, source_type, target_type):
    if not isinstance(source, source_type) or not isinstance(target, target_type):
        raise TypeError(f"Expected {source_type.__name__} as source and {target_type.__name__} as target.")
    if source.is_calibrated or target.is_calibrated:
        raise ValueError("Direct fan/parallel rebinning requires parameterized scan geometries.")
    if source.unit != target.unit:
        raise ValueError("Source and target geometries must use the same physical unit.")


def _angles(geometry, device):
    start, stop = geometry.angle_range
    phase = math.remainder(start, math.tau)
    if device is None:
        offsets = np.linspace(0.0, stop - start, geometry.n_angles, endpoint=geometry.includes_endpoint)
    else:
        offsets = torch.arange(geometry.n_angles, dtype=torch.float64, device=device)
        steps = max(1, geometry.n_angles - int(geometry.includes_endpoint))
        offsets.mul_((stop - start) / steps)
        if geometry.n_angles > 1 and geometry.includes_endpoint:
            offsets[-1] = stop - start
    return phase + offsets[:, None]


def _detectors(geometry, device):
    coordinates = (np.arange(geometry.n_detectors) if device is None
                   else torch.arange(geometry.n_detectors, dtype=torch.float64, device=device))
    return ((coordinates - geometry.detector_center) * geometry.detector_spacing
            + geometry.detector_offset)[None, :]


def _normal_offset(theta, source_center, target_center, ops):
    dx = source_center[0] - target_center[0]
    dy = source_center[1] - target_center[1]
    return dx * ops.cos(theta) + dy * ops.sin(theta)


def _detector_index(geometry, distance, ops):
    coordinate = (distance - geometry.detector_offset) / geometry.detector_spacing + geometry.detector_center
    upper = geometry.n_detectors - 1
    tolerance = 32 * np.finfo(np.float64).eps * max(1, upper)
    valid = (coordinate >= -tolerance) & (coordinate <= upper + tolerance)
    return ops.clip(coordinate, 0, upper), valid


def _sampling_grid(geometry, theta, distance, *, ops):
    start, stop = geometry.angle_range
    direction = 1 if stop > start else -1
    phase = ops.remainder(direction * (theta - math.remainder(start, math.tau)), math.tau)
    phase = ops.where(phase >= math.tau - _ANGLE_EPS, 0.0, phase)

    span = geometry.scan_range
    half_turn = isinstance(geometry, ParallelBeamGeometry) and abs(span - math.pi) <= 1e-4
    period = math.pi if half_turn else math.tau if is_full_turn(span) else None
    count = geometry.n_angles
    if count == 1:
        index = ops.zeros_like(phase, dtype=torch.int64 if ops is torch else np.int64)
        fraction = ops.zeros_like(phase)
        u, u_valid = _detector_index(geometry, distance, ops)
        return _SamplingGrid(index, index, u, u, fraction, (phase <= _ANGLE_EPS) & u_valid)

    step = span / (count - int(geometry.includes_endpoint))
    end = step * (count - 1)
    scanned = phase <= end + _ANGLE_EPS
    index = ops.clip(phase / step, 0, count - 1)
    first_view = index.to(torch.int64) if ops is torch else index.astype(np.int64)
    second_view = ops.clip(first_view + 1, None, count - 1)
    fraction = index - first_view

    # Close a complete angular grid with its first measured row. For
    # parallel half scans this virtual row has the opposite line normal.
    if period is not None and period > end:
        seam = ~scanned & (phase <= period + _ANGLE_EPS)
        second_view = ops.where(seam, 0, second_view)
        fraction = ops.where(seam, ops.clip((phase - end) / (period - end), 0, 1), fraction)
        scanned |= seam
    else:
        seam = ops.zeros_like(scanned)

    first_detector, first_valid = _detector_index(geometry, distance, ops)
    if half_turn and seam.any():
        second_detector, second_valid = _detector_index(geometry, ops.where(seam, -distance, distance), ops)
    else:
        second_detector, second_valid = first_detector, first_valid
    covered = scanned & (first_valid | (fraction == 1)) & (second_valid | (fraction == 0))
    return _SamplingGrid(first_view, second_view, first_detector, second_detector, fraction, covered)


def _detector_stencil(view, coordinate, n_detectors, index_dtype, ops):
    if ops is torch:
        low = coordinate.to(index_dtype)
        first = view.to(index_dtype) * n_detectors
    else:
        low = coordinate.astype(index_dtype)
        first = np.multiply(view, n_detectors, dtype=index_dtype)
    second = first + ops.clip(low, None, n_detectors - 2) + 1
    first += low
    return first.ravel(), second.ravel(), (coordinate - low).ravel()


def _flat_indices(mask, ops):
    return mask.ravel().nonzero().flatten() if ops is torch else np.flatnonzero(mask)


def _stencil(geometry, direct, opposite, eligible, *, ops):
    grid = _sampling_grid(geometry, *direct, ops=ops)
    missing = _flat_indices(eligible & ~grid.covered, ops)
    if missing.shape[0]:
        # A half scan often covers one orientation of a line. Evaluate its
        # conjugate only where the original interpolation was unavailable.
        fallback = _sampling_grid(geometry, *(parameter.ravel()[missing] for parameter in opposite), ops=ops)
        covered = _flat_indices(fallback.covered, ops)
        if covered.shape[0]:
            selected = missing[covered]
            stencils = []
            for own, other in zip(grid, fallback):
                if ops is torch:
                    correction = own.clone(memory_format=torch.contiguous_format)
                    correction.flatten()[selected] = other[covered]
                else:
                    correction = own.copy()
                    correction.flat[selected] = other[covered]
                stencils.append(correction)
            grid = _SamplingGrid(*stencils)
    size = geometry.n_angles * geometry.n_detectors
    if ops is torch:
        index_dtype = torch.int32 if size - 1 <= np.iinfo(np.int32).max else torch.int64
    else:
        index_dtype = np.int32 if size - 1 <= np.iinfo(np.int32).max else np.int64
    return _Stencil(
        *_detector_stencil(grid.first_view, grid.first_detector, geometry.n_detectors, index_dtype, ops),
        *_detector_stencil(grid.second_view, grid.second_detector, geometry.n_detectors, index_dtype, ops),
        grid.fraction.ravel(), eligible & grid.covered,
    )


def _fan_to_parallel_queries(source, target, device, ops):
    theta = _angles(target, device)
    distance = _detectors(target, device) - _normal_offset(theta, source.image_center, target.image_center, ops)
    ratio = distance / source.source_distance
    gamma = ops.arcsin(ops.clip(ratio, -1.0, 1.0))
    detector = (source.source_distance + source.detector_distance) * ops.tan(gamma)
    return (theta - math.pi / 2 - gamma, detector), (theta + math.pi / 2 + gamma, -detector), ops.abs(ratio) < 1.0


def _parallel_to_fan_queries(source, target, device, ops):
    gamma = ops.arctan(_detectors(target, device) / (target.source_distance + target.detector_distance))
    theta = _angles(target, device) + gamma + math.pi / 2
    offset = _normal_offset(theta, target.image_center, source.image_center, ops)
    distance = target.source_distance * ops.sin(gamma) + offset
    return (theta, distance), (theta + math.pi, -distance), True


def _interpolate_detector(data, left, right, fraction):
    return torch.lerp(data.index_select(-1, left), data.index_select(-1, right), fraction)


class PlanarRebinPlan:
    """Reuse the sampling stencil for a fixed fan/parallel geometry pair.

    Supply one parameterized flat fan-beam geometry and one parameterized
    parallel-beam geometry, in source-to-target order. Both must use the
    same physical unit and coordinate frame. Each call accepts line
    integrals with trailing (angle, detector) axes, as in the one-shot tools.

    ``device`` selects CPU or CUDA to prepare the geometry stencil. The
    prepared stencil is stored on CPU so a saved plan can be loaded on
    either device. Only the last used device and working precision are
    cached for interpolation, including across CUDA streams. The plan
    retains only these numeric tables. Returned masks can be modified by
    the caller without affecting the plan.
    """

    def __init__(
        self, source: FanBeamGeometry | ParallelBeamGeometry, target: FanBeamGeometry | ParallelBeamGeometry,
        *, device: torch.device | str = "cpu",
    ):
        compute = ExecutionConfig(device=device).resolve_device()
        cuda = compute if compute.type == "cuda" else None
        ops = torch if cuda is not None else np
        if isinstance(source, FanBeamGeometry):
            _validate_geometries(source, target, FanBeamGeometry, ParallelBeamGeometry)
            queries = _fan_to_parallel_queries(source, target, cuda, ops)
        else:
            _validate_geometries(source, target, ParallelBeamGeometry, FanBeamGeometry)
            queries = _parallel_to_fan_queries(source, target, cuda, ops)
        self._source_shape = (source.n_angles, source.n_detectors)
        stencil = _stencil(source, *queries, ops=ops)
        self._host_stencil = stencil if cuda is None else _Stencil(*(array.cpu().numpy() for array in stencil))
        self._target_shape = self._host_stencil.covered.shape
        self._missing = self._host_stencil.covered.size - int(np.count_nonzero(self._host_stencil.covered))
        self._cached_stencil = None

    def __getstate__(self):
        return {**self.__dict__, "_cached_stencil": None}

    @torch.inference_mode(False)
    def _tensor_stencil(self, device, dtype):
        cached = self._cached_stencil
        stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
        if cached is None or cached.device != device or cached.dtype != dtype:
            stencil = _Stencil(*(
                torch.as_tensor(value, device=device, dtype=dtype if value.dtype == np.float64 else None)
                for value in self._host_stencil
            ))
            ready = stream.record_event() if stream is not None else None
            cached = _CachedStencil(device, dtype, stencil, stream, ready)
            self._cached_stencil = cached
        if stream is not None and stream != cached.stream:
            stream.wait_event(cached.ready)
            for tensor in cached.stencil:
                tensor.record_stream(stream)
        return cached.stencil

    def __call__(
        self, sinogram: TensorType, *, fill_value: float | None = None, return_mask: bool = False,
    ) -> TensorType | tuple[TensorType, TensorType]:
        """Interpolate the line integrals and optionally return target coverage.

        Missing samples raise unless ``fill_value`` is given. Output and mask
        follow the input's array type and device, and the output preserves
        dtype. Torch values retain gradients in the line integrals.
        """
        data = as_tensor(sinogram)
        if data.layout != torch.strided or data.is_nested or data.dtype not in _SUPPORTED_DTYPES:
            raise TypeError("sinogram must be a dense float16, bfloat16, float32, or float64 array.")
        if data.ndim < 2 or tuple(data.shape[-2:]) != self._source_shape:
            raise ValueError(f"sinogram must have trailing (A,U) axes of shape {self._source_shape}.")
        if fill_value is not None and (isinstance(fill_value, bool) or not isinstance(fill_value, Real)):
            raise TypeError("fill_value must be a real scalar or None.")
        if fill_value is None and self._missing:
            raise ValueError(
                f"{self._missing} target rays are outside the measured sampling grid. Set fill_value to handle gaps."
            )

        working_dtype = torch.float64 if data.dtype == torch.float64 else torch.float32
        stencil = self._tensor_stencil(data.device, working_dtype)
        flattened = data.flatten(-2).to(working_dtype)
        first = _interpolate_detector(flattened, stencil.first_left, stencil.first_right, stencil.first_fraction)
        second = _interpolate_detector(flattened, stencil.second_left, stencil.second_right, stencil.second_fraction)
        result = torch.lerp(first, second, stencil.view_fraction).reshape(*data.shape[:-2], *self._target_shape)
        if fill_value is not None and self._missing:
            result = torch.where(stencil.covered, result, float(fill_value))
        result = result.to(data.dtype)
        numpy_input = isinstance(sinogram, np.ndarray)
        if numpy_input:
            result = result.numpy()
        if return_mask:
            mask = stencil.covered.clone()
            return result, mask.numpy() if numpy_input else mask
        return result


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
    Use ``PlanarRebinPlan`` when reusing the same geometry pair.
    """
    _validate_geometries(source, target, FanBeamGeometry, ParallelBeamGeometry)
    return PlanarRebinPlan(source, target)(sinogram, fill_value=fill_value, return_mask=return_mask)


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
    return PlanarRebinPlan(source, target)(sinogram, fill_value=fill_value, return_mask=return_mask)
