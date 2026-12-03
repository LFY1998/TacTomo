"""Conservative detector-plane resampling and convolution for scatter PSFs."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral, Real

import torch

from tactomo.core import TensorType
from tactomo.core.tensors import as_tensor


def _pitch_axes(pitch, ndim, *, name="scatter footprint"):
    values = (pitch,) * ndim if isinstance(pitch, Real) else pitch
    if not isinstance(values, (tuple, list)) or len(values) != ndim or any(
        isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0
        for value in values
    ):
        raise ValueError(f"pitch_mm must provide a positive finite spacing per {name} axis.")
    return tuple(map(float, values))


def _normalized_footprint(weights, pitch_mm, *, name):
    source = as_tensor(weights)
    if source.is_complex() or source.layout != torch.strided or source.is_nested or source.is_quantized:
        raise TypeError(f"{name} weights must be a dense, real array.")
    if source.ndim not in (1, 2) or any(size < 1 or size % 2 == 0 for size in source.shape):
        raise ValueError(f"{name} weights need one or two odd, nonempty axes.")
    pitch = _pitch_axes(pitch_mm, source.ndim, name=name.lower())
    masses = source.detach().to(dtype=torch.float64, copy=True)
    if not (torch.isfinite(masses) & (masses >= 0)).all() or not (masses > 0).any():
        raise ValueError(f"{name} weights must be finite and nonnegative with positive mass.")
    masses.div_(masses.max())
    masses.div_(masses.sum())
    dtype = torch.float64 if source.dtype == torch.float64 else torch.float32
    spacing = pitch[0] if isinstance(pitch_mm, Real) or source.ndim == 1 else pitch
    return masses.to(dtype=dtype).contiguous(), spacing


@dataclass(frozen=True)
class ScatterFootprint:
    """Calibrated scatter probability masses on a centered detector grid.

    The weights have odd shape `(U,)` or `(U, V)`; their midpoint is the
    source ray. Indices increasing from this midpoint describe positive
    detector offsets. Each weight is the integrated probability of landing
    in its cell. Construction copies and normalizes the weights to unit sum.

    `pitch_mm` uses the same axis order. A scalar gives equal spacing on
    every axis. The operator treats the probability density as uniform
    within each calibration cell when detector spacing changes.
    """

    weights: TensorType
    pitch_mm: float | tuple[float, float]

    def __post_init__(self):
        weights, pitch = _normalized_footprint(self.weights, self.pitch_mm, name="Scatter footprint")
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "pitch_mm", pitch)


def _resample_axis(weights, axis, target_radius, source_pitch, target_pitch):
    source_size = weights.shape[axis]
    extent_cells = (source_size / 2) * (source_pitch / target_pitch)
    extent_radius = min(target_radius, max(0.0, extent_cells - 0.5))
    radius = math.ceil(extent_radius)
    if source_pitch == target_pitch:
        center = source_size // 2
        return weights.narrow(axis, center - radius, 2 * radius + 1)

    # Integrate the piecewise-constant calibration density along one axis.
    # Each output cell mass is the difference of CDF values at its edges.
    masses = weights.movedim(axis, -1)
    cumulative = torch.nn.functional.pad(masses.cumsum(-1), (1, 0))
    boundaries = torch.arange(-radius, radius + 2, dtype=weights.dtype, device=weights.device) - 0.5
    ratio = target_pitch / source_pitch
    if math.isinf(ratio):
        # At this scale the centered target cell contains the calibration grid.
        return masses.sum(dim=-1, keepdim=True).movedim(-1, axis)
    boundaries = (boundaries * ratio + source_size / 2).clamp(0, source_size)
    cells = boundaries.to(torch.long).clamp_max(source_size - 1)
    samples = cumulative.index_select(-1, cells) + masses.index_select(-1, cells) * (boundaries - cells)
    return samples.diff(dim=-1).clamp_min(0).movedim(-1, axis)


def _prepare_footprint(footprint, detector_shape, pitch_mm, *, name="scatter footprint"):
    """Rebin by cell overlap and keep the mass that can reach the panel."""
    source = footprint.weights
    shape = tuple(detector_shape)
    if len(shape) != source.ndim or any(
        isinstance(size, bool) or not isinstance(size, Integral) or size < 1 for size in shape
    ):
        raise ValueError(f"Detector shape must have a positive size per {name} axis.")
    native_pitch = _pitch_axes(footprint.pitch_mm, source.ndim, name=name)
    target_pitch = _pitch_axes(pitch_mm, source.ndim, name=name)
    weights = source if native_pitch == target_pitch else source.to(dtype=torch.float64)
    for axis, (size, old_pitch, new_pitch) in enumerate(zip(shape, native_pitch, target_pitch)):
        weights = _resample_axis(weights, axis, size - 1, old_pitch, new_pitch)
    return weights.to(dtype=source.dtype, copy=True).contiguous()


def _footprint_blur(values, kernel, *, adjoint=False):
    """Apply a centered convolution, with zero outside the detector panel."""
    if not values.numel():
        return values
    kernel = kernel.to(values)
    if kernel.numel() == 1:
        return values * kernel.reshape(())
    axes = tuple(range(-kernel.ndim, 0))
    panel = values.shape[-kernel.ndim:]
    # The discarded high end can wrap only into the low end that we crop.
    # Padding each axis by the kernel radius keeps the panel itself linear.
    fft_shape = tuple(max(support, size + support // 2) for size, support in zip(panel, kernel.shape))
    if adjoint:
        kernel = kernel.flip(axes)
    signal = torch.fft.rfftn(values, s=fft_shape, dim=axes)
    transfer = torch.fft.rfftn(kernel, s=fft_shape, dim=axes)
    filtered = torch.fft.irfftn(signal * transfer, s=fft_shape, dim=axes)
    crop = tuple(slice(support // 2, support // 2 + size) for size, support in zip(panel, kernel.shape))
    return filtered[(..., *crop)]
