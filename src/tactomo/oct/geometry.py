"""Calibrated spectral and depth samples for ideal SD-OCT."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from numbers import Real
from typing import Sequence

import torch


def _positive(name, value):
    if (
        not isinstance(value, Real) or isinstance(value, bool)
        or not math.isfinite(value) or value <= 0
    ):
        raise ValueError(f"{name} must be positive and finite.")
    return float(value)


def _samples(name, values, *, allow_descending=False):
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().tolist()
    try:
        grid = tuple(_positive(name, value) for value in values)
    except TypeError as exc:
        raise ValueError(f"{name} must be a sequence of positive sample positions.") from exc
    if not grid:
        raise ValueError(f"{name} must contain at least one position.")
    increasing = all(a < b for a, b in zip(grid, grid[1:]))
    if not increasing and not (
        allow_descending and all(a > b for a, b in zip(grid, grid[1:]))
    ):
        order = "strictly monotonic" if allow_descending else "strictly increasing"
        raise ValueError(f"{name} must be {order}.")
    return grid


def _spectral_vector(name, values, count):
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().tolist()
    if isinstance(values, Real) and not isinstance(values, bool):
        values = (values,) * count
    try:
        samples = tuple(values)
    except TypeError as exc:
        raise ValueError(f"{name} must be a real scalar or have one value per wavenumber.") from exc
    if len(samples) != count or any(
        isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) for value in samples
    ):
        raise ValueError(f"{name} must contain one finite real value per wavenumber.")
    return tuple(float(value) for value in samples)


@dataclass(frozen=True)
class OCTCalibration:
    """Pixel-domain background, vacuum wavenumbers, and differential phase.

    Wavenumbers are in rad/mm. The recorded positive-depth interference
    fringe includes ``+dispersion_phase_rad`` in the sample-arm phase.
    Background and unwrapped dispersion phase use the original pixel order.
    """

    wavenumbers: Sequence[float]
    background: float | Sequence[float] = field(default=0.0, kw_only=True)
    dispersion_phase_rad: float | Sequence[float] | None = field(default=None, kw_only=True)
    refractive_index: float = field(default=1.0, kw_only=True)

    def __post_init__(self):
        wavenumbers = _samples("wavenumbers", self.wavenumbers, allow_descending=True)
        count = len(wavenumbers)
        if count < 2:
            raise ValueError("OCTCalibration requires at least two wavenumbers.")
        phase = self.dispersion_phase_rad
        if phase is not None:
            phase = _spectral_vector("dispersion_phase_rad", phase, count)
        object.__setattr__(self, "wavenumbers", wavenumbers)
        object.__setattr__(self, "background", _spectral_vector("background", self.background, count))
        object.__setattr__(self, "dispersion_phase_rad", phase)
        object.__setattr__(self, "refractive_index", _positive("refractive_index", self.refractive_index))

    @classmethod
    def from_wavelengths_nm(cls, wavelengths_nm: Sequence[float], **kwargs) -> OCTCalibration:
        """Convert monotonic vacuum wavelengths in nm, keeping pixel order."""
        wavelengths = _samples("wavelengths_nm", wavelengths_nm, allow_descending=True)
        return cls(tuple((math.tau * 1e6) / value for value in wavelengths), **kwargs)


@dataclass(frozen=True)
class SpectralGeometry:
    """Vacuum optical wavenumbers in rad/mm and physical depths in mm."""

    wavenumbers: Sequence[float]
    depths: Sequence[float]
    refractive_index: float = field(default=1.0, kw_only=True)

    def __post_init__(self):
        wavenumbers = _samples("wavenumbers", self.wavenumbers, allow_descending=True)
        depths = _samples("depths", self.depths)
        refractive_index = _positive("refractive_index", self.refractive_index)
        if not math.isfinite(2 * refractive_index * max(wavenumbers) * depths[-1]):
            raise ValueError("The round-trip optical phase must be finite.")
        object.__setattr__(self, "wavenumbers", wavenumbers)
        object.__setattr__(self, "depths", depths)
        object.__setattr__(self, "refractive_index", refractive_index)

    @property
    def n_wavenumbers(self) -> int:
        return len(self.wavenumbers)

    @property
    def n_depths(self) -> int:
        return len(self.depths)
