"""Acquisition geometry for 2D parallel-hole SPECT."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from numbers import Integral, Real
from typing import Sequence


def _positive_integer(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


def _real(name: str, value: float, *, positive: bool = False) -> float:
    if (
        isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value)
        or (positive and value <= 0)
    ):
        expected = "positive and finite" if positive else "finite"
        raise ValueError(f"{name} must be a {expected} real number.")
    return float(value)


def _values(name, values, *, length=None):
    try:
        result = tuple(values)
    except TypeError as exc:
        raise ValueError(f"{name} must be a sequence.") from exc
    if not result or (length is not None and len(result) != length):
        expected = f"exactly {length}" if length is not None else "one or more"
        raise ValueError(f"{name} must contain {expected} values.")
    return result


@dataclass(frozen=True)
class ParallelHoleGeometry:
    """Detector plane poses and calibration for a single transverse slice.

    At angle zero the detector faces the object from +X, and increasing
    detector U corresponds to increasing Y. Image axes are (Y, X). Distances
    are in mm, angles in radians and dwell times in seconds.
    """

    image_shape: tuple[int, int]
    n_detectors: int
    detector_spacing: float
    angles: Sequence[float]
    pixel_spacing: tuple[float, float] = field(default=(1.0, 1.0), kw_only=True)
    detector_offset: float | Sequence[float] = field(default=0.0, kw_only=True)
    dwell_time: float | Sequence[float] = field(default=1.0, kw_only=True)
    detector_efficiency: float = field(default=1.0, kw_only=True)
    rays_per_bin: int = field(default=2, kw_only=True)
    orbit_radius_mm: float | Sequence[float] | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        shape = tuple(_positive_integer("image_shape", n) for n in _values("image_shape", self.image_shape, length=2))
        spacing = tuple(
            _real("pixel_spacing", d, positive=True) for d in _values("pixel_spacing", self.pixel_spacing, length=2)
        )
        detector_count = _positive_integer("n_detectors", self.n_detectors)
        detector_spacing = _real("detector_spacing", self.detector_spacing, positive=True)
        angles = tuple(_real("angles", angle) for angle in _values("angles", self.angles))
        detector_offset = self.detector_offset
        if isinstance(detector_offset, Real):
            detector_offset = _real("detector_offset", detector_offset)
            offset_extent = abs(detector_offset)
        else:
            detector_offset = tuple(
                _real("detector_offset", offset)
                for offset in _values("detector_offset", detector_offset, length=len(angles))
            )
            offset_extent = max(map(abs, detector_offset))
        efficiency = _real("detector_efficiency", self.detector_efficiency)
        if not 0.0 <= efficiency <= 1.0:
            raise ValueError("detector_efficiency must be between zero and one.")
        rays_per_bin = _positive_integer("rays_per_bin", self.rays_per_bin)

        values = (
            (self.dwell_time,) * len(angles) if isinstance(self.dwell_time, Real)
            else _values("dwell_time", self.dwell_time, length=len(angles))
        )
        dwell_time = tuple(_real("dwell_time", seconds, positive=True) for seconds in values)
        radii = self.orbit_radius_mm
        if radii is not None:
            values = (radii,) * len(angles) if isinstance(radii, Real) else _values("orbit_radius_mm", radii, length=len(angles))
            radii = tuple(_real("orbit_radius_mm", value, positive=True) for value in values)
        lengths = tuple(n * d for n, d in zip(shape, spacing))
        detector_extent = offset_extent + detector_count * detector_spacing * 0.5
        area = spacing[0] * spacing[1]
        if any(not math.isfinite(length) for length in (*lengths, detector_extent)) or not 0 < area < math.inf:
            raise ValueError("Geometry dimensions must be finite.")

        object.__setattr__(self, "image_shape", shape)
        object.__setattr__(self, "pixel_spacing", spacing)
        object.__setattr__(self, "n_detectors", detector_count)
        object.__setattr__(self, "detector_spacing", detector_spacing)
        object.__setattr__(self, "angles", angles)
        object.__setattr__(self, "detector_offset", detector_offset)
        object.__setattr__(self, "detector_efficiency", efficiency)
        object.__setattr__(self, "dwell_time", dwell_time)
        object.__setattr__(self, "rays_per_bin", rays_per_bin)
        object.__setattr__(self, "orbit_radius_mm", radii)

    @property
    def n_angles(self) -> int:
        return len(self.angles)

    @property
    def detector_offsets_mm(self) -> tuple[float, ...]:
        """Detector U centers in acquisition order, measured from the rotation axis."""
        if isinstance(self.detector_offset, float):
            return (self.detector_offset,) * self.n_angles
        return self.detector_offset

    @property
    def measurement_shape(self) -> tuple[int, int]:
        return self.n_angles, self.n_detectors
