"""Detector-ring geometry for a single transverse PET slice."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
import math
from numbers import Integral, Real
from typing import Sequence

import numpy as np


def _pair_of(name, values):
    try:
        result = tuple(values)
    except TypeError as exc:
        raise ValueError(f"{name} must contain two values.") from exc
    if len(result) != 2:
        raise ValueError(f"{name} must contain two values.")
    return result


def _is_integer(value):
    return isinstance(value, Integral) and not isinstance(value, bool)


def _finite(name, value, *, positive=False):
    if (
        isinstance(value, bool) or not isinstance(value, Real)
        or not math.isfinite(value) or (positive and value <= 0)
    ):
        description = "positive and finite" if positive else "finite"
        raise ValueError(f"{name} must be a {description} real number.")
    return float(value)


@dataclass(frozen=True)
class RingGeometry:
    """Transverse point detectors with one coincidence bin per selected pair.

    Image coordinates are (Y, X) and distances are in mm. Increasing detector
    indices in the ideal ring rotate counterclockwise from +X plus the configured
    angle offset. A measured position table instead uses its given detector order.
    Pair order defines measurement order. Each pair is undirected.
    """

    image_shape: tuple[int, int]
    n_detectors: int
    detector_radius: float | None
    pixel_spacing: tuple[float, float] = field(default=(1.0, 1.0), kw_only=True)
    detector_pairs: Sequence[tuple[int, int]] | None = field(default=None, kw_only=True)
    angle_offset: float = field(default=0.0, kw_only=True)
    dwell_time: float = field(default=1.0, kw_only=True)
    _calibrated_positions: tuple[tuple[float, float], ...] | None = field(default=None, kw_only=True, repr=False)

    def __post_init__(self):
        shape = _pair_of("image_shape", self.image_shape)
        if any(not _is_integer(size) or size <= 0 for size in shape):
            raise ValueError("image_shape must contain positive integers.")
        if not _is_integer(self.n_detectors) or self.n_detectors < 2:
            raise ValueError("n_detectors must be an integer of at least two.")
        detector_count = int(self.n_detectors)
        angle_offset = _finite("angle_offset", self.angle_offset)
        radius = None
        positions = self._calibrated_positions
        if positions is None:
            radius = _finite("detector_radius", self.detector_radius, positive=True)
            detector_extent = 2 * radius
        else:
            if self.detector_radius is not None or angle_offset != 0:
                raise ValueError("Use either ideal ring parameters or measured detector positions.")
            positions = tuple(
                tuple(_finite("detector_positions_xy_mm", coordinate) for coordinate in _pair_of("detector position", point))
                for point in positions
            )
            if len(positions) != detector_count or len(set(positions)) != detector_count:
                raise ValueError("detector_positions_xy_mm must contain one distinct XY position per detector.")
            detector_extent = 2 * max(math.hypot(x, y) for x, y in positions)
        spacing = tuple(
            _finite("pixel_spacing", size, positive=True)
            for size in _pair_of("pixel_spacing", self.pixel_spacing)
        )
        if not all(math.isfinite(length) for length in (detector_extent, *(n * d for n, d in zip(shape, spacing)))):
            raise ValueError("Image and detector extents must be finite.")
        dwell = _finite("dwell_time", self.dwell_time, positive=True)
        if self.detector_pairs is None:
            pairs = tuple(combinations(range(detector_count), 2))
        else:
            try:
                pairs = tuple(self._detector_pair(pair, detector_count) for pair in self.detector_pairs)
            except TypeError as exc:
                raise ValueError("detector_pairs must be a sequence of detector index pairs.") from exc
            if not pairs or len(pairs) != len(set(pairs)):
                raise ValueError("detector_pairs must contain unique, undirected pairs.")

        object.__setattr__(self, "image_shape", tuple(map(int, shape)))
        object.__setattr__(self, "n_detectors", detector_count)
        object.__setattr__(self, "detector_radius", radius)
        object.__setattr__(self, "_calibrated_positions", positions)
        object.__setattr__(self, "pixel_spacing", spacing)
        object.__setattr__(self, "detector_pairs", pairs)
        object.__setattr__(self, "angle_offset", angle_offset)
        object.__setattr__(self, "dwell_time", dwell)

    @classmethod
    def from_detector_positions(
        cls, image_shape, detector_positions_xy_mm, *, pixel_spacing=(1.0, 1.0), detector_pairs=None,
        dwell_time=1.0,
    ) -> RingGeometry:
        """Build geometry from measured detector XY centers in millimeters.

        Coordinates are relative to the reconstruction center. Row number is
        the detector ID used by ``detector_pairs`` and the TOF sign convention.
        """
        try:
            positions = tuple(detector_positions_xy_mm)
        except TypeError as exc:
            raise ValueError("detector_positions_xy_mm must be a (detectors, 2) sequence.") from exc
        return cls(
            image_shape, len(positions), None, pixel_spacing=pixel_spacing, detector_pairs=detector_pairs,
            dwell_time=dwell_time, _calibrated_positions=positions,
        )

    @property
    def detector_positions_xy_mm(self) -> np.ndarray:
        """Return the point detector centers, in detector index order."""
        if self._calibrated_positions is not None:
            return np.asarray(self._calibrated_positions, dtype=np.float64)
        angles = np.arange(self.n_detectors) * (math.tau / self.n_detectors)
        angles += math.remainder(self.angle_offset, math.tau)
        radial = np.stack((np.cos(angles), np.sin(angles)), axis=1)
        # Snap cardinal axes so a ray along a grid edge has one owner.
        radial[np.abs(radial) < 8 * np.finfo(np.float64).eps] = 0.0
        return self.detector_radius * radial

    @staticmethod
    def _detector_pair(pair, count):
        left, right = _pair_of("detector pair", pair)
        if any(not _is_integer(index) or not 0 <= index < count for index in (left, right)):
            raise ValueError("Detector indices must be integers within the ring.")
        if left == right:
            raise ValueError("A coincidence requires two distinct detectors.")
        return int(min(left, right)), int(max(left, right))

    @property
    def n_lors(self) -> int:
        return len(self.detector_pairs)

    @property
    def measurement_shape(self) -> tuple[int]:
        return (self.n_lors,)
