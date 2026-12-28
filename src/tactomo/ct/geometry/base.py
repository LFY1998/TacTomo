"""
CT geometry abstract base class.

The geometry layer is responsible for:
- describing geometry parameters and derived properties;
- validating parameter consistency;
- staying free of projector/reconstructor details.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import cached_property
import math
from numbers import Integral, Real
from typing import List

import numpy as np

from ..types import GeometryType, ReconstructionMethod


@dataclass(frozen=True)
class CTGeometry(ABC):
    """CT几何基类"""

    @abstractmethod
    def get_type(self) -> GeometryType:
        """返回几何类型"""
        pass

    @abstractmethod
    def validate(self) -> None:
        """验证几何参数有效性"""
        pass

    @abstractmethod
    def get_compatible_methods(self) -> List[ReconstructionMethod]:
        """返回兼容的重建方法"""
        pass

    @property
    def n_views(self) -> int:
        """Number of measurements in acquisition order."""
        return self.n_angles

    @property
    def is_calibrated(self) -> bool:
        """Whether view poses were supplied explicitly."""
        return False

    @cached_property
    def _parametric_fit(self):
        from ._parametric import fit_parametric

        try:
            return fit_parametric(self), None
        except ValueError as exc:
            return None, str(exc)

    def as_parametric(self) -> CTGeometry:
        """Return the equivalent uniform scan or raise if it cannot be verified.

        Explicit views must cover a full circle (parallel also accepts half
        a turn). Both rotation directions and endpoint conventions work.
        Already parameterized geometries are returned unchanged.
        """
        if not self.is_calibrated:
            return self
        fitted, reason = self._parametric_fit
        if fitted is None:
            raise ValueError(f"{reason} Use OSSARTConfig or CGLSConfig for explicit views.")
        return fitted

    def _compatible_methods(self, analytical: ReconstructionMethod) -> List[ReconstructionMethod]:
        iterative = [ReconstructionMethod.SART, ReconstructionMethod.CGLS]
        if self.is_calibrated and self._parametric_fit[0] is None:
            return iterative
        return [analytical, *iterative]

    def _require_parametric(self) -> None:
        if self.is_calibrated:
            raise ValueError("A parameterized scan is required. Per-view poses are available in view_vectors.")

    def _angular_interval(self) -> tuple[float, float]:
        if self.angle_range is None:
            raise ValueError("This geometry uses explicit views and has no generated angular interval.")
        return self.angle_range

    @property
    def scan_range(self) -> float:
        start, stop = self._angular_interval()
        return abs(float(stop) - float(start))

    @property
    def includes_endpoint(self) -> bool:
        if self.angle_endpoint is not None:
            return self.angle_endpoint
        return self.scan_mode not in {"standard", "full"}

    @property
    def angles(self) -> np.ndarray:
        return np.linspace(
            *self._angular_interval(),
            num=self.n_angles,
            endpoint=self.includes_endpoint,
            dtype=np.float32,
        )

    @property
    def angular_weights(self) -> np.ndarray:
        """Angular quadrature in radians, in acquisition order."""
        if self.includes_endpoint and self.n_angles > 1:
            weights = np.full(self.n_angles, self.scan_range / (self.n_angles - 1), np.float32)
            weights[[0, -1]] *= 0.5
            return weights
        return np.full(self.n_angles, self.scan_range / self.n_angles, np.float32)


def fixed_tuple(name: str, value, size: int) -> tuple:
    try:
        result = tuple(value)
    except TypeError as exc:
        raise ValueError(f"{name} must contain {size} values") from exc
    if len(result) != size:
        raise ValueError(f"{name} must contain {size} values")
    return result


def positive_count(name: str, value: int) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, Integral)
        or not 0 < value <= np.iinfo(np.int32).max
    ):
        raise ValueError(f"{name} must be a positive 32-bit integer")


def finite_real(name: str, value: float, *, positive: bool = False) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or abs(value) > np.finfo(np.float32).max
        or not np.isfinite(value)
        or (positive and value < np.finfo(np.float32).tiny)
    ):
        requirement = "positive and finite" if positive else "finite"
        raise ValueError(f"{name} must be {requirement} and representable as float32")


def validate_acquisition(geometry: CTGeometry) -> None:
    positive_count("n_angles", geometry.n_angles)
    for value in geometry.angle_range:
        finite_real("angle_range", value)
    if not 0 < geometry.scan_range <= 2 * np.pi + 1e-4:
        raise ValueError("angle_range must span more than 0 and at most 2π radians")
    if geometry.angle_endpoint is not None and not isinstance(geometry.angle_endpoint, bool):
        raise ValueError("angle_endpoint must be a bool or None")
    if geometry.unit not in ("mm", "cm", "normalized"):
        raise ValueError("unit must be 'mm', 'cm' or 'normalized'")


def is_full_turn(scan_range: float) -> bool:
    return abs(scan_range - math.tau) <= 1e-4
