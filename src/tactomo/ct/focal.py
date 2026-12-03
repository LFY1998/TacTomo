"""Finite X-ray focal spots in the scanner's rotating detector coordinates."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral, Real
from sys import float_info

import numpy as np

from .geometry import ConeBeamGeometry, FanBeamGeometry
from .geometry.base import finite_real
from .kernels._operators import apply_linear


def _length(value):
    finite_real("Focal spot dimension or offset in mm", value)
    return float(value)


def _midpoints(extent, count):
    extent = _length(extent)
    if extent < 0:
        raise ValueError("Focal spot dimensions must be nonnegative.")
    if isinstance(count, bool) or not isinstance(count, Integral) or count < 1:
        raise ValueError("Focal spot sample counts must be positive integers.")
    if extent == 0:
        return (0.0,)
    return tuple((i - 0.5 * (count - 1)) * (extent / count) for i in range(count))


@dataclass(frozen=True)
class FocalSpot:
    """Subsource quadrature in the scanner's rotating frame.

    Offsets (u, v) are in mm. Positive u follows the detector tangent and
    positive v follows the axial direction. Weights represent relative
    incident fluence and are normalized to sum to one. Fan beam requires
    zero axial offset. Positive radial offsets move toward the detector.
    Every subsource views the same detector centers.
    """

    offsets_mm: tuple[tuple[float, float], ...]
    weights: tuple[float, ...] | None = None
    radial_offsets_mm: tuple[float, ...] | None = None

    def __post_init__(self):
        try:
            offsets = tuple(tuple(_length(component) for component in pair) for pair in self.offsets_mm)
        except TypeError as exc:
            raise ValueError("Focal spot offsets must contain (u, v) pairs in mm.") from exc
        if not offsets or any(len(pair) != 2 for pair in offsets):
            raise ValueError("Focal spot offsets must contain at least one (u, v) pair in mm.")
        try:
            radial = (
                (0.0,) * len(offsets) if self.radial_offsets_mm is None
                else tuple(_length(value) for value in self.radial_offsets_mm)
            )
        except TypeError as exc:
            raise ValueError("Focal spot radial offsets must match the (u, v) pairs.") from exc
        if len(radial) != len(offsets):
            raise ValueError("Focal spot radial offsets must match the (u, v) pairs.")
        weights = (1.0,) * len(offsets) if self.weights is None else tuple(self.weights)
        if len(weights) != len(offsets) or any(
            isinstance(weight, bool) or not isinstance(weight, Real)
            or weight < 0 or weight > float_info.max or not math.isfinite(weight)
            for weight in weights
        ):
            raise ValueError("Focal spot weights must be finite, nonnegative and match the offsets.")
        maximum = max(weights)
        if not maximum:
            raise ValueError("At least one focal spot weight must be positive.")
        scaled = tuple(weight / maximum for weight in weights)
        total = math.fsum(scaled)
        object.__setattr__(self, "offsets_mm", offsets)
        object.__setattr__(self, "weights", tuple(weight / total for weight in scaled))
        object.__setattr__(self, "radial_offsets_mm", radial)

    @classmethod
    def rectangle(
        cls, width_mm: float, height_mm: float = 0.0, *, samples_u: int = 5, samples_v: int = 5,
    ) -> FocalSpot:
        """Use equally weighted midpoint samples over a uniform focal rectangle."""
        u_positions = _midpoints(width_mm, samples_u)
        v_positions = _midpoints(height_mm, samples_v)
        return cls(tuple((u, v) for u in u_positions for v in v_positions))

    @classmethod
    def tilted_rectangle(
        cls, length_mm: float, anode_angle_deg: float, height_mm: float = 0.0, *,
        samples_u: int = 5, samples_v: int = 5,
    ) -> FocalSpot:
        """Use a uniform inclined rectangle with a signed anode angle.

        `length_mm` is measured along the anode in the transverse plane.
        Its on-axis apparent width is `length_mm * sin(abs(angle))`.
        Positive angles make the apparent width grow initially toward
        positive detector U. Negative angles mirror the profile.
        """
        finite_real("anode_angle_deg", anode_angle_deg)
        if not 0 < abs(anode_angle_deg) <= 90:
            raise ValueError("anode_angle_deg must have magnitude in (0, 90] degrees.")
        if abs(anode_angle_deg) == 90:
            return cls.rectangle(length_mm, height_mm, samples_u=samples_u, samples_v=samples_v)
        angle = math.radians(anode_angle_deg)
        tangent, radial = math.sin(angle), -math.cos(angle)
        transverse = _midpoints(length_mm, samples_u)
        axial = _midpoints(height_mm, samples_v)
        return cls(
            tuple((tangent * along, height) for along in transverse for height in axial),
            radial_offsets_mm=tuple(radial * along for along in transverse for _ in axial),
        )

    def _geometry_samples(self, geometry):
        if not isinstance(geometry, (FanBeamGeometry, ConeBeamGeometry)):
            raise ValueError("Finite focal spots require fan-beam or cone-beam geometry.")
        geometry._require_parametric()
        if isinstance(geometry, FanBeamGeometry) and any(v != 0 for _, v in self.offsets_mm):
            raise ValueError("2D fan-beam geometry supports tangent and radial focal spot offsets.")
        unit = 0.1 if geometry.unit == "cm" else 1.0
        samples = tuple(
            (u * unit, v * unit, radial * unit, weight)
            for (u, v), radial, weight in zip(self.offsets_mm, self.radial_offsets_mm, self.weights) if weight > 0
        )
        # Check native-precision separation before any ray divides by it.
        with np.errstate(over="ignore", invalid="ignore"):
            if isinstance(geometry, FanBeamGeometry):
                pitch = geometry.pixel_size
                distance = np.float32((geometry.source_distance + geometry.detector_distance) / pitch)
                for u, _, radial, _ in samples:
                    finite_real("Tangent focal spot offset in pixels", u / pitch)
                    finite_real("Radial focal spot offset in pixels", radial / pitch)
                separation = (distance - np.float32(sample[2] / pitch) for sample in samples)
            else:
                source = np.float32(geometry.source_distance)
                detector = np.float32(geometry.detector_distance)
                separation = ((source - np.float32(sample[2])) + detector for sample in samples)
            if any(not np.isfinite(length) or length <= 0 for length in separation):
                raise ValueError("Each focal subsource must have a finite positive distance to the detector plane.")
        return samples


def _project_focal_view_chunk(projector, image, angles, focus_u, focus_v, focus_radial):
    """Project a contiguous set of views from one shifted source."""
    if focus_u == 0 and focus_v == 0 and focus_radial == 0:
        return projector._project_norm(image, angles)
    plan = projector._plan
    if isinstance(projector.geometry, FanBeamGeometry):
        pitch = projector.geometry.pixel_size
        offsets = (focus_u / pitch, focus_radial / pitch)
    else:
        offsets = (focus_u, focus_v, focus_radial)
    result = apply_linear(
        projector.kernels.FOCAL_RAYS, image.flatten(0, 1).contiguous(),
        (plan.image_shape, plan.detector_shape, (*plan.ray_parameters, *offsets)), False,
        *angles,
    )
    return result.reshape(*image.shape[:2], *result.shape[1:])
