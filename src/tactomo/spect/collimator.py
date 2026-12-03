"""Resolution of a parallel-hole collimator and its detector."""

from dataclasses import dataclass, field
import math

from .geometry import _real


@dataclass(frozen=True)
class ParallelHoleCollimator:
    """Gaussian approximation to the transaxial collimator-detector response.

    Hole diameter and length describe the geometric collimator resolution.
    The crystal gap is the distance from the back of the collimator to its
    detection plane. Intrinsic detector resolution is expressed as FWHM.
    All distances are in mm. Depth interpolation uses knots at most
    `depth_step_mm` apart.
    """

    hole_diameter_mm: float
    hole_length_mm: float
    intrinsic_fwhm_mm: float = field(default=0.0, kw_only=True)
    crystal_gap_mm: float = field(default=0.0, kw_only=True)
    depth_step_mm: float = field(default=10.0, kw_only=True)

    def __post_init__(self):
        for name in ("hole_diameter_mm", "hole_length_mm", "depth_step_mm"):
            object.__setattr__(self, name, _real(name, getattr(self, name), positive=True))
        for name in ("intrinsic_fwhm_mm", "crystal_gap_mm"):
            value = _real(name, getattr(self, name))
            if value < 0:
                raise ValueError(f"{name} must be nonnegative.")
            object.__setattr__(self, name, value)

    def _geometric_fwhm(self, distance_mm):
        return self.hole_diameter_mm * (1 + (distance_mm + self.crystal_gap_mm) / self.hole_length_mm)

    def fwhm_mm(self, distance_mm: float) -> float:
        """Return modeled system resolution at a source-to-front-face distance."""
        distance = _real("distance_mm", distance_mm)
        if distance < 0:
            raise ValueError("distance_mm must be nonnegative.")
        return math.hypot(self._geometric_fwhm(distance), self.intrinsic_fwhm_mm)
