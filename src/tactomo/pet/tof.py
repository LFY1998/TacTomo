"""Time-of-flight calibration for ordered PET coincidences."""

from dataclasses import dataclass, field
import math
from numbers import Real
from typing import Sequence

from .geometry import _finite


_MM_PER_PS = 0.299792458


@dataclass(frozen=True)
class PETTimeOfFlight:
    """Timing bin edges and Gaussian coincidence resolution in picoseconds.

    Time is arrival at the lower-index detector minus arrival at the
    higher-index detector. A positive timing offset shifts the measured
    difference in the same direction. Unrecorded timing tails are discarded.
    """

    bin_edges_ps: Sequence[float]
    coincidence_fwhm_ps: float
    timing_offset_ps: float | Sequence[float] = field(default=0.0, kw_only=True)

    def __post_init__(self):
        try:
            edges = tuple(self.bin_edges_ps)
        except TypeError as exc:
            raise ValueError("bin_edges_ps must contain at least two timing edges.") from exc
        if len(edges) < 2 or any(
            isinstance(edge, bool) or not isinstance(edge, Real) or math.isnan(edge) for edge in edges
        ) or any(left >= right for left, right in zip(edges, edges[1:])):
            raise ValueError("bin_edges_ps must contain at least two strictly increasing real timing edges.")
        width = _finite("coincidence_fwhm_ps", self.coincidence_fwhm_ps, positive=True)
        if width * (_MM_PER_PS / (2 * math.sqrt(8 * math.log(2)))) == 0:
            raise ValueError("coincidence_fwhm_ps is too small to represent a spatial timing width.")
        offset = self.timing_offset_ps
        if isinstance(offset, Real):
            offset = _finite("timing_offset_ps", offset)
        else:
            try:
                offset = tuple(_finite("timing_offset_ps", value) for value in offset)
            except TypeError as exc:
                raise ValueError("timing_offset_ps must be a scalar or a sequence of offsets.") from exc
            if not offset:
                raise ValueError("timing_offset_ps must contain at least one offset.")
        object.__setattr__(self, "bin_edges_ps", tuple(float(edge) for edge in edges))
        object.__setattr__(self, "coincidence_fwhm_ps", width)
        object.__setattr__(self, "timing_offset_ps", offset)

    @property
    def n_bins(self) -> int:
        return len(self.bin_edges_ps) - 1
