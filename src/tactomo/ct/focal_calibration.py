"""Fit an effective one-dimensional focal spot from measured edge MTFs."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real

import numpy as np

from .focal import FocalSpot
from .geometry.base import finite_real


@dataclass(frozen=True)
class RectangularFocalSpotFit:
    """Effective source-plane width and detector-plane MTF fit error."""

    width_mm: float
    mtf_rmse: float

    def focal_spot(self, *, samples_u: int = 17) -> FocalSpot:
        """Use the fitted transverse profile for finite-source projection."""
        return FocalSpot.rectangle(self.width_mm, samples_u=samples_u)


@dataclass(frozen=True)
class TiltedFocalSpotFit:
    """Anode-plane length, signed angle and apparent width fit error."""

    length_mm: float
    anode_angle_deg: float
    width_rmse_mm: float

    def focal_spot(self, *, samples_u: int = 17, height_mm: float = 0, samples_v: int = 5) -> FocalSpot:
        """Use the same fitted source plane across the whole detector."""
        return FocalSpot.tilted_rectangle(
            self.length_mm, self.anode_angle_deg, height_mm, samples_u=samples_u, samples_v=samples_v,
        )


def _measurement(values, name, *, signed=False):
    array = np.asarray(values)
    if array.ndim != 1 or not np.issubdtype(array.dtype, np.number) or np.iscomplexobj(array):
        raise ValueError(f"{name} must contain one dimension of real values.")
    array = array.astype(np.float64, copy=False)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite.")
    if not signed and (array < 0).any():
        raise ValueError(f"{name} must be nonnegative.")
    return array


def fit_tilted_focal_spot(edge_offsets_mm, apparent_widths_mm, *, source_to_edge_mm: float) -> TiltedFocalSpotFit:
    """Fit one uniform inclined source from local focal widths on a plane.

    Offsets are in object-plane mm along detector U. The local apparent
    width can come from `fit_rectangular_focal_spot_mtf`. The data and the
    central ray must be on the same side of an edge-on view of the anode.
    The affine fit is the first-order approximation for a small source
    relative to the source-to-edge distance. The returned spot is projected
    using the full geometry.
    """
    finite_real("source_to_edge_mm", source_to_edge_mm, positive=True)
    offsets = _measurement(edge_offsets_mm, "Edge offsets", signed=True)
    widths = _measurement(apparent_widths_mm, "Apparent widths")
    if offsets.shape != widths.shape:
        raise ValueError("Edge offset and apparent width arrays must have matching shapes.")
    if np.unique(offsets).size < 2:
        raise ValueError("Use at least two distinct edge offsets to identify the anode angle.")
    if (np.abs(offsets) > np.finfo(np.float32).max).any() or (widths > np.finfo(np.float32).max).any():
        raise ValueError("Edge offsets and widths must be representable as float32.")
    if not widths.any():
        return TiltedFocalSpotFit(0.0, 90.0, 0.0)
    distance = float(source_to_edge_mm)
    # Center and scale the signed positions before recovering the slope in
    # normalized field coordinates and the on-axis intercept.
    centered = offsets - offsets.mean()
    sampled_span = np.max(np.abs(centered))
    relative = centered / sampled_span
    slope = float(np.dot(relative, widths - widths.mean()) / np.dot(relative, relative))
    slope = slope * (distance / sampled_span)
    center_width = float(widths.mean() - slope * (offsets.mean() / distance))
    predicted = center_width + slope * (offsets / distance)
    if not math.isfinite(center_width) or center_width <= 0 or np.any(predicted < 0):
        raise ValueError("Use widths from the same side of the anode's edge-on direction as the central ray.")
    length = math.hypot(center_width, slope)
    finite_real("Fitted focal spot length", length)
    angle = math.copysign(math.degrees(math.atan2(center_width, abs(slope))), slope)
    rmse = float(np.sqrt(np.mean((widths - predicted) ** 2)))
    return TiltedFocalSpotFit(length, angle, rmse)


def fit_rectangular_focal_spot_mtf(
    frequency_per_mm,
    system_mtf,
    detector_mtf,
    *,
    magnification: float,
    max_width_mm: float,
) -> RectangularFocalSpotFit:
    """Fit a uniform source width to a measured transverse MTF by least squares.

    Both MTF arrays are magnitudes on the same detector-plane frequency
    samples, in cycles/mm. Use a contact-edge measurement for the detector
    MTF and a magnified edge for the system MTF. The magnification is the
    source-to-detector distance divided by the source-to-edge distance.
    A uniform focal spot of width `w` yields detector-plane blur of width
    `w * (magnification - 1)`. The width bound should cover the expected
    physical extent. The fit describes the apparent profile in the direction
    of measurement at that edge location.
    """
    if (
        isinstance(magnification, bool) or not isinstance(magnification, Real)
        or not math.isfinite(magnification) or magnification <= 1
    ):
        raise ValueError("Magnification must be finite and greater than one.")
    if (
        isinstance(max_width_mm, bool) or not isinstance(max_width_mm, Real)
        or not math.isfinite(max_width_mm) or max_width_mm <= 0
    ):
        raise ValueError("The source width bound must be finite and positive.")
    frequency = _measurement(frequency_per_mm, "Frequencies")
    system = _measurement(system_mtf, "System MTF")
    detector = _measurement(detector_mtf, "Detector MTF")
    if frequency.shape != system.shape or frequency.shape != detector.shape:
        raise ValueError("Frequency and MTF arrays must have matching shapes.")
    informative = (frequency > 0) & (detector > 0)
    if np.unique(frequency[informative]).size < 2:
        raise ValueError("At least two positive frequencies need a nonzero detector response.")
    optical_frequency = frequency * (magnification - 1)
    if not np.isfinite(optical_frequency * max_width_mm).all():
        raise ValueError("Frequencies, width bound, and magnification must give a finite phase.")

    def objective(width):
        predicted = np.abs(np.sinc(optical_frequency * width)) * detector
        return float(np.mean((predicted - system) ** 2))

    # The magnitude of the sinc oscillates. Search the width range before
    # refining the best interval and keep both physically possible endpoints.
    grid = np.linspace(0, max_width_mm, 513)
    objective_values = [objective(width) for width in grid]
    best = int(np.argmin(objective_values))
    low = grid[max(best - 1, 0)]
    high = grid[min(best + 1, len(grid) - 1)]
    ratio = (math.sqrt(5) - 1) / 2
    for _ in range(48):
        left = high - (high - low) * ratio
        right = low + (high - low) * ratio
        if objective(left) < objective(right):
            high = right
        else:
            low = left
    width = float(min((grid[best], (low + high) / 2), key=objective))
    return RectangularFocalSpotFit(width, math.sqrt(objective(width)))
