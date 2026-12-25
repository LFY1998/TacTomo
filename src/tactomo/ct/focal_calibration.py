"""Fit an effective one-dimensional focal spot from measured edge MTFs."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real

import numpy as np
import torch

from tactomo.core import ExecutionConfig
from tactomo.core.tensors import as_tensor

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


def _calibration_device(device, *measurements):
    if device is None:
        device = next((value.device for value in measurements if isinstance(value, torch.Tensor) and value.is_cuda), "cpu")
    return ExecutionConfig(device=device).resolve_device()


def _measurement(values, name, device, *, signed=False):
    if isinstance(values, torch.Tensor):
        if (
            values.layout != torch.strided or values.is_nested or values.is_quantized
            or values.ndim != 1 or values.is_complex() or values.dtype == torch.bool
        ):
            raise ValueError(f"{name} must contain one dimension of real values.")
        array = values.detach().to(device=device, dtype=torch.float64)
    else:
        host = np.asarray(values)
        if host.ndim != 1 or not np.issubdtype(host.dtype, np.number) or np.iscomplexobj(host):
            raise ValueError(f"{name} must contain one dimension of real values.")
        array = as_tensor(host.astype(np.float64, copy=False)).to(device=device)
    if not bool(torch.isfinite(array).all()):
        raise ValueError(f"{name} must be finite.")
    if not signed and bool((array < 0).any()):
        raise ValueError(f"{name} must be nonnegative.")
    return array


@torch.no_grad()
def fit_tilted_focal_spot(
    edge_offsets_mm, apparent_widths_mm, *, source_to_edge_mm: float, device: torch.device | str | None = None,
) -> TiltedFocalSpotFit:
    """Fit one uniform inclined source from local focal widths on a plane.

    Offsets are in object-plane mm along detector U. The local apparent
    width can come from `fit_rectangular_focal_spot_mtf`. The data and the
    central ray must be on the same side of an edge-on view of the anode.
    The affine fit is the first-order approximation for a small source
    relative to the source-to-edge distance. The returned spot is projected
    using the full geometry. The fit uses ``device`` or the input CUDA device
    when available in the measurements; host inputs default to CPU.
    """
    finite_real("source_to_edge_mm", source_to_edge_mm, positive=True)
    device = _calibration_device(device, edge_offsets_mm, apparent_widths_mm)
    offsets = _measurement(edge_offsets_mm, "Edge offsets", device, signed=True)
    widths = _measurement(apparent_widths_mm, "Apparent widths", device)
    if offsets.shape != widths.shape:
        raise ValueError("Edge offset and apparent width arrays must have matching shapes.")
    if offsets.numel() < 2 or bool(offsets.amin() == offsets.amax()):
        raise ValueError("Use at least two distinct edge offsets to identify the anode angle.")
    maximum = torch.finfo(torch.float32).max
    if bool((offsets.abs() > maximum).any() | (widths > maximum).any()):
        raise ValueError("Edge offsets and widths must be representable as float32.")
    if not bool(widths.any()):
        return TiltedFocalSpotFit(0.0, 90.0, 0.0)
    distance = float(source_to_edge_mm)
    # Center and scale the signed positions before recovering the slope in
    # normalized field coordinates and the on-axis intercept.
    centered = offsets - offsets.mean()
    sampled_span = centered.abs().amax()
    relative = centered / sampled_span
    slope = torch.dot(relative, widths - widths.mean()) / torch.dot(relative, relative)
    slope = slope * (distance / sampled_span)
    center_width = widths.mean() - slope * (offsets.mean() / distance)
    predicted = center_width + slope * (offsets / distance)
    if not bool(torch.isfinite(center_width) & (center_width > 0) & (predicted >= 0).all()):
        raise ValueError("Use widths from the same side of the anode's edge-on direction as the central ray.")
    rmse = (widths - predicted).square().mean().sqrt()
    center_width, slope, rmse = torch.stack((center_width, slope, rmse)).tolist()
    length = math.hypot(center_width, slope)
    finite_real("Fitted focal spot length", length)
    angle = math.copysign(math.degrees(math.atan2(center_width, abs(slope))), slope)
    return TiltedFocalSpotFit(length, angle, rmse)


@torch.no_grad()
def fit_rectangular_focal_spot_mtf(
    frequency_per_mm,
    system_mtf,
    detector_mtf,
    *,
    magnification: float,
    max_width_mm: float,
    device: torch.device | str | None = None,
) -> RectangularFocalSpotFit:
    """Fit a uniform source width to a measured transverse MTF by least squares.

    Both MTF arrays are magnitudes on the same detector-plane frequency
    samples, in cycles/mm. Use a contact-edge measurement for the detector
    MTF and a magnified edge for the system MTF. The magnification is the
    source-to-detector distance divided by the source-to-edge distance.
    A uniform focal spot of width `w` yields detector-plane blur of width
    `w * (magnification - 1)`. The width bound should cover the expected
    physical extent. The fit describes the apparent profile in the direction
    of measurement at that edge location. The fit uses ``device`` or the
    input CUDA device when available in the measurements; host inputs default
    to CPU.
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
    device = _calibration_device(device, frequency_per_mm, system_mtf, detector_mtf)
    frequency = _measurement(frequency_per_mm, "Frequencies", device)
    system = _measurement(system_mtf, "System MTF", device)
    detector = _measurement(detector_mtf, "Detector MTF", device)
    if frequency.shape != system.shape or frequency.shape != detector.shape:
        raise ValueError("Frequency and MTF arrays must have matching shapes.")
    if frequency.numel() < 2:
        raise ValueError("At least two positive frequencies need a nonzero detector response.")
    informative = (frequency > 0) & (detector > 0)
    lowest = torch.where(informative, frequency, torch.inf).amin()
    highest = torch.where(informative, frequency, -torch.inf).amax()
    if not bool(lowest < highest):
        raise ValueError("At least two positive frequencies need a nonzero detector response.")
    optical_frequency = frequency * (magnification - 1)
    if not bool(torch.isfinite(optical_frequency * max_width_mm).all()):
        raise ValueError("Frequencies, width bound, and magnification must give a finite phase.")

    def objective(widths):
        predicted = torch.sinc(widths[..., None] * optical_frequency).abs() * detector
        return (predicted - system).square().mean(dim=-1)

    # The magnitude of the sinc oscillates. Search the width range before
    # refining the best interval and keep both physically possible endpoints.
    grid = torch.linspace(0, max_width_mm, 513, dtype=frequency.dtype, device=device)
    block_size = max(1, 1_048_576 // frequency.numel())
    objective_values = torch.cat([objective(block) for block in grid.split(block_size)])
    best = objective_values.argmin().reshape(1)
    low, middle, high = grid.gather(0, (best + best.new_tensor([-1, 0, 1])).clamp_(0, grid.numel() - 1)).unbind()
    ratio = (math.sqrt(5) - 1) / 2
    for _ in range(48):
        left = high - (high - low) * ratio
        right = low + (high - low) * ratio
        left_loss, right_loss = objective(torch.stack((left, right))).unbind()
        keep_left = left_loss < right_loss
        low = torch.where(keep_left, low, left)
        high = torch.where(keep_left, right, high)
    candidates = torch.stack((middle, (low + high) / 2))
    losses = objective(candidates)
    selected = losses.argmin().reshape(1)
    result = torch.cat((candidates.gather(0, selected), losses.gather(0, selected).sqrt()))
    return RectangularFocalSpotFit(*result.tolist())
