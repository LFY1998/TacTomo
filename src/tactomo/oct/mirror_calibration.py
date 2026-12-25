"""Estimate pixel-to-wavenumber and dispersion curves from mirror fringes."""

from __future__ import annotations

import math
from numbers import Integral, Real
from typing import Sequence

import torch

from ..core import ExecutionConfig, TensorType
from .geometry import OCTCalibration, _samples, _spectral_vector
from .spectral_domain import _dense_tensor


def _analytic_rows(fringe):
    count = fringe.shape[-1]
    multiplier = fringe.new_zeros(count)
    multiplier[0] = 1.0
    multiplier[1:(count + 1) // 2] = 2.0
    if count % 2 == 0:
        multiplier[count // 2] = 1.0
    return torch.fft.ifft(torch.fft.fft(fringe) * multiplier)


def _unwrapped_phase(analytic):
    phase = analytic.angle()
    delta = phase.diff()
    wrapped = (delta + math.pi).remainder(math.tau) - math.pi
    wrapped = torch.where((wrapped == -math.pi) & (delta > 0), math.pi, wrapped)
    correction = torch.where(delta.abs() < math.pi, 0.0, wrapped - delta).cumsum(-1)
    return torch.cat((phase[:, :1], phase[:, 1:] + correction), dim=-1)


def _degree(name, value, minimum):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}.")
    return int(value)


def _weighted_curve(coordinate, values, area, weights, degree):
    columns = [torch.ones_like(coordinate), coordinate]
    for _ in range(2, degree + 1):
        columns.append(2 * coordinate * columns[-1] - columns[-2])
    basis = torch.stack(columns, dim=-1)
    design = basis[area] * weights[:, None]
    coefficients = torch.linalg.pinv(design) @ (values[area] * weights)
    return basis @ coefficients


def _calibration_vector(name, values, count, data):
    if not isinstance(values, torch.Tensor):
        return data.new_tensor(_spectral_vector(name, values, count))
    if (
        values.layout != torch.strided or values.is_nested or values.is_quantized
        or values.is_complex() or values.dtype == torch.bool or values.shape != (count,)
    ):
        raise ValueError(f"{name} must contain one finite real value per wavenumber.")
    return values.detach().to(data)


@torch.no_grad()
def fit_mirror_calibration(
    interferograms: TensorType,
    *,
    wavenumber_bounds: Sequence[float],
    background: float | Sequence[float] = 0.0,
    mirror_sides: Sequence[int] | None = None,
    refractive_index: float = 1.0,
    wavenumber_degree: int = 5,
    dispersion_degree: int = 4,
    edge_fraction: float = 0.08,
    device: torch.device | str | None = None,
) -> OCTCalibration:
    """Fit fixed optical calibration from two or more isolated mirror delays.

    Supply a real matrix of spectra (mirror positions, pixels) and the
    physical k anchors (first pixel, last pixel) in rad/mm. Mirror sides
    specify the signs of the physical delays, defaulting to positive. The
    carrier must stay resolved on that side across the illuminated band.

    Phase variation across mirrors identifies the pixel-to-k shape. The
    common residual identifies nonlinear dispersion up to affine phase in k.
    The fit excludes weakly illuminated pixels and ``edge_fraction`` at each
    edge of the detector. Returned arrays retain the original pixel order.

    Fitting runs on the interferogram's device by default, on CPU for NumPy
    input. Pass ``device`` to choose another compute device. The returned
    calibration remains immutable, device-independent geometry metadata.
    """
    bounds = _samples("wavenumber_bounds", wavenumber_bounds, allow_descending=True)
    if len(bounds) != 2:
        raise ValueError("wavenumber_bounds must contain the first and last pixel wavenumbers.")
    wave_order = _degree("wavenumber_degree", wavenumber_degree, 1)
    dispersion_order = _degree("dispersion_degree", dispersion_degree, 2)
    if isinstance(edge_fraction, bool) or not isinstance(edge_fraction, Real) or not 0 <= edge_fraction < 0.5:
        raise ValueError("edge_fraction must lie in [0, 0.5).")
    data = _dense_tensor(interferograms, "Mirror interferograms")
    if data.is_complex() or data.ndim != 2 or min(data.shape) < 2:
        raise ValueError("Use a real (mirror positions, pixels) array with at least two of each.")
    compute = ExecutionConfig(device=data.device if device is None else device).resolve_device()
    data = data.detach().to(device=compute, dtype=torch.float64)
    traces, count = data.shape
    baseline = _calibration_vector("background", background, count, data)
    sides = data.new_ones(traces) if mirror_sides is None else _calibration_vector("mirror_sides", mirror_sides, traces, data)
    if not bool((sides.abs() == 1).all()):
        raise ValueError("mirror_sides must give +1 or -1 for each trace.")
    fringe = data - baseline
    if not bool(torch.isfinite(fringe).all()):
        raise ValueError("Mirror interferograms must have finite background-subtracted samples.")
    amplitude_scale = fringe.abs().amax(dim=-1, keepdim=True)
    if bool((amplitude_scale == 0).any()):
        raise ValueError("Each calibration fringe must contain a mirror signal.")
    analytic = _analytic_rows(fringe / amplitude_scale)
    amplitude = analytic.abs()
    envelope = amplitude.kthvalue((traces + 1) // 2, dim=0).values
    if traces % 2 == 0:
        envelope = torch.lerp(envelope, amplitude.kthvalue(traces // 2 + 1, dim=0).values, 0.5)
    margin = math.ceil(edge_fraction * count)
    area = torch.arange(count, device=compute)
    use = (area >= margin) & (area < count - margin) & (envelope > 0.05 * envelope.max())
    if int(use.sum()) <= max(wave_order, dispersion_order):
        raise ValueError("The illumination and edge trim leave too few calibrated pixels for the requested degrees.")

    phase = _unwrapped_phase(analytic)
    orientation = math.copysign(1.0, bounds[-1] - bounds[0])
    phase *= (orientation * sides)[:, None]
    anchor = torch.where(use, envelope, 0.0).argmax().expand(traces, 1)
    phase -= phase.gather(-1, anchor)
    weights = envelope[use] / envelope[use].max()
    centered = phase - phase.mean(dim=0)
    weighted_phase = centered[:, use] * weights
    mode, singular, _ = torch.linalg.svd(weighted_phase, full_matrices=False)
    if singular[0] <= 1e-8 * math.sqrt(weighted_phase.numel()):
        raise ValueError("Mirror fringes must contain distinct optical delays to determine the k mapping.")
    pixels = torch.linspace(-1, 1, count, dtype=data.dtype, device=compute)
    mapped = _weighted_curve(pixels, mode[:, 0] @ centered, use, weights, wave_order)
    span = mapped[-1] - mapped[0]
    if not bool(torch.isfinite(span) & (span != 0)):
        raise ValueError("The mirror data do not determine a nonzero wavenumber interval.")
    relative = (mapped - mapped[0]) / span
    wave = bounds[0] + (bounds[-1] - bounds[0]) * relative
    wave[0], wave[-1] = bounds
    if not bool((orientation * wave.diff() > 0).all()):
        raise ValueError("The fitted wavenumber map is not strictly monotonic. Check mirror delays or fitting support.")

    # The unknown absolute mirror depths and phase offsets leave an affine
    # gauge in k. Strip that gauge before and after smoothing the common phase.
    coordinate = 2 * relative - 1
    average = phase.mean(dim=0)
    nonlinear = average - _weighted_curve(coordinate, average, use, weights, 1)
    dispersion = _weighted_curve(coordinate, nonlinear, use, weights, dispersion_order)
    dispersion -= _weighted_curve(coordinate, dispersion, use, weights, 1)
    return OCTCalibration(wave, background=baseline, dispersion_phase_rad=dispersion, refractive_index=refractive_index)
