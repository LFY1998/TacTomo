"""Estimate pixel-to-wavenumber and dispersion curves from mirror fringes."""

from __future__ import annotations

import math
from numbers import Integral, Real
from typing import Sequence

import numpy as np
import torch

from ..core import TensorType
from .geometry import OCTCalibration, _samples, _spectral_vector
from .spectral_domain import _dense_tensor


def _analytic_rows(fringe):
    count = fringe.shape[-1]
    multiplier = np.zeros(count)
    multiplier[0] = 1.0
    multiplier[1:(count + 1) // 2] = 2.0
    if count % 2 == 0:
        multiplier[count // 2] = 1.0
    return np.fft.ifft(np.fft.fft(fringe, axis=-1) * multiplier, axis=-1)


def _degree(name, value, minimum):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}.")
    return int(value)


def _weighted_curve(coordinate, values, area, weights, degree):
    basis = np.polynomial.chebyshev.chebvander(coordinate, degree)
    coefficients = np.linalg.lstsq(basis[area] * weights[:, None], values[area] * weights, rcond=None)[0]
    return basis @ coefficients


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
    traces, count = data.shape
    baseline = _spectral_vector("background", background, count)
    sides = np.ones(traces) if mirror_sides is None else np.asarray(_spectral_vector("mirror_sides", mirror_sides, traces))
    if not np.all(np.abs(sides) == 1):
        raise ValueError("mirror_sides must give +1 or -1 for each trace.")
    fringe = data.detach().to(device="cpu", dtype=torch.float64).resolve_neg().numpy() - baseline
    if not np.isfinite(fringe).all():
        raise ValueError("Mirror interferograms must have finite background-subtracted samples.")
    amplitude_scale = np.max(np.abs(fringe), axis=-1, keepdims=True)
    if (amplitude_scale == 0).any():
        raise ValueError("Each calibration fringe must contain a mirror signal.")
    analytic = _analytic_rows(fringe / amplitude_scale)
    envelope = np.median(np.abs(analytic), axis=0)
    margin = math.ceil(edge_fraction * count)
    area = np.arange(count)
    use = (area >= margin) & (area < count - margin) & (envelope > 0.05 * envelope.max())
    if int(use.sum()) <= max(wave_order, dispersion_order):
        raise ValueError("The illumination and edge trim leave too few calibrated pixels for the requested degrees.")

    phase = np.unwrap(np.angle(analytic), axis=-1)
    orientation = math.copysign(1.0, bounds[-1] - bounds[0])
    phase *= (orientation * sides)[:, None]
    anchor_pixel = int(np.argmax(np.where(use, envelope, 0)))
    phase -= phase[:, anchor_pixel, None]
    weights = envelope[use] / envelope[use].max()
    centered = phase - phase.mean(axis=0)
    mode, singular, _ = np.linalg.svd(centered[:, use] * weights, full_matrices=False)
    if singular[0] <= 1e-8 * math.sqrt(centered[:, use].size):
        raise ValueError("Mirror fringes must contain distinct optical delays to determine the k mapping.")
    pixels = np.linspace(-1, 1, count)
    mapped = _weighted_curve(pixels, mode[:, 0] @ centered, use, weights, wave_order)
    span = mapped[-1] - mapped[0]
    if span == 0 or not np.isfinite(span):
        raise ValueError("The mirror data do not determine a nonzero wavenumber interval.")
    relative = (mapped - mapped[0]) / span
    wave = bounds[0] + (bounds[-1] - bounds[0]) * relative
    wave[[0, -1]] = bounds
    if not np.all(orientation * np.diff(wave) > 0):
        raise ValueError("The fitted wavenumber map is not strictly monotonic. Check mirror delays or fitting support.")

    # The unknown absolute mirror depths and phase offsets leave an affine
    # gauge in k. Strip that gauge before and after smoothing the common phase.
    coordinate = 2 * relative - 1
    average = phase.mean(axis=0)
    nonlinear = average - _weighted_curve(coordinate, average, use, weights, 1)
    dispersion = _weighted_curve(coordinate, nonlinear, use, weights, dispersion_order)
    dispersion -= _weighted_curve(coordinate, dispersion, use, weights, 1)
    return OCTCalibration(wave, background=baseline, dispersion_phase_rad=dispersion, refractive_index=refractive_index)
