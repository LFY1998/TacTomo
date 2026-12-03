"""Calibrate conditional photon-counting pulse heights from measured spectra."""

from __future__ import annotations

import torch

from tactomo.core import TensorType
from tactomo.core.tensors import as_tensor

from .calibration import _nonnegative_table


def _positive_axis(data, name, device):
    axis = as_tensor(data)
    if axis.dtype == torch.bool or axis.is_meta:
        raise ValueError(f"{name} must be a positive, strictly increasing energy vector.")
    axis = _nonnegative_table(axis, name, 1, device=device).contiguous()
    if axis[0] <= 0 or (axis.diff() <= 0).any():
        raise ValueError(f"{name} must be positive and strictly increasing.")
    return axis


def _quantile_coupling(heights, left_cdf, right_cdf):
    knots = torch.cat((left_cdf, right_cdf)).sort().values
    masses = knots.diff(prepend=knots.new_zeros(1))
    # On each (previous knot, knot] interval, take the quantile at its
    # right endpoint. This also handles ties and zero-count bins.
    left = heights[torch.searchsorted(left_cdf, knots)]
    right = heights[torch.searchsorted(right_cdf, knots)]
    return masses, left, right


def _deposit_quantiles(heights, masses, left, right, energy_fractions):
    positions = torch.lerp(left, right, energy_fractions[:, None])
    upper = torch.searchsorted(heights, positions).clamp_(1, heights.numel() - 1)
    lower = upper - 1
    low_height, high_height = heights[lower], heights[upper]
    share = ((positions - low_height) / (high_height - low_height)).clamp_(0, 1)
    probabilities = heights.new_zeros((len(energy_fractions), heights.numel()))
    probabilities.scatter_add_(1, lower, masses * (1 - share))
    probabilities.scatter_add_(1, upper, masses * share)
    return probabilities / probabilities.sum(dim=1, keepdim=True)


@torch.no_grad()
def interpolate_pulse_height_response(
    calibrated_energy_kev: TensorType,
    pulse_height_kev: TensorType,
    measured_histograms: TensorType,
    source_energy_kev: TensorType,
) -> torch.Tensor:
    """Interpolate measured single-pulse distributions in incident energy.

    `measured_histograms` has shape `(C, H)` for known monoenergetic incident
    energies `(C,)` and common pulse-height centers `(H,)`. Supply at least two
    low-rate spectra acquired with the same detector and hardware trigger.
    Counts are relative to recorded triggers on the given height axis. Model
    absorption and any unobserved triggers separately from this response.

    All three energy axes must be positive and strictly increasing. Requested
    `source_energy_kev` values must be within the calibrated range. The method
    moves equal-quantile pulse heights between adjacent measured spectra and
    deposits each probability linearly on the common height axis. It preserves
    the measured endpoint shapes and interpolates the mean pulse height.

    The `(E, H)` float64 Torch result stays on the histogram device. Each row
    sums to one and can be supplied to `PulsePileup.pulse_height_response`.
    """
    histograms = as_tensor(measured_histograms)
    if histograms.is_meta:
        raise ValueError("measured_histograms must contain measured values.")
    histograms = _nonnegative_table(histograms, "measured_histograms", 2)
    calibrated = _positive_axis(calibrated_energy_kev, "calibrated_energy_kev", histograms.device)
    heights = _positive_axis(pulse_height_kev, "pulse_height_kev", histograms.device)
    requested = _positive_axis(source_energy_kev, "source_energy_kev", histograms.device)
    if calibrated.numel() < 2 or histograms.shape != (calibrated.numel(), heights.numel()):
        raise ValueError("Provide measured_histograms with one row per calibrated energy, at least two rows, and H columns.")
    if requested[0] < calibrated[0] or requested[-1] > calibrated[-1]:
        raise ValueError("source_energy_kev must stay within the calibrated range.")
    peak = histograms.amax(dim=1, keepdim=True)
    if (peak <= 0).any():
        raise ValueError("Every measured histogram must contain positive mass.")
    if heights.numel() == 1:
        return histograms.new_ones((requested.numel(), 1))

    scaled = histograms / peak
    probabilities = scaled / scaled.sum(dim=1, keepdim=True)
    cumulative = scaled.cumsum(dim=1)
    cumulative = cumulative / cumulative[:, -1:]
    result = histograms.new_empty((requested.numel(), heights.numel()))
    # Find all anchors and between-anchor ranges with one device-to-host copy.
    left, right = torch.stack((
        torch.searchsorted(requested, calibrated), torch.searchsorted(requested, calibrated, right=True),
    )).tolist()
    rows_per_chunk = max(1, 131_072 // (2 * heights.numel()))
    for index, (start, stop) in enumerate(zip(left, right)):
        if start < stop:
            result[start] = probabilities[index]
        if index == len(left) - 1 or stop == left[index + 1]:
            continue
        last = left[index + 1]
        masses, lower, upper = _quantile_coupling(heights, cumulative[index], cumulative[index + 1])
        first_energy = calibrated[index]
        span = calibrated[index + 1] - first_energy
        for first in range(stop, last, rows_per_chunk):
            rows = slice(first, min(last, first + rows_per_chunk))
            blend = (requested[rows] - first_energy) / span
            result[rows] = _deposit_quantiles(heights, masses, lower, upper, blend)
    return result
