"""Analytic integration of Gaussian timing bins over PET ray segments."""

import math

import torch

from .tof import _MM_PER_PS


_SQRT_TWO = 2**0.5
_SQRT_TWO_PI = (2 * math.pi)**0.5
_CANDIDATE_BATCH = 262144


def spatial_timing(config, n_lors, *, device):
    scale = _MM_PER_PS / 2
    offsets = config.timing_offset_ps
    if isinstance(offsets, tuple) and len(offsets) != n_lors:
        raise ValueError("timing_offset_ps must contain one offset per detector pair.")
    edges = torch.tensor(config.bin_edges_ps, dtype=torch.float64, device=device) * scale
    if not bool((torch.diff(edges) > 0).all()):
        raise ValueError("TOF bin edges are too close to distinguish on the spatial timing axis.")
    bias = (torch.tensor(offsets, dtype=torch.float64, device=device) * scale).expand(n_lors)
    return edges, config.coincidence_fwhm_ps * (scale / math.sqrt(8 * math.log(2))), bias


def _density(z):
    return torch.exp(-0.5 * z.square()) / _SQRT_TWO_PI


def _tail_integral(z):
    z = z.abs().clamp_max(40)
    return _density(z) - 0.5 * z * torch.special.erfc(z / _SQRT_TWO)


def _cdf_interval(low, high):
    # Reflect positive intervals to evaluate both tails away from a CDF of 1.
    mirror = low >= 0
    left = torch.where(mirror, -high, low)
    right = torch.where(mirror, -low, high)
    return 0.5 * (torch.special.erfc(-right / _SQRT_TWO) - torch.special.erfc(-left / _SQRT_TWO))


def _bin_fraction(center, length, left, right, sigma):
    low, high = left - center, right - center
    half = length * 0.5
    gate_width = right - left
    small_segment = length / sigma < 1e-4
    narrow_gate = gate_width / sigma < 1e-4

    def correction(edge):
        return _tail_integral((edge + half) / sigma) - _tail_integral((edge - half) / sigma)

    # H(z) = max(z, 0) + phi(|z|) - |z| Phi(-|z|) integrates Phi(z).
    # Use the exact box overlap for the ramp part so even two remote bins
    # can differ by their small but nonzero Gaussian tails.
    overlap = (torch.minimum(high, half) - torch.maximum(low, -half)).clamp_min(0)
    integrated = (overlap + sigma * (correction(high) - correction(low))) / length

    # For nearly coincident limits, the midpoint expansions retain the
    # tiny interval width lost in subtraction of two antiderivatives.
    if small_segment.any():
        integrated[small_segment] = _cdf_interval(low[small_segment] / sigma, high[small_segment] / sigma)
    if narrow_gate.any():
        middle = (low[narrow_gate] * 0.5 + high[narrow_gate] * 0.5) / sigma
        normalized_half = half[narrow_gate] / sigma
        width = gate_width[narrow_gate]
        small_bin = (width / length[narrow_gate]) * _cdf_interval(middle - normalized_half, middle + normalized_half)
        both_small = (width / sigma) * _density(middle)
        integrated[narrow_gate] = torch.where(small_segment[narrow_gate], both_small, small_bin)
    return integrated.clamp(0, 1)


def timed_segments(center, length, edges, sigma):
    """Yield bounded batches of segment indices, timing bins and their mass fractions."""
    bins = len(edges) - 1
    # Beyond 20 sigma the integrated tail cannot survive float32 storage
    # even when multiplied by the largest representable count weight.
    reach = 20 * sigma
    starts = (torch.searchsorted(edges, center - length / 2 - reach, right=True) - 1).clamp_(0, bins)
    stops = torch.searchsorted(edges, center + length / 2 + reach).clamp_(0, bins)
    widths = stops - starts
    entries = torch.cumsum(widths, dim=0)
    total = int(entries[-1])
    for first in range(0, total, _CANDIDATE_BATCH):
        linear = torch.arange(first, min(first + _CANDIDATE_BATCH, total), device=center.device)
        segment = torch.searchsorted(entries, linear, right=True)
        timed_bin = stops[segment] + linear - entries[segment]
        mass = _bin_fraction(center[segment], length[segment], edges[timed_bin], edges[timed_bin + 1], sigma)
        yield segment, timed_bin, mass
