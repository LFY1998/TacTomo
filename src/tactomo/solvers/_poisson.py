"""Weighted count likelihood for nonnegative linear emission models."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from ..core import TensorType
from ..core._mlem import known_background, require_nonnegative


@dataclass(frozen=True)
class Poisson:
    """Weighted KL divergence of observed counts from A(x) + fixed background.

    Use with PDHG(nonnegative=True) on a real, positivity-preserving linear
    system. Zero weights exclude missing counts and their background values.
    """

    background: TensorType | float = 0.0
    weights: TensorType | None = None


def normalize_counts(fidelity, y, root, rank):
    """Use the active count mean as a per-sample intensity unit.

    KL, TV and L1 are homogeneous of degree one when image, background and
    observations change units together. Keep the scale in the training graph.
    """
    require_nonnegative(y, "Counts")
    mask = root > 0 if root is not None else None
    background = known_background(fidelity.background, y, mask)
    axes = tuple(range(rank, y.ndim))
    size = math.prod(y.shape[rank:]) if mask is None else mask.expand_as(y).sum(axes).clamp_min(1)
    scale = (y.sum(axes, dtype=torch.float64) / size).clamp_min(1).to(y.dtype)
    unit = scale.reshape(scale.shape + (1,) * len(axes))
    return y / unit, background / unit, scale


class PoissonDual:
    """Proximal step for the Poisson conjugate in normalized dual coordinates."""

    def __init__(self, y, root, norm, sigma):
        # The normalized data operator uses gain = sqrt(w) / norm. Divide
        # its dual by gain for the iteration, then restore it for A*.
        self.gain = norm.reciprocal() if root is None else root / norm
        self.safe_gain = torch.where(self.gain > 0, self.gain, 1)
        self.sigma = sigma
        # For zero counts use the exact clipping limit. Avoid differentiating
        # sqrt(0) or hypot(0, 0) in inactive branches of torch.where.
        self.positive = y > 0
        self.mass = sigma * y
        self.radius = 2 * math.sqrt(sigma) * torch.sqrt(torch.where(self.positive, y, 1))
        self.one = y.new_ones(())

    def __call__(self, dual, prediction):
        v = dual + self.sigma * (prediction / self.safe_gain)
        # Smaller quadratic root, rationalized to avoid subtracting large,
        # nearly equal numbers for v >> 1. hypot avoids squaring large v.
        distance = (v - 1).abs()
        denominator = 0.5 * distance + 0.5 * torch.hypot(distance, self.radius)
        # At zero counts retain the one-sided count derivative away from
        # the kink v=1. At the kink choose a finite zero derivative.
        denominator = torch.where(self.positive, denominator, distance)
        correction = torch.where(denominator > 0, self.mass, 0) / torch.where(denominator > 0, denominator, 1)
        new = torch.minimum(v, self.one) - correction
        return new, self.gain * new


@torch.no_grad()
def divergence(y, weighted_rate, root, scale, rank):
    """Return weighted D(y || rate) in the original count units."""
    rate = weighted_rate.double()
    if root is not None:
        rate = rate / torch.where(root > 0, root, 1)
    counts = y.double()
    positive = counts > 0
    log_ratio = torch.where(positive, counts, 1).log() - torch.where(positive, rate, 1).log()
    terms = (rate - counts + counts * log_ratio).clamp_min(0)
    if root is not None:
        terms = terms * root.double().square()
    return (terms.sum(tuple(range(rank, y.ndim))) * scale).to(y.dtype)
