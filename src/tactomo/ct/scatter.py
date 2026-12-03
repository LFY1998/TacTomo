"""Stationary detector scatter kernel for spectral CT."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real

import torch
from torch import nn
from torch.nn.functional import conv1d


@dataclass(frozen=True)
class GaussianScatter:
    """Blur an energy-preserving fraction of removed primary photons on the panel.

    The amplitude and detector-plane standard deviation are calibration
    parameters. Detector samples outside the panel are treated as zero.
    """

    fraction: float
    sigma_mm: float

    def __post_init__(self) -> None:
        if (
            isinstance(self.fraction, bool) or not isinstance(self.fraction, Real)
            or not 0 <= self.fraction <= 1
        ):
            raise ValueError("Scatter fraction must be in [0, 1].")
        if (
            isinstance(self.sigma_mm, bool) or not isinstance(self.sigma_mm, Real)
            or not math.isfinite(self.sigma_mm) or self.sigma_mm <= 0
        ):
            raise ValueError("Scatter sigma_mm must be positive and finite.")


def _gaussian(size: int, pitch: float, sigma: float) -> torch.Tensor:
    samples = sigma / pitch
    if size == 1 or samples < 0.025:
        return torch.ones(1, 1, 1)
    radius = math.ceil(min(4 * samples, size - 1))
    locations = torch.arange(-radius, radius + 1, dtype=torch.float64)
    kernel = torch.exp(-0.5 * (locations / samples).square())
    return (kernel / kernel.sum()).to(torch.float32).reshape(1, 1, -1)


class _ScatterBlur(nn.Module):
    def __init__(self, model, detector_shape, pitch_mm):
        super().__init__()
        self.fraction = float(model.fraction)
        self.register_buffer("u_kernel", _gaussian(detector_shape[0], pitch_mm[0], model.sigma_mm))
        v_kernel = _gaussian(detector_shape[1], pitch_mm[1], model.sigma_mm) if len(detector_shape) == 2 else None
        self.register_buffer("v_kernel", v_kernel)

    def forward(self, transmission: torch.Tensor, incident: torch.Tensor | None = None) -> torch.Tensor:
        """Blur fractional loss or absolute photons for an incident `(U[, V], S, E)` field."""
        if incident is None and (not transmission.numel() or self.fraction == 0):
            return torch.zeros_like(transmission)
        scattered = (1 - transmission).clamp_min(0)
        if incident is not None:
            if (
                incident.ndim < 2 or incident.shape[:-2] != transmission.shape[2:-1]
                or incident.shape[-1] != transmission.shape[-1]
            ):
                raise ValueError("Gaussian scatter requires an incident field with shape (U[, V], S, E).")
            scattered = scattered.unsqueeze(-2) * incident
            if not scattered.numel() or self.fraction == 0:
                return scattered * self.fraction
        for axis, kernel in enumerate((self.u_kernel, self.v_kernel), start=2):
            if kernel is None or kernel.numel() == 1:
                continue
            rows = scattered.movedim(axis, -1)
            filtered = conv1d(
                rows.reshape(-1, 1, rows.shape[-1]), kernel.to(rows.dtype), padding=kernel.numel() // 2,
            )
            scattered = filtered.reshape(rows.shape).movedim(-1, axis)
        return scattered * self.fraction
