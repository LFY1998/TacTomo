"""Calibrate fan-angle filter paths from measured spectral transmission."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral

import torch

from tactomo.core import TensorType

from .calibration import _nonnegative_table
from .source_filter import BowtieFilter, _sample_vector


@dataclass(frozen=True)
class BowtieProfileFit:
    """Material filter layers and diagnostics in the calibration angle order."""

    filters: tuple[BowtieFilter, ...]
    predicted_transmissions: torch.Tensor
    transmission_rmse: float
    maximum_open_beam_condition_number: float


def _negative_log_transmission(paths, attenuation, log_weights):
    detected = -(paths @ attenuation).unsqueeze(-2) + log_weights
    return -torch.logsumexp(detected, dim=-1), detected


def _fit_paths(target, attenuation, log_weights, iterations):
    paths = target.new_zeros((target.shape[0], attenuation.shape[0]))
    for _ in range(iterations):
        predicted, detected = _negative_log_transmission(paths, attenuation, log_weights)
        jacobian = (detected + predicted.unsqueeze(-1)).exp() @ attenuation.T
        residual = target - predicted
        gradient = (jacobian.mT @ residual.unsqueeze(-1)).squeeze(-1)
        free = (paths > 0) | (gradient > 0)
        active_jacobian = jacobian * free.unsqueeze(-2)
        # Solve the small calibration system without squaring its condition
        # number. The masked Jacobian can contain all-zero bound columns.
        update = (torch.linalg.pinv(active_jacobian) @ residual.unsqueeze(-1)).squeeze(-1)
        largest_curvature = jacobian.square().sum(dim=(-2, -1)).clamp_min(torch.finfo(target.dtype).tiny)
        descent = gradient / largest_curvature[:, None]
        best, best_score = paths, residual.square().sum(-1)
        # A projected gradient step can still improve a ray when the full
        # Gauss–Newton step points outside the feasible material set.
        for direction in (update, descent):
            for fraction in (1.0, 0.5, 0.25, 0.125, 0.0625):
                candidate = (paths + fraction * direction).clamp_min(0)
                prediction, _ = _negative_log_transmission(candidate, attenuation, log_weights)
                score = (target - prediction).square().sum(-1)
                improved = score < best_score
                best = torch.where(improved[:, None], candidate, best)
                best_score = torch.where(improved, score, best_score)
        paths = best
    return paths


@torch.no_grad()
def fit_bowtie_profiles(
    fan_angles_deg: Sequence[float] | TensorType,
    transmissions: TensorType,
    attenuation_mm_inv: TensorType,
    spectral_weights: TensorType,
    *,
    axial_path_scaling: bool = True,
    iterations: int = 24,
) -> BowtieProfileFit:
    """Fit nonnegative equivalent filter paths by minimizing log-transmission error.

    `transmissions` has shape `(A, S)` for A sorted signed fan angles and
    S independent spectral readouts. Each measurement is the dark-corrected
    ratio with and without the filter at the same angle. `spectral_weights`
    describes the unfiltered measurement as one weight per energy, including
    detector response. Its shape is `(S, E)` or `(A, S, E)` for an angular
    spectrum. Each material has one row in `attenuation_mm_inv` `(M, E)`.
    The returned layers can be passed directly to `XRaySpectrum.filters`.
    """
    if isinstance(iterations, bool) or not isinstance(iterations, Integral) or iterations < 1:
        raise ValueError("iterations must be a positive integer.")
    measured = _nonnegative_table(transmissions, "transmissions", 2)
    if (measured <= 0).any():
        raise ValueError("Filter transmissions must be positive after dark correction.")
    device = measured.device
    attenuation = _nonnegative_table(attenuation_mm_inv, "attenuation_mm_inv", 2, device=device)
    weights = _nonnegative_table(spectral_weights, "spectral_weights", device=device)
    angles = _sample_vector("fan_angles_deg", fan_angles_deg)
    if len(angles) != measured.shape[0]:
        raise ValueError("Provide one measurement row per fan angle.")
    expected = (measured.shape[1], attenuation.shape[1])
    if weights.shape == expected:
        weights = weights.expand(measured.shape[0], *expected)
    elif weights.shape != (measured.shape[0], *expected):
        raise ValueError("Spectral weights must have shape (S, E) or (A, S, E).")
    total = weights.sum(-1, keepdim=True)
    if not (torch.isfinite(total) & (total > 0)).all():
        raise ValueError("Each unfiltered spectral readout must have a finite, positive sum.")
    weights = weights / total

    with torch.autocast(device_type=device.type, enabled=False):
        at_air = weights @ attenuation.T
        n_materials = attenuation.shape[0]
        if at_air.shape[-2] < n_materials:
            raise ValueError("The spectral readouts must distinguish all filter materials at every angle.")
        singular_values = torch.linalg.svdvals(at_air)
        tolerance = torch.finfo(at_air.dtype).eps * max(at_air.shape[-2:]) * singular_values[:, 0]
        if (singular_values[:, -1] <= tolerance).any():
            raise ValueError("The spectral readouts must distinguish all filter materials at every angle.")
        condition = float((singular_values[:, 0] / singular_values[:, -1]).max())
        scale = attenuation.amax(dim=-1)
        log_weights = weights.log()
        scaled = attenuation / scale[:, None]
        paths = _fit_paths(-measured.log(), scaled, log_weights, iterations) / scale
        predicted, _ = _negative_log_transmission(paths, attenuation, log_weights)
        predicted = (-predicted).exp()
        rmse = float((predicted - measured).square().mean().sqrt())
    filters = tuple(
        BowtieFilter(angles, lengths, coefficients, axial_path_scaling=axial_path_scaling)
        for lengths, coefficients in zip(paths.T.tolist(), attenuation.tolist())
    )
    return BowtieProfileFit(filters, predicted, rmse, condition)
