"""Fit the effective spectral response of a calibrated transmission system."""

from __future__ import annotations

import math
from numbers import Integral, Real

import torch

from tactomo.core import TensorType
from tactomo.core.tensors import as_tensor


def _nonnegative_table(data, name, ndim=None, *, device=None):
    table = as_tensor(data)
    if table.is_complex() or table.layout != torch.strided or table.is_nested or table.is_quantized:
        raise TypeError(f"{name} must be a dense, real array.")
    if not table.numel() or (ndim is not None and table.ndim != ndim):
        raise ValueError(f"{name} must be nonempty and match its documented layout.")
    table = table.to(dtype=torch.float64, device=device)
    if not bool((torch.isfinite(table) & (table >= 0)).all()):
        raise ValueError(f"{name} must be finite and nonnegative.")
    return table


def _project_simplex(values):
    """Euclidean projection onto nonnegative rows summing to one."""
    ordered = values.sort(dim=-1, descending=True).values
    indices = torch.arange(1, values.shape[-1] + 1, device=values.device, dtype=values.dtype)
    offsets = (ordered.cumsum(dim=-1) - 1) / indices
    count = (ordered > offsets).sum(dim=-1, keepdim=True).clamp_min(1)
    return (values - offsets.gather(-1, count - 1)).clamp_min(0)


@torch.no_grad()
def fit_spectral_response(
    path_lengths_mm: TensorType,
    attenuation_mm_inv: TensorType,
    transmissions: TensorType,
    *,
    candidate_spectra: TensorType | None = None,
    sample_weights: TensorType | None = None,
    regularization: float = 0.0,
    iterations: int = 1000,
) -> torch.Tensor:
    """Estimate normalized detected energy weights from transmission standards.

    Path lengths have shape (N,M), attenuation has shape (M,E), and
    transmissions have shape (N,...) after open-beam and dark normalization.
    Any remaining axes label independent exposures, channels, or pixels.
    The result has shape (...,E), is float64, and stays on the path device.

    When supplied, rows of candidate_spectra (P,E) are normalized to unit
    weight and mixed to fit the data. Otherwise, each energy is a candidate.
    Sample weights (N,) are relative inverse variances shared over channels.
    The objective is mean weighted squared error in transmission, plus
    regularization times squared distance from the uniform mixture.
    """
    if isinstance(iterations, bool) or not isinstance(iterations, Integral) or iterations < 1:
        raise ValueError("iterations must be a positive integer.")
    if (
        isinstance(regularization, bool) or not isinstance(regularization, Real)
        or not math.isfinite(regularization) or regularization < 0
    ):
        raise ValueError("regularization must be finite and nonnegative.")

    paths = _nonnegative_table(path_lengths_mm, "path_lengths_mm", 2)
    device = paths.device
    attenuation = _nonnegative_table(attenuation_mm_inv, "attenuation_mm_inv", 2, device=device)
    measured = _nonnegative_table(transmissions, "transmissions", device=device)
    if measured.ndim < 1 or paths.shape[0] != measured.shape[0] or paths.shape[1] != attenuation.shape[0]:
        raise ValueError("Path, material, and transmission dimensions must agree.")

    with torch.autocast(device_type=device.type, enabled=False):
        basis = torch.exp(-(paths @ attenuation))
        candidates = None
        if candidate_spectra is not None:
            candidates = _nonnegative_table(candidate_spectra, "candidate_spectra", 2, device=device)
            total = candidates.sum(-1, keepdim=True)
            if candidates.shape[-1] != attenuation.shape[-1] or not bool((torch.isfinite(total) & (total > 0)).all()):
                raise ValueError("Every candidate needs one weight per energy and a finite, positive sum.")
            candidates = candidates / total
            basis = basis @ candidates.T

        # On the simplex, subtracting the same offset from every column
        # shifts the prediction by that offset without changing the residual.
        offset = basis.mean(dim=-1, keepdim=True)
        design = basis - offset
        targets = measured.reshape(paths.shape[0], -1) - offset
        if sample_weights is None:
            scale = 1 / math.sqrt(paths.shape[0])
        else:
            weights = _nonnegative_table(sample_weights, "sample_weights", 1, device=device)
            if weights.shape[0] != paths.shape[0] or not bool((weights > 0).any()):
                raise ValueError("Use one weight per standard and at least one positive weight.")
            weights = weights / weights.max()
            scale = (weights / weights.sum()).sqrt()[:, None]
        design = design * scale
        targets = targets * scale
        gram = design.T @ design
        rhs = (targets.T @ design).contiguous()
        uniform = torch.full_like(rhs, 1 / rhs.shape[-1])
        lipschitz = float(torch.linalg.eigvalsh(gram)[-1]) + regularization
        weights = uniform
        if lipschitz > 0:
            extrapolated = uniform
            acceleration = 1.0
            for _ in range(iterations):
                gradient = extrapolated @ gram - rhs + regularization * (extrapolated - uniform)
                update = _project_simplex(extrapolated - gradient / lipschitz)
                next_acceleration = (1 + math.sqrt(1 + 4 * acceleration**2)) / 2
                extrapolated = update + ((acceleration - 1) / next_acceleration) * (update - weights)
                weights, acceleration = update, next_acceleration
        if candidates is not None:
            weights = weights @ candidates
    return weights.reshape(*measured.shape[1:], attenuation.shape[-1])
