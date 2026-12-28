"""Conjugate gradients with image-sized state for fixed normal equations."""

from __future__ import annotations

import torch

from ..core._cgls import CGLSInfo, _energy, _expand, _peak, _safe_ratio


@torch.no_grad()
def normal_cg(normal, rhs, penalty, rank, steps, tolerance, *, strict):
    """Solve (A* W A + penalty I)x = rhs independently over leading axes.

    Strict mode checks a fresh residual in both primal and implicit solves.
    It never silently differentiates an unconverged fixed-iteration result.
    """
    shape = rhs.shape[:rank]
    updates = rhs.real.new_zeros(shape, dtype=torch.int64)
    if not rhs.numel():
        return rhs.clone(), CGLSInfo(updates, updates == 0, rhs.real.new_zeros(shape))
    with torch.autocast(rhs.device.type, enabled=False):
        precision = torch.finfo(rhs.real.dtype)
        threshold = min(1., max(float(tolerance), 8 * precision.eps))
        scale = _expand(_peak(rhs, rank).clamp_min(precision.tiny), rhs.ndim)
        b = rhs / scale
        estimate = torch.zeros_like(b)
        direction = residual = b
        energy = initial = _energy(b, rank)
        # Leave room for differences between recursive and true residuals.
        target = initial * (threshold * (0.25 if strict else 1.)) ** 2
        valid = torch.isfinite(initial)
        for i in range(steps):
            product = normal(direction) + penalty * direction
            curvature = (direction.conj() * product).real.sum(tuple(range(rank, b.ndim)))
            valid = valid & torch.isfinite(curvature)
            active = valid & (energy > target) & (curvature > 0)
            updates = updates + active
            alpha = _expand(_safe_ratio(energy, curvature, active), b.ndim)
            estimate.addcmul_(direction, alpha)
            residual = residual - alpha * product
            energy_next = _energy(residual, rank)
            valid = valid & torch.isfinite(energy_next)
            continuing = active & (energy_next > target)
            if (not rhs.is_cuda or i == 0 or (i + 1) % 8 == 0) and not bool(continuing.any()):
                break
            beta = _expand(_safe_ratio(energy_next, energy, continuing), b.ndim)
            direction = torch.where(_expand(continuing, b.ndim), residual + beta * direction, 0)
            energy = energy_next
        result = estimate * scale
        # Verify in image space. Do not reopen the measurement file.
        error = b - (normal(estimate) + penalty * estimate)
        relative = _safe_ratio(_energy(error, rank), initial, initial > 0).sqrt()
        if not bool(valid.all() & torch.isfinite(relative).all() & torch.isfinite(result).all()):
            raise RuntimeError("Nonfinite normal equations. Check data, weights and operator scaling.")
        converged = relative <= threshold
        if strict and not bool(converged.all()):
            raise RuntimeError(
                f"Implicit solve failed the residual check ({float(relative.max()):.3g} > {threshold:.3g}). "
                "Increase max_iterations or regularization, or check the tolerance and conditioning."
            )
        return result, CGLSInfo(updates, converged, relative)


def streamed_terms(system, measurements, weights):
    batch = system.measurement_spec.validate_shape(measurements, name="Measurements")
    dtype = system.compute_dtype(measurements.dtype)
    shape = system.image_spec.full_shape(batch)
    prototype = torch.empty((), device=system.device, dtype=dtype).expand(shape)
    return system._least_squares_terms(prototype, measurements, weights)
