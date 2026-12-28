"""Matrix-free weighted CGLS shared by modality adapters and tensor systems."""

from __future__ import annotations

from collections.abc import Callable
import math
from numbers import Integral, Real
from typing import NamedTuple

import torch

from .tensors import as_tensor
from .types import TensorType


class CGLSInfo(NamedTuple):
    """Per-image diagnostics with the independent axes of the acquisition.

    Iterations count active updates. Convergence uses the relative norm of
    the normal-equation residual tracked by the CGLS recurrence. An initially
    stationary image has zero relative residual and needs zero updates.
    """

    iterations: torch.Tensor
    converged: torch.Tensor
    relative_normal_residual: torch.Tensor


def check_options(max_iterations, tolerance, regularization, checkpoint_interval, return_info):
    for name, value in (("max_iterations", max_iterations), ("checkpoint_interval", checkpoint_interval)):
        if name == "checkpoint_interval" and value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    for name, value in (("tolerance", tolerance), ("regularization", regularization)):
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative.")
    if not isinstance(return_info, bool):
        raise TypeError("return_info must be a bool.")


def checked_operator(operator, name, shape):
    def apply(data):
        result = operator(data)
        if not isinstance(result, torch.Tensor) or result.layout != torch.strided or result.is_nested:
            raise TypeError(f"CGLS requires a dense Torch tensor from {name}.")
        if result.shape != shape or result.device != data.device or result.dtype != data.dtype:
            raise ValueError(
                f"{name} must return shape {tuple(shape)}, device {data.device}, dtype {data.dtype}. "
                f"Got {tuple(result.shape)}, {result.device}, {result.dtype}."
            )
        return result
    return apply


def align_weights(weights: TensorType, shape: tuple[int, ...]) -> torch.Tensor:
    """Check the user-visible axes before any adapter inserts internal axes."""
    weight = as_tensor(weights)
    if weight.layout != torch.strided or weight.is_nested or weight.is_complex() or weight.is_quantized:
        raise TypeError("weights must be a dense real array or Boolean mask.")
    try:
        torch.broadcast_to(weight, shape)
    except RuntimeError as exc:
        raise ValueError(f"weights must be broadcastable to the measurement shape {tuple(shape)}.") from exc
    # Keep singleton axes compact. Normalizing a shared mask should not
    # materialize a separate copy for each image in a batch.
    return weight.detach().reshape((1,) * (len(shape) - weight.ndim) + weight.shape)


def _expand(value, ndim):
    """Give a per-image scalar the trailing axes of an image or measurement."""
    return value.reshape(value.shape + (1,) * (ndim - value.ndim))


def _safe_ratio(numerator, denominator, active):
    return torch.where(active, numerator, 0) / torch.where(active, denominator, 1)


def _energy(value, batch_ndim, weight=None):
    # The data and the scene may have different ranks (e.g. BCKN and BCHW).
    squared = (value.conj() * value).real if value.is_complex() else value.square()
    if weight is not None:
        # Keep a contiguous weighted product for complex data. An in-place
        # operation on the strided real view changes the sum's reduction order.
        squared = weight * squared
    return squared.sum(dim=tuple(range(batch_ndim, squared.ndim)))


def _peak(data, batch_ndim):
    # A complex magnitude may overflow even when both components are finite.
    data = data.detach()
    if data.is_complex():
        data = torch.view_as_real(data.resolve_conj())
    return data.abs().amax(dim=tuple(range(batch_ndim, data.ndim)))


def check_measurements(valid):
    if not bool(valid):
        raise ValueError("Measurements with positive weights must be finite.")


def check_result(valid):
    if not bool(valid):
        raise RuntimeError("CGLS produced a nonfinite reconstruction. Check the scaling of weights and operator.")


def solve_cgls(
    forward: Callable[[torch.Tensor], torch.Tensor],
    adjoint: Callable[[torch.Tensor], torch.Tensor],
    measured: torch.Tensor,
    *,
    batch_ndim: int,
    image_shape: tuple[int, ...],
    weight: torch.Tensor | None,
    max_iterations: int,
    tolerance: float,
    regularization: float,
    checkpoint_interval: int | None,
    return_info: bool = False,
    replay_checks: list[torch.Tensor] | None = None,
) -> torch.Tensor | tuple[torch.Tensor, CGLSInfo]:
    """Solve a family of independent systems with zero initialization."""
    dtype = measured.real.dtype
    batch_shape = measured.shape[:batch_ndim]
    image_ndim = batch_ndim + len(image_shape)
    if weight is not None:
        # Normalize in double when the input coefficients need its range.
        high_precision = weight.dtype == torch.float64 or regularization > torch.finfo(dtype).max
        weight = weight.to(device=measured.device, dtype=torch.float64 if high_precision else dtype)
        if replay_checks is None and not bool((torch.isfinite(weight) & (weight >= 0)).all()):
            raise ValueError("weights must be finite and nonnegative.")
        measured = torch.where(weight > 0, measured, 0)
    if not measured.numel():
        empty = measured.new_empty((*batch_shape, *image_shape)) + measured.sum()
        if not return_info:
            return empty
        return empty, CGLSInfo(
            measured.new_zeros(batch_shape, dtype=torch.int64), measured.new_ones(batch_shape, dtype=torch.bool),
            measured.new_zeros(batch_shape, dtype=dtype),
        )

    # amax propagates NaN. Checking the per-image peak validates all active
    # measurements without building a full-size finiteness mask.
    data_scale = _peak(measured, batch_ndim)
    data_valid = torch.isfinite(data_scale).all()
    if replay_checks is None:
        check_measurements(data_valid)

    spatial_axes = tuple(range(batch_ndim, measured.ndim))
    penalty = regularization or None
    # Joint scaling preserves the relative strength of both terms, including
    # when an entire image has missing observations.
    if weight is not None:
        scale = weight.amax(dim=spatial_axes).clamp_min(regularization)
        scale = torch.where(scale > 0, scale, 1)
        weight = (weight / _expand(scale, measured.ndim)).to(dtype)
        if penalty is not None:
            penalty = (penalty / scale).to(dtype)
    elif regularization > 1:
        weight, penalty = 1 / regularization, 1.0

    # Iterates are homogeneous in the observations. Use a detached scale so
    # tiny, but representable, measurements survive the squared reductions.
    # A complex division by a subnormal real scale can overflow its reciprocal.
    data_scale = data_scale.clamp_min(torch.finfo(dtype).tiny)
    residual = measured / _expand(data_scale, measured.ndim)
    rhs = residual if weight is None else weight * residual
    direction = adjoint(rhs)

    # Initial curvature scales with the fourth power of operator gain. For
    # extreme units solve with B = A / gain, z = gain * x and lambda / gain².
    # Scale before applying A or A* to keep their backward passes in range.
    peak = _peak(direction, batch_ndim)
    lower = torch.finfo(dtype).tiny**0.125
    extreme = peak.isfinite() & (peak > 0) & ((peak < lower) | (peak > 1 / lower))
    # Graph replay cannot branch on device values. Check all three flags
    # together after replay and repeat extreme inputs with the balanced solver.
    needs_scaling = extreme.any()
    rebalance = replay_checks is None and bool(needs_scaling)
    if rebalance:
        gain = torch.where(extreme, peak, 1)
        if penalty is not None:
            if isinstance(penalty, torch.Tensor):
                gain = torch.maximum(gain, penalty.sqrt())
            else:
                gain = gain.clamp_min(penalty**0.5)
        image_gain = _expand(gain, image_ndim)
        measurement_gain = _expand(gain, measured.ndim)

        def project(value):
            return forward(value / image_gain)

        def backproject(value):
            return adjoint(value / measurement_gain)

        # With dominant regularization the right hand side can be tiny
        # even after balancing A. Rescale the weighted residual separately.
        rhs_scale = torch.where(extreme, peak / gain, 1).clamp_min(torch.finfo(dtype).tiny)
        coefficient = (1 if weight is None else weight) / _expand(rhs_scale, measured.ndim)
        residual = coefficient * residual
        del coefficient
        direction = backproject(residual)
        data_scale = data_scale * rhs_scale / gain
        if penalty is not None:
            penalty = (penalty / gain) / gain
    else:
        project, backproject = forward, adjoint
    del rhs

    image_penalty = _expand(penalty, image_ndim) if isinstance(penalty, torch.Tensor) else penalty
    energy = _energy(direction, batch_ndim)
    initial_energy = energy.detach()
    tolerance = min(max(tolerance, 8 * torch.finfo(dtype).eps), 1.0)
    threshold = initial_energy * tolerance**2
    updates = torch.zeros_like(energy, dtype=torch.int64) if return_info else None

    def advance(estimate, residual, direction, energy, valid, updates, last):
        # Device-side masks freeze converged images independently, avoiding
        # CPU/GPU synchronization at every iteration.
        projected = project(direction)
        curvature = _energy(projected, batch_ndim, weight)
        if penalty is not None:
            # Initially the search direction is the normal residual. Keep the
            # two reductions in training to preserve backward summation order.
            reuse = estimate is None and not energy.requires_grad
            direction_energy = energy if reuse else _energy(direction, batch_ndim)
            curvature = curvature + penalty * direction_energy
        valid = valid & torch.isfinite(curvature)
        active = valid & (energy > threshold) & (curvature > 0)
        step = _safe_ratio(energy, curvature, active)
        if updates is not None:
            updates = updates + active
        delta = _expand(step, image_ndim) * direction
        estimate = delta if estimate is None else estimate + delta
        del delta
        # The ordinary recurrence stores q only once for backward.
        # The rebalanced recurrence carries W r to avoid magnifying r.
        update = weight * projected if rebalance and weight is not None else projected
        residual = residual - _expand(step, residual.ndim) * update
        del update, projected
        normal = backproject(residual if rebalance or weight is None else weight * residual)
        if penalty is not None:
            normal = normal - image_penalty * estimate
        next_energy = _energy(normal, batch_ndim)
        valid = valid & torch.isfinite(next_energy)
        # Retain final curvature and residual checks even without diagnostics.
        # There is no next search direction at the end of the complete solve.
        if last:
            return estimate, None, None, next_energy, valid, updates
        continuing = active & valid & (next_energy > threshold)
        beta = _safe_ratio(next_energy, energy, continuing)
        direction = torch.where(
            _expand(continuing, direction.ndim), normal + _expand(beta, direction.ndim) * direction, 0,
        )
        return estimate, residual, direction, next_energy, valid, updates

    state = None, residual, direction, energy, torch.isfinite(energy), updates
    training = torch.is_grad_enabled() and (measured.requires_grad or direction.requires_grad)
    del measured, residual, direction
    if checkpoint_interval is not None and training:
        from torch.utils.checkpoint import checkpoint

        def segment(current, start, end):
            for index in range(start, end):
                current = advance(*current, index + 1 == max_iterations)
            return current

        for start in range(0, max_iterations, checkpoint_interval):
            end = min(start + checkpoint_interval, max_iterations)
            state = checkpoint(segment, state, start, end, use_reentrant=False, preserve_rng_state=False)
    else:
        for index in range(max_iterations):
            state = advance(*state, index + 1 == max_iterations)
    estimate, _, _, energy, valid, updates = state
    result = estimate * _expand(data_scale, image_ndim)
    result_valid = valid.all() & torch.isfinite(result).all()
    if replay_checks is None:
        check_result(result_valid)
    else:
        replay_checks.append(torch.stack((data_valid, needs_scaling, result_valid)))
    if not return_info:
        return result
    relative = _safe_ratio(energy.detach(), initial_energy, initial_energy > 0).sqrt()
    return result, CGLSInfo(updates, energy.detach() <= threshold, relative)
