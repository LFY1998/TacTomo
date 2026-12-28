"""Solve weighted regularized inverse problems on tensor imaging systems."""

from __future__ import annotations

from numbers import Integral
from typing import NamedTuple

import torch

from ..core import BlockSource, TensorLinearSystem, TensorType
from ..core._cgls import align_weights, checked_operator
from ..core.tensors import as_tensor, prepare_tensor
from ._first_order import WeightedSystem, expand, optimize
from ._poisson import Poisson, divergence, normalize_counts
from ._regularization import FISTA, L1, PDHG, TV, WeightedLeastSquares, gradient


class SolveInfo(NamedTuple):
    """Detached final per-sample costs in original units and norm used for scaling."""

    objective: torch.Tensor
    data_fidelity: torch.Tensor
    regularization: torch.Tensor
    operator_norm: torch.Tensor


def _check_settings(system, algorithm, fidelity, regularizer, checkpoint_interval, return_info):
    if not isinstance(system, TensorLinearSystem):
        raise TypeError("solve requires a TensorLinearSystem with a matched adjoint.")
    if system.execution.output != "torch":
        raise ValueError("solve requires a system configured with output='torch'.")
    if not isinstance(algorithm, (PDHG, FISTA)):
        raise TypeError("algorithm must be PDHG or FISTA.")
    if algorithm.nonnegative and system.is_complex:
        raise ValueError("nonnegative requires a real-valued system.")
    if not isinstance(fidelity, (WeightedLeastSquares, Poisson)):
        raise TypeError("fidelity must be WeightedLeastSquares or Poisson.")
    if isinstance(fidelity, Poisson) and (not isinstance(algorithm, PDHG) or not algorithm.nonnegative):
        raise ValueError("Poisson requires PDHG(nonnegative=True) and a positivity-preserving system.")
    if regularizer is not None and not isinstance(regularizer, (TV, L1)):
        raise TypeError("regularizer must be TV, L1 or None.")
    if isinstance(regularizer, TV) and not isinstance(algorithm, PDHG):
        raise ValueError("Use PDHG for TV. FISTA supports L1 or no regularizer.")
    if checkpoint_interval is not None and (
        isinstance(checkpoint_interval, bool) or not isinstance(checkpoint_interval, Integral) or checkpoint_interval < 1
    ):
        raise ValueError("checkpoint_interval must be a positive integer.")
    if not isinstance(return_info, bool):
        raise TypeError("return_info must be a bool.")


def _initial(system, initial, y, shape):
    if initial is None:
        return y.new_zeros(shape)
    x = as_tensor(initial)
    if x.layout != torch.strided or x.is_nested or x.is_quantized:
        raise TypeError("initial must be a dense array.")
    if x.is_complex() and not system.is_complex:
        raise TypeError("initial must be real-valued.")
    if x.shape != shape:
        raise ValueError(f"initial must have shape {shape}, got {tuple(x.shape)}.")
    x = prepare_tensor(x, system.execution, device=y.device, dtype=y.dtype)
    if not bool(torch.isfinite(x).all()):
        raise ValueError("initial must be finite.")
    return x


def _measurements(y, weights):
    root = None
    if weights is not None:
        raw = align_weights(weights, y.shape)
        weights = raw.to(device=y.device, dtype=y.real.dtype)
        valid = torch.isfinite(weights) & (weights >= 0)
        if raw.dtype == torch.float64 and weights.dtype == torch.float32:
            valid = valid & ((raw.to(y.device) == 0) == (weights == 0))
        if not bool(valid.all()):
            raise ValueError("weights must be finite and nonnegative at the selected precision.")
        y = torch.where(weights > 0, y, 0)
        root = weights.sqrt()
    if not bool(torch.isfinite(y).all()):
        raise ValueError("Measurements with positive weights must be finite.")
    return y, root


@torch.no_grad()
def _diagnostics(x, residual, norm, regularizer, spacing, rank, *, fidelity=None):
    def sum_axes(value):
        return value.sum(tuple(range(rank, value.ndim)))

    if fidelity is None:
        fidelity = 0.5 * sum_axes((residual * expand(norm, residual)).abs().square())
    cost = torch.zeros_like(fidelity)
    if regularizer is not None and regularizer.weight > 0:
        if isinstance(regularizer, TV):
            magnitude = torch.linalg.vector_norm(gradient(x, spacing), dim=-1)
        else:
            magnitude = x.abs()
        cost = float(regularizer.weight) * sum_axes(magnitude)
    total = fidelity + cost
    if not bool(torch.isfinite(total).all()):
        raise RuntimeError("Nonfinite objective. Check measurement units and regularizer weight.")
    return SolveInfo(total, fidelity, cost, norm.detach())


def solve(
    system: TensorLinearSystem,
    measurements: TensorType | BlockSource,
    *,
    algorithm: PDHG | FISTA = PDHG(),
    fidelity: WeightedLeastSquares | Poisson = WeightedLeastSquares(),
    regularizer: TV | L1 | None = None,
    initial: TensorType | None = None,
    checkpoint_interval: int | None = None,
    return_info: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, SolveInfo]:
    """Minimize weighted least squares or Poisson divergence plus a penalty.

    For count data use fidelity=Poisson(background=...) and
    PDHG(nonnegative=True) with a positivity-preserving linear system.

    PDHG accepts isotropic TV or L1. FISTA accepts L1. Both allow no penalty
    and a real nonnegativity constraint. The initial image defaults to zero
    and must otherwise include every batch axis. Zero weights mask missing
    observations. An explicit operator_norm bounds the weighted operator
    sqrt(w) A. Automatic power estimates are detached from the training graph.

    Pass a BlockSource to a partitioned system for fixed weighted least
    squares. Observations are read once, plus a diagnostic pass if requested.
    This mode keeps the data dual in image space and returns on system.device.

    The output follows the device of tensor measurements. With differentiable
    execution, gradients flow through the realized iterations to measurements
    and initial images. checkpoint_interval recomputes groups of iterations
    during backward. return_info adds detached per-sample diagnostics.
    """
    _check_settings(system, algorithm, fidelity, regularizer, checkpoint_interval, return_info)
    rank = len(system.measurement_spec.batch_axes)
    streamed = isinstance(measurements, BlockSource)
    if streamed:
        if not isinstance(fidelity, WeightedLeastSquares):
            raise ValueError("BlockSource supports weighted least squares only.")
        batch = system.measurement_spec.validate_shape(measurements, name="Measurements")
        target = system.device
        y = torch.empty((), device=target, dtype=system.compute_dtype(measurements.dtype))
    else:
        if isinstance(fidelity.weights, BlockSource):
            raise TypeError("BlockSource weights require BlockSource measurements.")
        y, target = system.prepare_input(measurements, measurement=True)
        batch = y.shape[:rank]
    shape = system.image_spec.full_shape(batch)
    spacing = (1.0,) * len(system.image_shape)
    if isinstance(regularizer, TV) and regularizer.spacing is not None:
        if len(regularizer.spacing) != len(spacing):
            raise ValueError("spacing must have one entry per trailing image axis.")
        spacing = tuple(map(float, regularizer.spacing))
        limits = torch.finfo(y.real.dtype)
        if min(spacing) < (4 * len(spacing) * limits.tiny)**0.5 or max(spacing) > limits.max**0.5:
            raise ValueError("spacing is out of range for the system precision.")
    with torch.autocast(y.device.type, enabled=False), torch.set_grad_enabled(
        torch.is_grad_enabled() and system.execution.differentiable
    ):
        start = _initial(system, initial, y, shape)
        if streamed:
            # For the quadratic dual prox, A* sqrt(W) commutes with its
            # scalar update. Store that image instead of a detector array.
            normal, y, evaluate_cost = system._least_squares_terms(start, measurements, fidelity.weights)
            weighted = WeightedSystem(normal, lambda v: v, None, rank, projected=True)
        else:
            y, root = _measurements(y, fidelity.weights)
        data_cost = None
        background = None
        if isinstance(fidelity, Poisson):
            y, background, scale = normalize_counts(fidelity, y, root, rank)
            start = start / expand(scale, start)
        if not y.numel():
            image = start + y.sum()
            norm = y.real.new_zeros(y.shape[:rank])
            residual = y
        else:
            if not streamed:
                weighted = WeightedSystem(
                    checked_operator(system, "simulate", y.shape),
                    checked_operator(system.adjoint, "adjoint", shape),
                    root, rank, background,
                )
            image, residual, norm = optimize(weighted, y, start, algorithm, regularizer, spacing,
                                             checkpoint_interval, initial is None)
        if background is not None:
            image = image * expand(scale, image)
            if not bool(((residual >= 0) & ((y == 0) | (residual > 0))).all() & torch.isfinite(image).all()):
                raise ValueError("Invalid Poisson result. Check positive rates for observed counts, "
                                 "measurement coverage, numerical scale and iteration count.")
            if return_info:
                data_cost = divergence(y, residual * expand(norm, residual), root, scale, rank)
        if return_info:
            if streamed:
                with torch.no_grad():
                    data_cost = evaluate_cost(image)
            info = _diagnostics(image, residual, norm, regularizer, spacing, rank, fidelity=data_cost)
            return image.to(target), SolveInfo(*(v.to(target) for v in info))
        return image.to(target)
