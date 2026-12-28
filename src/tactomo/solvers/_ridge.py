"""Implicitly differentiable regularized linear data consistency."""

from __future__ import annotations

from numbers import Real

import torch

from ..core import BlockSource, TensorLinearSystem, TensorType
from ..core._cgls import check_options, checked_operator
from ._inverse import _initial, _measurements
from ._normal_cg import normal_cg, streamed_terms


class _Implicit(torch.autograd.Function):
    @staticmethod
    def forward(rhs, penalty, normal, options, fixed):
        return normal_cg(normal, rhs, penalty, *options, strict=True)[0]

    @staticmethod
    def setup_context(ctx, inputs, output):
        _, penalty, ctx.normal, ctx.options, fixed = inputs
        ctx.save_for_backward(output, penalty, *fixed)
        ctx.save_for_forward(output, penalty, *fixed)

    @staticmethod
    def backward(ctx, gradient):
        solution, penalty, *fixed = ctx.saved_tensors
        dual = _Implicit.apply(gradient, penalty, ctx.normal, ctx.options, tuple(fixed))
        derivative = -(solution.conj() * dual).real.sum()
        return dual, derivative, None, None, None

    @staticmethod
    def jvp(ctx, d_rhs, d_penalty, _normal, _options, _fixed):
        solution, penalty, *fixed = ctx.saved_tensors
        return _Implicit.apply(d_rhs - d_penalty * solution, penalty, ctx.normal, ctx.options, tuple(fixed))


def _dense_terms(system, measurements, weights):
    if isinstance(weights, BlockSource):
        raise TypeError("Use BlockSource measurements with BlockSource weights.")
    y, target = system.prepare_input(measurements, measurement=True)
    y, root = _measurements(y, weights)
    weight = None if root is None else root.square()
    rank = len(system.image_spec.batch_axes)
    shape = system.image_spec.full_shape(y.shape[:rank])
    forward = checked_operator(system, "simulate", y.shape)
    adjoint = checked_operator(system.adjoint, "adjoint", shape)

    def pullback(value):
        return adjoint(value if weight is None else weight * value)

    def normal(value):
        return pullback(forward(value))

    return normal, pullback(y), target


def ridge(
    system: TensorLinearSystem,
    measurements: TensorType | BlockSource,
    *,
    regularization: float | torch.Tensor,
    prior: TensorType | None = None,
    weights: TensorType | BlockSource | None = None,
    max_iterations: int = 64,
    tolerance: float = 1e-5,
) -> torch.Tensor:
    """Solve ||sqrt(W)(Ax-y)||² + regularization ||x-prior||² implicitly.

    The fixed operator and nonnegative weights are not differentiated.
    A positive scalar regularization, prior and resident observations may be
    trainable. Each forward and derivative solve must meet the relative
    residual tolerance, floored at eight machine epsilons. Use cgls for
    gradients through a specified number of iterations instead.
    """
    if not isinstance(system, TensorLinearSystem) or system.execution.output != "torch":
        raise TypeError("ridge requires a fixed TensorLinearSystem with Torch output.")
    fixed = (*system.buffers(), *system.parameters())
    if any(t.requires_grad or torch.autograd.forward_ad.unpack_dual(t).tangent is not None for t in fixed):
        raise ValueError("ridge requires a fixed operator.")
    check_options(max_iterations, tolerance, 0., None, False)
    if not 0 < tolerance < 1:
        raise ValueError("tolerance must be in (0, 1).")
    if not isinstance(regularization, (Real, torch.Tensor)) or isinstance(regularization, bool):
        raise TypeError("regularization must be a positive real scalar.")
    if isinstance(regularization, torch.Tensor) and (
        regularization.ndim or regularization.is_complex() or regularization.dtype == torch.bool
    ):
        raise ValueError("regularization must be a positive real scalar.")
    if isinstance(weights, torch.Tensor) and (
        weights.requires_grad or torch.autograd.forward_ad.unpack_dual(weights).tangent is not None
    ):
        raise ValueError("ridge requires fixed weights.")
    with torch.autocast(system.device.type, enabled=False), torch.set_grad_enabled(
        torch.is_grad_enabled() and system.execution.differentiable
    ):
        if isinstance(measurements, BlockSource):
            normal, rhs, _ = streamed_terms(system, measurements, weights)
            target = system.device
        else:
            normal, rhs, target = _dense_terms(system, measurements, weights)
        lam = torch.as_tensor(regularization, device=rhs.device, dtype=rhs.real.dtype)
        if not system.execution.differentiable:
            lam = lam.detach()
        if not bool(torch.isfinite(lam) & (lam > 0)):
            raise ValueError("regularization must be finite and positive at the system precision.")
        if prior is not None:
            center = _initial(system, prior, rhs, rhs.shape)
            rhs = rhs + lam * center
        options = (len(system.image_spec.batch_axes), int(max_iterations), float(tolerance))
        # PyTorch checks version counters on backward. The linear solve
        # must use the same calibration and weights as its forward pass.
        if isinstance(weights, torch.Tensor):
            fixed += (weights,)
        return _Implicit.apply(rhs, lam, normal, options, fixed).to(target)
