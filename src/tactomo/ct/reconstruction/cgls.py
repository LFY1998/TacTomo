"""Weighted conjugate-gradient least squares for CT."""

from __future__ import annotations

import torch

from tactomo.core import TensorType
from tactomo.core.tensors import as_tensor

from ..components.projectors import ProjectionOperator
from ..config import CGLSConfig
from ..types import ReconstructionMethod
from .base import ReconstructionAlgorithm


def _dot(left, right):
    return (left * right).sum(dim=tuple(range(2, left.ndim)), keepdim=True)


def _safe_ratio(numerator, denominator, active):
    return torch.where(active, numerator, 0) / torch.where(active, denominator, 1)


class CGLSReconstructor(ReconstructionAlgorithm):
    """Weighted least-squares reconstruction with the discrete projector and adjoint."""

    def __init__(self, projector: ProjectionOperator, config: CGLSConfig):
        super().__init__(projector)
        self.validate_compatibility(ReconstructionMethod.CGLS)
        self.config = config

    def _prepare_weights(self, weights, measured):
        weight = as_tensor(weights)
        if weight.layout != torch.strided or weight.is_nested or weight.is_complex() or weight.is_quantized:
            raise TypeError("weights must be a dense real array or Boolean mask.")
        penalty = self.config.regularization
        single_precision = torch.finfo(measured.dtype)
        dtype = torch.float64 if weight.dtype == torch.float64 or penalty > single_precision.max else measured.dtype
        weight = weight.detach().to(device=measured.device, dtype=dtype)
        if not bool((torch.isfinite(weight) & (weight >= 0)).all()):
            raise ValueError("weights must be finite and nonnegative.")
        leading = self.projector.layout.leading_axes
        input_shape = (*measured.shape[:len(leading)], *measured.shape[2:])
        try:
            broadcast_shape = torch.broadcast_shapes(weight.shape, input_shape)
        except RuntimeError as exc:
            raise ValueError(f"weights must be broadcastable to the projection shape {input_shape}.") from exc
        if broadcast_shape != input_shape:
            raise ValueError(f"weights must be broadcastable to the projection shape {input_shape}.")
        weight = weight.reshape((1,) * (len(input_shape) - weight.ndim) + weight.shape)
        if leading == "B":
            return weight.unsqueeze(1)
        return weight if leading else weight.unsqueeze(0).unsqueeze(0)

    def _iterate_block(self, weight, regularization, threshold, estimate, residual, direction, energy, valid, count):
        for _ in range(count):
            projected = self.projector._project_norm(direction)
            curvature = _dot(projected, projected if weight is None else weight * projected)
            if regularization is not None:
                curvature = curvature + regularization * _dot(direction, direction)
            valid = valid & torch.isfinite(curvature)
            active = valid & (energy > threshold) & (curvature > 0)
            step = _safe_ratio(energy, curvature, active)
            estimate = estimate + step * direction
            residual = residual - step * projected
            normal = self.projector._adjoint_norm(residual if weight is None else weight * residual)
            if regularization is not None:
                normal = normal - regularization * estimate
            next_energy = _dot(normal, normal)
            valid = valid & torch.isfinite(next_energy)
            continuing = active & valid & (next_energy > threshold)
            beta = _safe_ratio(next_energy, energy, continuing)
            direction = torch.where(continuing, normal + beta * direction, 0)
            energy = next_energy
        return estimate, residual, direction, energy, valid

    def forward(self, sinogram: TensorType, *, weights: TensorType | None = None) -> TensorType:
        return self.reconstruct(sinogram, weights=weights)

    def reconstruct(self, sinogram: TensorType, *, weights: TensorType | None = None) -> TensorType:
        """Solve ``sum(weights * (A x - y)**2) + regularization * sum(x**2)``.

        The default uses unit weights. Fixed nonnegative weights broadcast
        against the declared projection layout. Zero weights exclude their
        observations, including nonfinite values. The data gradient follows
        the realized CGLS iterations.
        """
        measured, layout = self.projector._prepare_sinogram_input(sinogram)
        weight = self._prepare_weights(weights, measured) if weights is not None else None
        if weight is not None:
            measured = torch.where(weight > 0, measured, 0)
        if not bool(torch.isfinite(measured).all()):
            raise ValueError("Projection values with positive weights must be finite.")
        if not measured.numel():
            return self.projector._restore_output(self.projector._adjoint_norm(measured), layout)

        spatial_axes = tuple(range(2, measured.ndim))
        regularization = self.config.regularization or None
        # Rescale both coefficients by the same factor for each independent image.
        if weight is not None:
            coefficient_scale = weight.amax(dim=spatial_axes, keepdim=True).clamp_min(regularization or 0)
            coefficient_scale = torch.where(coefficient_scale > 0, coefficient_scale, 1)
            weight = (weight / coefficient_scale).to(measured.dtype)
            if regularization is not None:
                regularization = (regularization / coefficient_scale).to(measured.dtype)
        elif regularization is not None and regularization > 1:
            weight, regularization = 1 / regularization, 1.0

        # With zero initialization the iterates are homogeneous in the data.
        # Scaling observations before squared reductions handles small signals.
        scale = measured.detach().abs().amax(dim=spatial_axes, keepdim=True)
        scale = torch.where(scale > 0, scale, 1)
        residual = measured / scale
        direction = self.projector._adjoint_norm(residual if weight is None else weight * residual)
        estimate = torch.zeros_like(direction)
        energy = _dot(direction, direction)
        tolerance = min(max(self.config.tolerance, 8 * torch.finfo(measured.dtype).eps), 1)
        threshold = energy.detach() * tolerance**2
        state = estimate, residual, direction, energy, torch.isfinite(energy)
        iterations = self.config.max_iterations
        interval = self.config.checkpoint_interval
        if interval is not None and torch.is_grad_enabled() and measured.requires_grad:
            from torch.utils.checkpoint import checkpoint

            for start in range(0, iterations, interval):
                state = checkpoint(
                    self._iterate_block, weight, regularization, threshold, *state, min(interval, iterations - start),
                    use_reentrant=False, preserve_rng_state=False,
                )
        else:
            state = self._iterate_block(weight, regularization, threshold, *state, iterations)
        result = state[0] * scale
        if not bool((state[-1] & torch.isfinite(result)).all()):
            raise RuntimeError("CGLS produced a nonfinite reconstruction. Check the scaling of weights and geometry.")
        return self.projector._restore_output(result, layout)
