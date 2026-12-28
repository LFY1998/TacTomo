"""Fuse block reads, measurement residuals and their matched pullbacks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..core import BlockSource
from ..core._linear import MatchedLinearTransform
from ..core._partition import waves
from ..core.tensors import as_tensor
from ._reader import block_reader, region


def _fixed(data, name):
    if isinstance(data, np.ndarray):
        if data.ndim == 0:
            return as_tensor(data.copy())
        return BlockSource.from_array(data)
    if isinstance(data, BlockSource):
        return data
    if (not isinstance(data, torch.Tensor) or data.layout != torch.strided
            or data.is_nested or data.is_quantized or data.requires_grad
            or torch.autograd.forward_ad.unpack_dual(data).tangent is not None):
        raise TypeError(f"{name} must be a fixed dense tensor, NumPy array or BlockSource.")
    return data


class _WeightedProduct(MatchedLinearTransform):
    """Keep the version check for weights captured by a streamed solve."""

    @staticmethod
    def setup_context(ctx, inputs, output):
        MatchedLinearTransform.setup_context(ctx, inputs, output)
        ctx.save_for_backward(ctx.operator.weights)

    @staticmethod
    def backward(ctx, gradient):
        # Accessing saved_tensors checks for in-place modification.
        _ = ctx.saved_tensors
        return MatchedLinearTransform.backward(ctx, gradient)


@dataclass(frozen=True)
class _Normal:
    system: object
    weights: object
    weight_axis: int | None

    def evaluate(self, value, transpose):
        # A* W A is self-adjoint. No access to observed data is needed.
        # Mapped Hessian directions prepend axes outside the image layout.
        if value.ndim > len(self.system.layout):
            if not value.numel():
                return torch.empty_like(value)
            return torch.stack([self.evaluate(item, transpose) for item in value])
        return self.run(value, None, gradient=True)[1]

    def __call__(self, image):
        if not torch.is_grad_enabled() and torch.autograd.forward_ad.unpack_dual(image).tangent is None:
            return self.evaluate(image, False)
        transform = _WeightedProduct if isinstance(self.weights, torch.Tensor) else MatchedLinearTransform
        return transform.apply(image, self, False)

    def weight_cache(self, image):
        if not isinstance(self.weights, BlockSource) or not image.numel():
            return None
        # Retain a compact file mask for this solve only. Account for the
        # converted dtype, leave the full planned block intact and never
        # expand a broadcast axis into a full acquisition.
        size = self.weights.numel() * image.real.element_size()
        if size > 8 << 20:
            return None
        batch = image.shape[:len(self.system.image_spec.batch_axes)]
        plan = self.system._plan(batch, image.dtype, image_buffers=3, measurement_buffers=6)
        limit = plan.workspace_bytes
        if limit is not None and (size > limit // 16 or size + plan.estimated_bytes > limit):
            return None
        try:
            return torch.empty(self.weights.shape, device=plan.devices[0], dtype=image.real.dtype)
        except torch.OutOfMemoryError:
            return None

    def run(self, x, measurements, *, gradient, rhs=False, per_sample=False, cache=None):
        system = self.system
        axis = system._dim
        rank = len(system.image_spec.batch_axes)
        batch = x.shape[:rank]
        plan = system._plan(batch, x.dtype, image_buffers=3 if gradient else 1,
                            measurement_buffers=4 if self.weights is None else 6)
        totals, partials, shared = {}, {}, {}
        result = torch.zeros_like(x) if gradient else None
        loss = x.real.new_zeros(batch if per_sample else ())
        sources = ((measurements, axis if measurements is not None else None),
                   (self.weights, self.weight_axis))

        def consume(model, part, prediction):
            device = model.device
            observed, raw = read(device, part)
            weight = None
            if raw is not None:
                if device in shared:
                    weight = shared[device]
                else:
                    weight = raw.to(device=device, dtype=x.real.dtype)
                    if cache is not None:
                        if self.weight_axis is not None:
                            region(cache, self.weight_axis, part).copy_(weight)
                        elif not shared:
                            cache.copy_(weight)
                    if self.weight_axis is None:
                        shared[device] = weight
            residual = prediction
            if observed is not None:
                observed = observed.to(device=device, dtype=x.dtype)
                residual = observed if rhs else prediction - observed
                if weight is not None:
                    residual = torch.where(weight > 0, residual, 0)
            weighted = residual if weight is None else residual * weight
            if observed is not None:
                # Diagnostics use a direct residual pass, avoiding cancellation
                # of large quadratic terms close to an exact reconstruction.
                if rhs:
                    energy = torch.where(torch.isfinite(weighted).all(), 0.0, torch.nan)
                else:
                    term = (residual.conj() * weighted).real
                    energy = term.sum(tuple(range(rank, term.ndim))) if per_sample else term.sum()
                if weight is not None:
                    valid = torch.isfinite(weight).all() & (weight >= 0).all()
                    if raw.dtype == torch.float64 and weight.dtype == torch.float32:
                        valid = valid & ((raw.to(device) == 0) == (weight == 0)).all()
                    energy = torch.where(valid, energy, torch.nan)
                if per_sample and system._batch:
                    region(loss, axis, part).copy_(energy)
                else:
                    totals[device] = totals.get(device, 0) + energy
            if gradient:
                block = system._apply_block(model, weighted, part, True)
                if system._batch:
                    return block
                if device in partials:
                    partials[device].add_(block)
                else:
                    # User operators may return a view of their argument.
                    partials[device] = block.clone()

        def backproject(device, part):
            with torch.autocast(device.type, enabled=False):
                return consume(system._replicas[device], part, None)

        if x.numel():
            with block_reader(plan, sources, prefetch=system.prefetch) as read:
                blocks = (waves(plan, backproject) if rhs
                          else system._blocks(x, False, plan=plan, consume=consume))
                for part, block in blocks:
                    if block is not None:
                        region(result, axis, part).copy_(block)
                    del block
        for partial in partials.values():
            result.add_(partial.to(x.device))
        for total in totals.values():
            loss.add_(total.to(x.device))
        if measurements is not None and not bool(loss.isfinite().all()):
            raise ValueError("Weights must be finite and nonnegative, and active residuals must have finite energy.")
        return loss * 0.5, result


class _DataLoss(torch.autograd.Function):
    @staticmethod
    def forward(x, measurements, normal, gradient):
        # Return the gradient as a second, differentiable result. Its
        # derivative is exactly the weighted normal operator, even for
        # forward-over-reverse and reverse-over-forward transforms.
        return normal.run(x, measurements, gradient=gradient)

    @staticmethod
    def setup_context(ctx, inputs, output):
        _, _, ctx.normal, _ = inputs
        _, gradient = output
        ctx.set_materialize_grads(False)
        weight = ctx.normal.weights
        ctx.save_for_backward(gradient, weight if isinstance(weight, torch.Tensor) else None)
        ctx.save_for_forward(gradient)

    @staticmethod
    def jvp(ctx, direction, _measured, _normal, _gradient):
        gradient, = ctx.saved_tensors
        tangent = (gradient.conj() * direction).real.sum()
        return tangent, MatchedLinearTransform.apply(direction, ctx.normal, False)

    @staticmethod
    def backward(ctx, scale, direction):
        gradient, _ = ctx.saved_tensors
        result = scale * gradient if scale is not None else None
        if direction is not None:
            product = MatchedLinearTransform.apply(direction, ctx.normal, False)
            result = product if result is None else result + product
        return result, None, None, None

    @staticmethod
    def vmap(info, in_dims, x, measurements, normal, gradient):
        if in_dims[1] is not None:
            raise ValueError("Map images against fixed observations or declare an independent batch axis.")
        if in_dims[0] is None:
            return _DataLoss.apply(x, measurements, normal, gradient), (None, None)
        images = x.movedim(in_dims[0], 0)
        if info.batch_size == 0:
            losses = images.real.new_empty(0)
            gradients = torch.empty_like(images) if gradient else None
        else:
            pairs = [_DataLoss.apply(item, measurements, normal, gradient) for item in images]
            losses = torch.stack([pair[0] for pair in pairs])
            gradients = torch.stack([pair[1] for pair in pairs]) if gradient else None
        return (losses, gradients), (0, 0 if gradient else None)


def prepare_terms(system, x, measurements, weights):
    observed = _fixed(measurements, "measurements")
    shape = system.measurement_spec.full_shape(x.shape[:len(system.image_spec.batch_axes)])
    if tuple(observed.shape) != shape:
        raise ValueError(f"Expected measurements of shape {shape}, got {tuple(observed.shape)}.")
    if observed.dtype.is_complex and not x.is_complex():
        raise TypeError("This system requires real-valued observations.")
    axis = None
    if weights is not None:
        weights = _fixed(weights, "weights")
        if weights.dtype.is_complex:
            raise TypeError("Expected real weights.")
        try:
            if torch.broadcast_shapes(weights.shape, shape) != shape:
                raise ValueError("Unexpected leading axes in weights.")
        except RuntimeError as exc:
            raise ValueError("Weights must broadcast to the measurement shape.") from exc
        dim = system._dim + weights.ndim - len(shape)
        if dim >= 0 and weights.shape[dim] != 1:
            axis = dim
    return _Normal(system, weights, axis), observed


def data_loss(system, x, measurements, weights):
    normal, observed = prepare_terms(system, x, measurements, weights)
    gradient = ((x.requires_grad and torch.is_grad_enabled())
                or torch.autograd.forward_ad.unpack_dual(x).tangent is not None)
    return _DataLoss.apply(x, observed, normal, gradient)[0]
