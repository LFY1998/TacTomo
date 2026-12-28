"""PyTorch dispatch and autograd for native linear CT operators."""

from __future__ import annotations

import inspect
import warnings
from typing import NamedTuple

import torch


# Use the registered Python implementation directly only for ordinary eager
# tensors. Torch control modes, subclasses and tracing need the dispatcher.
_EAGER = {}


def _ordinary(data, constants):
    return (
        type(data) is torch.Tensor and all(type(t) is torch.Tensor for t in constants)
        and not torch._C._len_torch_dispatch_stack()
        and not torch._C._is_torch_function_mode_enabled()
        and not torch._C._are_functorch_transforms_active()
    )


class OperatorPlan(NamedTuple):
    """Geometry-derived scalars shared by repeated calls and angular subsets."""

    image_shape: tuple[int, ...]
    detector_shape: tuple[int, ...]
    ray_parameters: tuple[float, ...]
    pixel_parameters: tuple[float, ...]


def apply_linear(operation, data, settings, transpose, *constants):
    """Apply a native linear transform with fixed acquisition metadata."""
    if torch.compiler.is_compiling() or torch.jit.is_tracing():
        # The dispatcher handles reverse-mode compilation. Supply the forward
        # tangent explicitly because a custom op has no forward AD rule.
        primal, direction = torch.autograd.forward_ad.unpack_dual(data)
        result = operation(primal, *constants, *settings, transpose)
        if direction is not None:
            tangent = operation(direction.contiguous(), *constants, *settings, transpose)
            return torch.autograd.forward_ad.make_dual(result, tangent)
        return result
    if (operation in _EAGER and _ordinary(data, constants)
            and getattr(torch.autograd.forward_ad, "_current_level", 0) == -1):
        if not data.requires_grad or not torch.is_grad_enabled():
            return _EAGER[operation](data, *constants, *settings, transpose)
        return _EagerLinear.apply(operation, data, settings, transpose, *constants)
    if torch.is_inference_mode_enabled():
        return operation(data, *constants, *settings, transpose)
    return _LinearTransform.apply(operation, data, settings, transpose, *constants)


class _EagerLinear(torch.autograd.Function):
    """Plain tensors outside Torch transforms need only the reverse rule."""

    @staticmethod
    def forward(ctx, operation, data, settings, transpose, *constants):
        ctx.operation, ctx.settings, ctx.transpose = operation, settings, transpose
        ctx.save_for_backward(*constants)
        ctx.set_materialize_grads(False)
        return _EAGER[operation](data, *constants, *settings, transpose)

    @staticmethod
    def backward(ctx, gradient):
        constants = ctx.saved_tensors
        if gradient is not None:
            # Re-evaluate dispatch and grad mode. Ordinary first-order calls
            # avoid a second Function, higher derivatives still build a graph.
            gradient = apply_linear(
                ctx.operation, gradient.contiguous(), ctx.settings, not ctx.transpose, *constants,
            )
        return None, gradient, None, None, *((None,) * len(constants))


class _LinearTransform(torch.autograd.Function):
    @staticmethod
    def forward(operation, data, settings, transpose, *constants):
        if operation in _EAGER and _ordinary(data, constants):
            operation = _EAGER[operation]
        return operation(data, *constants, *settings, transpose)

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.operation, _, ctx.settings, ctx.transpose, *constants = inputs
        ctx.save_for_backward(*constants)
        ctx.save_for_forward(*constants)
        ctx.set_materialize_grads(False)

    @staticmethod
    def backward(ctx, gradient):
        constants = ctx.saved_tensors
        if gradient is not None:
            gradient = _LinearTransform.apply(
                ctx.operation, gradient.contiguous(), ctx.settings, not ctx.transpose, *constants,
            )
        return None, gradient, None, None, *((None,) * len(constants))

    @staticmethod
    def jvp(ctx, _operation, direction, _settings, _transpose, *constant_directions):
        if any(tangent is not None for tangent in constant_directions):
            raise ValueError("CT geometry and filter metadata are fixed for forward differentiation.")
        if direction is None:
            return None
        return _LinearTransform.apply(
            ctx.operation, direction.contiguous(), ctx.settings, ctx.transpose, *ctx.saved_tensors,
        )

    @staticmethod
    def vmap(info, in_dims, operation, data, settings, transpose, *constants):
        if any(dim is not None for dim in in_dims[4:]):
            raise ValueError("Batch CT data rather than fixed geometry and filter metadata.")
        batch_dim = in_dims[1]
        if batch_dim is None:
            return _LinearTransform.apply(operation, data, settings, transpose, *constants), None
        data = data.movedim(batch_dim, 0)
        result = _LinearTransform.apply(
            operation, data.flatten(0, 1).contiguous(), settings, transpose, *constants,
        )
        return result.reshape(*data.shape[:2], *result.shape[1:]), 0


# Function.apply binds the forward arguments on every call when using
# setup_context. The signature is fixed; cache only this function's metadata
# (PEP 362), including for reverse-mode and forward-mode reapplication.
_LinearTransform.forward.__signature__ = inspect.signature(_LinearTransform.forward)


def check_scatter_determinism(operation: str) -> None:
    if not torch.are_deterministic_algorithms_enabled():
        return
    message = f"{operation} uses nondeterministic CUDA floating-point atomics"
    if not torch.is_deterministic_algorithms_warn_only_enabled():
        raise RuntimeError(message)
    warnings.warn(message, UserWarning, stacklevel=2)


def register_linear(name, kernel, *, image_rank, parameter_count, projects, view_shape=()):
    """Register a functional native transform and its exact transpose."""
    schema = (
        "(Tensor data, Tensor view_a, Tensor view_b, int[] image_shape, int[] detector_shape, "
        "float[] parameters, bool transpose) -> Tensor"
    )

    def check_shape(data, view_a, view_b, image_shape, detector_shape, parameters, transpose):
        if (
            len(image_shape) != image_rank
            or len(detector_shape) != image_rank - 1
            or any(size <= 0 for size in (*image_shape, *detector_shape))
            or len(parameters) != parameter_count
        ):
            raise ValueError(f"Invalid geometry parameters for tactomo_ct::{name}")
        if (
            view_a.ndim != len(view_shape) + 1 or view_a.shape[1:] != view_shape
            or view_a.shape != view_b.shape or view_a.numel() == 0
        ):
            raise ValueError(f"Acquisition tensors must both have shape (views, ...), with trailing shape {view_shape}.")
        if view_a.device != data.device or view_b.device != data.device:
            raise ValueError("Input and view tensors must be on the same device")
        projection_shape = (view_a.shape[0], *detector_shape)
        forward_shape, backward_shape = (
            (image_shape, projection_shape) if projects else (projection_shape, image_shape)
        )
        input_shape, output_shape = (
            (backward_shape, forward_shape) if transpose else (forward_shape, backward_shape)
        )
        if tuple(data.shape[1:]) != tuple(input_shape):
            raise ValueError(f"tactomo_ct::{name} expects (batch, {tuple(input_shape)}), got {tuple(data.shape)}")
        return (data.shape[0], *output_shape)

    def run(data, view_a, view_b, image_shape, detector_shape, parameters, transpose):
        shape = check_shape(data, view_a, view_b, image_shape, detector_shape, parameters, transpose)
        if transpose and data.is_cuda and data.numel():
            check_scatter_determinism(f"tactomo_ct::{name} transpose")
        output = data.new_zeros(shape) if transpose else data.new_empty(shape)
        kernel(data, output, view_a, view_b, image_shape, detector_shape, parameters, transpose)
        return output

    op = torch.library.custom_op(
        f"tactomo_ct::{name}", run, mutates_args=(), device_types=("cpu", "cuda"), schema=schema
    )

    @op.register_fake
    def fake(data, view_a, view_b, image_shape, detector_shape, parameters, transpose):
        shape = check_shape(data, view_a, view_b, image_shape, detector_shape, parameters, transpose)
        return data.new_empty(shape)

    def setup_context(ctx, inputs, output):
        _, view_a, view_b, *settings = inputs
        ctx.save_for_backward(view_a, view_b)
        ctx.settings = settings

    def backward(ctx, grad_output):
        view_a, view_b = ctx.saved_tensors
        image_shape, detector_shape, parameters, transpose = ctx.settings
        grad = op(
            grad_output.contiguous(), view_a, view_b, image_shape, detector_shape, parameters, not transpose
        )
        return grad, None, None, None, None, None, None

    op.register_autograd(backward, setup_context=setup_context)
    _EAGER[op] = run
    return op
