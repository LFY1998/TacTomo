"""Numerical contract checks for tensor linear imaging systems."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral, Real

import torch

from ..core import TensorLinearSystem


@dataclass(frozen=True)
class LinearSystemReport:
    """Worst normalized errors across independent samples of a probe batch."""

    linearity_error: float
    adjoint_linearity_error: float
    adjoint_error: float
    gradient_error: float | None
    adjoint_gradient_error: float | None
    tolerance: float

    @property
    def max_error(self) -> float:
        return max(
            self.linearity_error, self.adjoint_linearity_error, self.adjoint_error,
            self.gradient_error or 0.0, self.adjoint_gradient_error or 0.0,
        )

    @property
    def passed(self) -> bool:
        return self.max_error <= self.tolerance

    def assert_valid(self) -> None:
        """Raise an assertion with all measured errors when the tolerance is exceeded."""
        if not self.passed:
            raise AssertionError(f"Linear system check exceeded its tolerance. {self}")


def _rows(tensor, count):
    dtype = torch.complex128 if tensor.is_complex() else torch.float64
    return tensor.detach().reshape(count, -1).to(dtype)


def _scale(left, right):
    # The two tensors may have different sample shapes. Apply a common
    # per-sample scale to keep squared norms finite even at extreme gains.
    def peak(value):
        result = value.real.abs().amax(1)
        if value.is_complex():
            # The magnitude of a finite complex value can itself overflow.
            result = torch.maximum(result, value.imag.abs().amax(1))
        return result

    scale = torch.maximum(peak(left), peak(right)).clamp_min(torch.finfo(torch.float64).tiny)[:, None]
    return left / scale, right / scale


def _worst(numerator, denominator):
    error = (numerator / torch.where(denominator > 0, denominator, 1.0)).amax().item()
    if not math.isfinite(error):
        raise ArithmeticError("Nonfinite error in linear system check.")
    return error


def _norm(values):
    return torch.linalg.vector_norm(values, dim=1)


def _relative(left, right):
    left, right = _scale(left, right)
    return _worst(_norm(left - right), torch.maximum(_norm(left), _norm(right)))


def _inner_error(image, encoded, probe, adjoint):
    encoded, adjoint = _scale(encoded, adjoint)
    left = (encoded.conj() * probe).sum(1)
    right = (image.conj() * adjoint).sum(1)
    bound = torch.maximum(_norm(encoded) * _norm(probe), _norm(image) * _norm(adjoint))
    return _worst((left - right).abs(), bound)


def _checked(value, template, name):
    if not isinstance(value, torch.Tensor) or value.layout != torch.strided or value.is_nested:
        raise TypeError(f"{name} must return a dense torch.Tensor.")
    if value.shape != template.shape:
        raise ValueError(f"{name} returned shape {tuple(value.shape)}, expected {tuple(template.shape)}.")
    if value.dtype != template.dtype or value.device != template.device:
        raise ValueError(
            f"{name} must return {template.dtype} on {template.device}, got {value.dtype} on {value.device}."
        )
    if not bool(torch.isfinite(value).all()):
        raise ArithmeticError(f"{name} returned nonfinite values.")
    return value


def _probe(operation, name, source, target, coefficient, generator, gradients):
    count = coefficient.numel()
    gradient = None
    with torch.set_grad_enabled(gradients):
        data = source.detach().requires_grad_(gradients)
        output = _checked(operation(data), target, name)
        if gradients:
            if output.requires_grad:
                gradient, = torch.autograd.grad(output, data, target, allow_unused=True)
            if gradient is None:
                raise RuntimeError(f"{name} detached its input. Cannot check gradients.")
            gradient = _rows(_checked(gradient, source, f"{name} gradient"), count)

    # Distinct coefficients expose cross-talk even for globally linear maps
    # with a correct global transpose. A complex phase tests complex linearity.
    other = torch.randn(source.shape, dtype=source.dtype, device=source.device, generator=generator)
    factor = coefficient.reshape(-1, 1)
    combined = (source.reshape(count, -1) + factor * other.reshape(count, -1)).reshape_as(source)
    observed = _rows(_checked(operation(combined), target, name), count)
    result = _rows(output, count)
    expected = result + factor * _rows(_checked(operation(other), target, name), count)
    return result, gradient, _relative(observed, expected)


@torch.inference_mode(False)
@torch.no_grad()
def check_linear_system(
    system: TensorLinearSystem,
    *,
    batch_shape: tuple[int, ...] | None = None,
    dtype: torch.dtype | None = None,
    seed: int = 0,
    tolerance: float = 1e-4,
    check_gradients: bool | None = None,
) -> LinearSystemReport:
    """Probe linearity, the Hermitian adjoint identity and both input gradients.

    By default each declared batch axis has size one. Use larger sizes to
    test independence. Probes use the system's effective dtype and a local
    random generator on its device. Gradient checks follow the execution
    policy unless explicitly disabled. No parameter gradients are accumulated.

    Invalid shapes, devices, dtypes, nonfinite values or disconnected gradients
    raise immediately. Call ``report.assert_valid()`` to enforce the tolerance
    on the measured errors as well.
    """
    if not isinstance(system, TensorLinearSystem):
        raise TypeError("check_linear_system requires a TensorLinearSystem.")
    execution = system.execution
    if execution.output != "torch":
        raise ValueError("check_linear_system requires output='torch'.")
    if check_gradients is None:
        check_gradients = execution.differentiable
    if not isinstance(check_gradients, bool):
        raise TypeError("check_gradients must be a bool or None.")
    if check_gradients and not execution.differentiable:
        raise ValueError("Gradient checks require ExecutionConfig(differentiable=True).")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**64:
        raise ValueError("seed must be an unsigned 64-bit integer.")
    if isinstance(tolerance, bool) or not isinstance(tolerance, Real) or not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and nonnegative.")
    image_spec, measurement_spec = system.image_spec, system.measurement_spec
    if batch_shape is None:
        batch_shape = (1,) * len(image_spec.batch_axes)
    image_shape = image_spec.full_shape(batch_shape)
    measurement_shape = measurement_spec.full_shape(batch_shape)
    count = math.prod(image_shape[:len(image_spec.batch_axes)])
    if not count:
        raise ValueError("batch_shape must contain positive sizes for operator checks.")
    if dtype is None:
        dtype = system.compute_dtype(torch.float32)
    if dtype not in (torch.float32, torch.float64, torch.complex64, torch.complex128):
        raise TypeError("dtype must be float32, float64, complex64 or complex128.")
    if dtype.is_complex != image_spec.is_complex or system.compute_dtype(dtype) != dtype:
        raise ValueError(f"Unsupported probe dtype {dtype} for this system.")

    device = torch.device(system.device)
    generator = torch.Generator(device=device).manual_seed(int(seed))
    with torch.autocast(device_type=device.type, enabled=False):
        image = torch.randn(image_shape, dtype=dtype, device=device, generator=generator)
        probe = torch.randn(measurement_shape, dtype=dtype, device=device, generator=generator)
        coefficient = torch.linspace(0.5, 1.0, count, dtype=image.real.dtype, device=device)
        coefficient = coefficient * (-0.5 + 0.75j if dtype.is_complex else -1.0)
        args = coefficient, generator, check_gradients
        encoded, gradient, linearity = _probe(system, "Forward", image, probe, *args)
        adjoint, reverse, adjoint_linearity = _probe(system.adjoint, "Adjoint", probe, image, *args)
        return LinearSystemReport(
            linearity_error=linearity,
            adjoint_linearity_error=adjoint_linearity,
            adjoint_error=_inner_error(_rows(image, count), encoded, _rows(probe, count), adjoint),
            gradient_error=_relative(gradient, adjoint) if check_gradients else None,
            adjoint_gradient_error=_relative(reverse, encoded) if check_gradients else None,
            tolerance=float(tolerance),
        )
