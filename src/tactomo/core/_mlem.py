"""Poisson maximum-likelihood expectation maximization for count operators."""

from collections.abc import Callable
from numbers import Real

import torch

from .tensors import as_tensor
from .types import TensorType


def real_tensor(value: TensorType, name: str) -> torch.Tensor:
    tensor = as_tensor(value)
    if tensor.layout != torch.strided or tensor.is_nested or tensor.is_quantized or tensor.is_complex():
        raise TypeError(f"{name} must be a dense, real, unquantized array.")
    return tensor


def require_nonnegative(value: torch.Tensor, name: str) -> None:
    if not bool((torch.isfinite(value) & (value >= 0)).all()):
        raise ValueError(f"{name} must be finite and nonnegative.")


def _broadcast(value: torch.Tensor, observed: torch.Tensor, name: str) -> torch.Tensor:
    try:
        return torch.broadcast_to(value, observed.shape)
    except RuntimeError as exc:
        raise ValueError(f"{name} must broadcast to the measurement layout.") from exc


def known_background(
    background: TensorType | float, measurement: torch.Tensor, mask: torch.Tensor | None = None,
) -> torch.Tensor:
    if isinstance(background, Real):
        value = measurement.new_tensor(float(background))
    else:
        value = real_tensor(background, "Background").detach().to(measurement)
    if mask is not None:
        value = torch.where(mask, _broadcast(value, measurement, "Background"), 0.0)
    require_nonnegative(value, "Background")
    return _broadcast(value, measurement, "Background")


def poisson_mlem(
    transport: Callable[..., torch.Tensor],
    observed: torch.Tensor,
    estimate: torch.Tensor,
    background: TensorType | float,
    iterations: int,
    *,
    valid_mask: TensorType | None,
    measurement_shape: tuple[int, ...],
    sensitivity: torch.Tensor | None = None,
) -> torch.Tensor:
    """Use the same acquired bins for the data term and the sensitivity."""
    mask = None
    if valid_mask is not None:
        validity = as_tensor(valid_mask)
        if validity.layout != torch.strided or validity.is_nested or validity.dtype != torch.bool:
            raise TypeError("valid_mask must be a dense Boolean array.")
        mask = _broadcast(validity.to(observed.device), observed, "valid_mask")
        observed = torch.where(mask, observed, 0.0)
    require_nonnegative(observed, "Measurements")
    background = known_background(background, observed, mask)
    if mask is not None:
        sensitivity = transport(mask.to(observed.dtype), transpose=True)
    elif sensitivity is None:
        sensitivity = transport(observed.new_ones(measurement_shape), transpose=True)

    detectable = sensitivity > 0
    estimate = torch.where(detectable, estimate, 0.0)
    normalization = torch.where(detectable, sensitivity, 1.0)
    for iteration in range(iterations):
        predicted = transport(estimate) + background
        if iteration == 0 and bool(((observed > 0) & ~(predicted > 0)).any()):
            raise ValueError("Positive measurements require positive prediction from initial activity or background.")
        positive = predicted > 0
        safe_prediction = torch.where(positive, predicted, 1.0)
        ratio = torch.where(positive, observed / safe_prediction, 0.0)
        estimate = estimate * (transport(ratio, transpose=True) / normalization)
    return estimate
