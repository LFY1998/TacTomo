"""Quality metrics for images, volumes, and complex-valued measurements."""

from __future__ import annotations

import math
from numbers import Real

import torch

from ..core import TensorType
from ..core.tensors import as_tensor


def _rmse(reference: TensorType, estimate: TensorType) -> tuple[torch.Tensor, bool]:
    truth = as_tensor(reference)
    result = as_tensor(estimate)
    truth_is_tensor = isinstance(reference, torch.Tensor)
    estimate_is_tensor = isinstance(estimate, torch.Tensor)
    if any(tensor.layout != torch.strided or tensor.is_nested or tensor.is_quantized for tensor in (truth, result)):
        raise TypeError("Quality metrics require dense, unquantized arrays.")
    if truth.shape != result.shape or truth.numel() == 0:
        raise ValueError("Quality metrics require equal, nonempty shapes.")
    if truth_is_tensor and estimate_is_tensor and truth.device != result.device:
        raise ValueError("Move reference and estimate tensors to the same device before comparison.")

    device = truth.device if truth_is_tensor else result.device
    double_precision = {torch.float64, torch.complex128}
    use_double = truth.dtype in double_precision or result.dtype in double_precision
    if truth.is_complex() or result.is_complex():
        dtype = torch.complex128 if use_double else torch.complex64
    else:
        dtype = torch.float64 if use_double else torch.float32
    error = result.to(device=device, dtype=dtype) - truth.to(device=device, dtype=dtype)
    return error.abs().square().mean().sqrt(), truth_is_tensor or estimate_is_tensor


def rmse(reference: TensorType, estimate: TensorType) -> torch.Tensor | float:
    """Compute root mean square error using squared magnitudes for complex arrays.

    Two NumPy arrays give a Python float. If either input is a Torch tensor,
    the result is a scalar Torch tensor on the same device.
    """
    value, torch_output = _rmse(reference, estimate)
    return value if torch_output else value.item()


def psnr(reference: TensorType, estimate: TensorType, *, data_range: float) -> torch.Tensor | float:
    """Compute peak signal-to-noise ratio in dB for an explicit intensity range."""
    if (
        isinstance(data_range, bool)
        or not isinstance(data_range, Real)
        or not math.isfinite(data_range)
        or data_range <= 0
    ):
        raise ValueError("data_range must be a positive, finite number.")
    error, torch_output = _rmse(reference, estimate)
    value = 20.0 * (math.log10(data_range) - error.log10())
    return value if torch_output else value.item()
