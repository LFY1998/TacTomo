"""Quality metrics for images, volumes, and complex-valued measurements."""

from __future__ import annotations

import math
from numbers import Real

import torch

from ..core import TensorType
from ..core.tensors import as_tensor


def _count_parts(value: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor | float]:
    """Represent a 64-bit integer by its rounded double and the lost low bits."""
    if value.dtype not in (torch.int64, torch.uint64):
        return value.to(dtype), 0.0
    signed = value.to(torch.int64)
    high = signed >> 32
    if value.dtype == torch.uint64:
        high = high & 0xffffffff
    high = high.double() * 2**32
    low = (signed & 0xffffffff).double()
    rounded = high + low
    return rounded, low - (rounded - high)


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
    use_double = any(
        value.dtype in double_precision or (
            not value.is_floating_point() and not value.is_complex() and value.element_size() >= 4
        )
        for value in (truth, result)
    )
    if truth.is_complex() or result.is_complex():
        dtype = torch.complex128 if use_double else torch.complex64
    else:
        dtype = torch.float64 if use_double else torch.float32
    denominator = math.sqrt(truth.numel())
    if any(value.dtype in (torch.int64, torch.uint64) for value in (truth, result)):
        result, result_tail = _count_parts(result.to(device), dtype)
        truth, truth_tail = _count_parts(truth.to(device), dtype)
        error = (result - truth) + (result_tail - truth_tail)
    else:
        truth = truth.to(device=device, dtype=dtype)
        result = result.to(device=device, dtype=dtype)
        # Opposite signs can overflow subtraction despite a representable RMS.
        largest = torch.maximum(truth.detach().abs().amax(), result.detach().abs().amax())
        factor = 1 - 0.5 * (largest > torch.finfo(dtype).max / 2).to(largest.dtype)
        error = result * factor - truth * factor
        denominator = denominator * factor

    # Use a pairwise sum for large volumes. Guard the square root itself to
    # give exact matches a zero subgradient, also in backward and forward AD.
    components = torch.view_as_real(error) if error.is_complex() else error
    peak = components.detach().abs().amax()
    scale = torch.where(peak.isfinite(), peak.clamp_min(torch.finfo(peak.dtype).tiny), 1.0)
    energy = (components / scale).square().sum()
    perfect = energy == 0
    norm = torch.where(perfect, 0.0, torch.where(perfect, 1.0, energy).sqrt())
    return (norm / denominator) * scale, truth_is_tensor or estimate_is_tensor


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
    perfect = error == 0
    value = 20.0 * (math.log10(data_range) - torch.where(perfect, 1.0, error).log10())
    value = torch.where(perfect, math.inf, value)
    return value if torch_output else value.item()
