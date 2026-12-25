"""Signal preparation and envelope detection for real ultrasound RF."""

from numbers import Integral

import numpy as np
import torch

from ..core import TensorType
from ..core.tensors import as_tensor


def dense_real(value, name):
    tensor = as_tensor(value)
    if tensor.layout != torch.strided or tensor.is_nested or tensor.is_quantized or tensor.is_complex():
        raise TypeError(f"{name} must be a dense, real, unquantized array.")
    return tensor


def fixed_pulse(pulse, device):
    array = pulse if isinstance(pulse, (np.ndarray, torch.Tensor)) else np.asarray(pulse)
    tensor = dense_real(array, "Pulse").detach()
    if tensor.ndim != 1 or not tensor.numel():
        raise ValueError("Pulse must be a nonempty one-dimensional array.")
    tensor = tensor.to(device=device, dtype=torch.float32, copy=True).resolve_neg().contiguous()
    if not bool(torch.isfinite(tensor).all()) or not bool(tensor.any()):
        raise ValueError("Pulse must contain finite samples and at least one nonzero value.")
    return tensor


def rf_quadrature(data, axis):
    length = data.shape[axis]
    spectrum = torch.fft.rfft(data, dim=axis)
    multiplier = data.new_zeros(length // 2 + 1)
    multiplier[1:(length + 1) // 2] = -1
    shape = [1] * data.ndim
    shape[axis] = multiplier.numel()
    return torch.fft.irfft(spectrum * (1j * multiplier.reshape(shape)), n=length, dim=axis)


class ChannelQuadrature:
    """Trace-wise Hilbert transform with bounded FFT work and a skew adjoint."""

    @staticmethod
    def evaluate(data, transpose):
        length = data.shape[-1]
        if not data.numel():
            return torch.empty_like(data)
        rows = data.reshape(-1, length)
        quadrature = torch.empty_like(rows)
        step = max(1, (1 << 21) // length)
        for start in range(0, len(rows), step):
            block = slice(start, start + step)
            transformed = rf_quadrature(rows[block], -1)
            quadrature[block] = transformed.neg_() if transpose else transformed
        return quadrature.reshape(data.shape)


def real_trace(rf, axis):
    data = dense_real(rf, "RF signal")
    if isinstance(axis, bool) or not isinstance(axis, Integral) or not -data.ndim <= axis < data.ndim:
        raise ValueError("axis must be an integer indexing an RF dimension.")
    axis = int(axis) % data.ndim
    if not data.shape[axis]:
        raise ValueError("The RF sample axis must contain at least one sample.")
    if data.dtype != torch.float64:
        data = data.to(dtype=torch.float32)
    return data, axis


def rf_envelope(rf: TensorType, *, axis: int = -2) -> TensorType:
    """Return the analytic-signal magnitude along the depth or sample axis.

    The default is the depth axis of a beamformed HW or BCHW image. Use
    ``axis=-1`` for the fast-time axis of channel data. Tensor inputs keep
    their device and autograd graph. The FFT uses periodic boundaries.
    """
    data, axis = real_trace(rf, axis)
    if data.numel():
        result = torch.complex(data, rf_quadrature(data, axis)).abs()
    else:
        result = data.abs()
    return result if isinstance(rf, torch.Tensor) else result.numpy()
