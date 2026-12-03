"""RF preprocessing and B-mode display for ultrasound."""

import math
from numbers import Real

import torch

from ..core import TensorType
from ..tools import amplitude_to_db
from ._signals import real_trace, rf_envelope, rf_quadrature

__all__ = ["rf_to_iq", "rf_envelope", "rf_to_bmode"]


def rf_to_iq(
    rf: TensorType, *, sample_rate: float, center_frequency: float, time_origin: float = 0.0, axis: int = -1,
) -> TensorType:
    """Demodulate an RF analytic signal to complex I/Q at the same sample rate.

    Frequencies are in Hz. ``time_origin`` is the first sample time in seconds,
    shared across traces. The Hilbert transform uses periodic boundaries.
    No low-pass filtering or decimation is applied. NumPy arrays and PyTorch
    tensors keep their shape, and tensors keep their device and gradients.
    """
    if any(isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value)
           for value in (sample_rate, center_frequency, time_origin)):
        raise ValueError("sample_rate, center_frequency and time_origin must be finite real scalars.")
    if sample_rate <= 0 or not 0 <= center_frequency < sample_rate / 2:
        raise ValueError("sample_rate must be positive and center_frequency in [0, sample_rate / 2).")
    initial_cycles = float(center_frequency) * float(time_origin)
    if not math.isfinite(initial_cycles):
        raise ValueError("The carrier phase at time_origin must be finite.")

    data, axis = real_trace(rf, axis)
    if data.numel():
        length = data.shape[axis]
        samples = torch.arange(length, device=data.device, dtype=torch.float64)
        cycles = samples * (center_frequency / sample_rate) + math.remainder(initial_cycles, 1.0)
        phase = (-math.tau * cycles.remainder(1.0)).to(dtype=data.dtype)
        shape = [1] * data.ndim
        shape[axis] = length
        carrier = torch.polar(torch.ones_like(phase), phase).reshape(shape)
        iq = torch.complex(data, rf_quadrature(data, axis)) * carrier
    else:
        iq = torch.complex(data, torch.zeros_like(data))
    return iq if isinstance(rf, torch.Tensor) else iq.numpy()


def rf_to_bmode(
    rf: TensorType, *, axis: int = -2, dynamic_range_db: float = 60.0, reference: float | None = None,
) -> TensorType:
    """Return a log-compressed B-mode image from real beamformed RF.

    The default depth axis is -2 for HW or BCHW. The output is in decibels,
    clipped to [-dynamic_range_db, 0]. The reference is a linear amplitude.
    """
    return amplitude_to_db(rf_envelope(rf, axis=axis), dynamic_range_db=dynamic_range_db, reference=reference)
