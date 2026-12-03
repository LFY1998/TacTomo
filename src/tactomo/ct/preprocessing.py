"""Convert detector measurements into inputs for CT reconstruction."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real

import numpy as np
import torch

from tactomo.core import TensorType
from tactomo.core.tensors import as_tensor


@dataclass(frozen=True)
class FlatFieldCalibration:
    """Measured open-beam and dark references in detector readout units.

    Both fields broadcast to the complete measurement layout. The flat
    includes the dark signal. For repeated exposures, pass averaged references.
    """

    flat: TensorType | float
    dark: TensorType | float = 0.0


def _as_tensor(values: TensorType | float, *, dtype=None) -> torch.Tensor:
    if isinstance(values, Real):
        return torch.as_tensor(values, dtype=dtype)
    result = as_tensor(values)
    if result.is_complex():
        raise TypeError("Detector measurements and calibration must be real-valued.")
    return result


def _intensity_fields(measured, *, flat, dark, active=None):
    dtype = torch.float64 if measured.dtype == torch.float64 else torch.float32
    dark_field = _as_tensor(dark, dtype=dtype).to(device=measured.device, dtype=dtype)
    flat_field = _as_tensor(flat, dtype=dtype).to(device=measured.device, dtype=dtype)
    try:
        shape = torch.broadcast_shapes(measured.shape, flat_field.shape, dark_field.shape)
    except RuntimeError as exc:
        raise ValueError("Flat and dark fields must broadcast to the intensity shape.") from exc
    if shape != measured.shape:
        raise ValueError("Flat and dark fields must broadcast without adding intensity axes.")
    reference = flat_field - dark_field
    valid = torch.isfinite(reference) & (reference > 0)
    if not bool(valid.all()):
        if active is None or not bool((valid | ~active).all()):
            raise ValueError("The flat field minus the dark field must be positive and finite on fitted rays.")
        reference = torch.where(valid, reference, 1.0)
    return reference, dark_field


def _normalized_intensity(measured, *, flat, dark, active=None):
    reference, dark_field = _intensity_fields(measured, flat=flat, dark=dark, active=active)
    normalized = (measured.to(dtype=reference.dtype) - dark_field) / reference
    return normalized if active is None else torch.where(active, normalized, 0.0)


def intensity_to_line_integrals(
    intensity: TensorType,
    *,
    flat: TensorType | float,
    dark: TensorType | float = 0.0,
    minimum_transmission: float = 1e-6,
) -> TensorType:
    """Flat/dark correct intensities and apply the negative natural logarithm.

    Calibration arrays broadcast against the existing intensity axes. Measured
    transmission is floored before taking the logarithm. The result preserves
    the intensity shape and array type, and preserves Torch autograd.
    """
    if not isinstance(intensity, (np.ndarray, torch.Tensor)):
        raise TypeError("intensity must be a NumPy array or a PyTorch tensor.")
    measured = _as_tensor(intensity)
    dtype = torch.float64 if measured.dtype == torch.float64 else torch.float32
    if (
        isinstance(minimum_transmission, bool)
        or not isinstance(minimum_transmission, Real)
        or not torch.finfo(dtype).tiny <= minimum_transmission <= 1.0
        or not math.isfinite(minimum_transmission)
    ):
        raise ValueError("minimum_transmission must be positive, representable, and at most 1.")

    transmission = _normalized_intensity(measured, flat=flat, dark=dark)
    projections = -transmission.clamp_min(float(minimum_transmission)).log()
    return projections.detach().numpy() if isinstance(intensity, np.ndarray) else projections
