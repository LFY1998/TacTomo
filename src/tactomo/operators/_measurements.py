"""Measurement-space sampling and fixed diagonal transforms."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from numbers import Integral
from string import ascii_letters

import torch

from ..core import ExecutionConfig, TensorLinearSystem, TensorType
from ..core.tensors import as_tensor

from ._composition import _Composition, _require_system, compose


class _MeasurementTransform(TensorLinearSystem):
    calibration_buffers = ("calibration",)

    def __init__(self, system: TensorLinearSystem):
        super().__init__()
        spec = system.measurement_spec
        self.layout = self.measurement_layout = spec.layout
        self.image_shape = self.measurement_shape = spec.shape
        self.is_complex = spec.is_complex
        self._execution = system.execution

    @property
    def device(self) -> torch.device:
        return self.calibration.device

    @property
    def execution(self) -> ExecutionConfig:
        return replace(self._execution, device=self.device)


class _Selection(_MeasurementTransform):
    supports_cuda_graph = True

    @torch.inference_mode(False)
    def __init__(self, system, indices, axis):
        super().__init__(system)
        if isinstance(indices, Sequence) and not isinstance(indices, (str, bytes)):
            if any(isinstance(item, bool) or not isinstance(item, Integral) for item in indices):
                raise TypeError("indices must contain integers.")
            indices = torch.as_tensor(indices, dtype=torch.long)
        index = as_tensor(indices)
        if (
            index.layout != torch.strided or index.is_nested or index.is_quantized
            or index.ndim != 1 or index.dtype == torch.bool or index.is_floating_point() or index.is_complex()
        ):
            raise TypeError("indices must be a one-dimensional dense integer array.")
        if not index.numel():
            raise ValueError("indices must contain at least one sample.")
        index = index.detach().to(device=system.device, dtype=torch.long, copy=True)
        self._axis = axis
        if axis is None:
            self._dimension = -1
            size = math.prod(self.image_shape)
            prefix = self.image_spec.batch_axes
            label = next(letter for letter in "N" + ascii_letters if letter not in prefix)
            self.measurement_layout = prefix + label
            self.measurement_shape = (index.numel(),)
        else:
            axes = self.image_spec.sample_axes
            if not isinstance(axis, str) or len(axis) != 1 or axis not in axes:
                raise ValueError(f"axis must be a named measurement axis from {axes!r}.")
            self._dimension = axes.index(axis) - len(axes)
            size = self.image_shape[self._dimension]
            shape = list(self.image_shape)
            shape[self._dimension] = index.numel()
            self.measurement_shape = tuple(shape)
        if bool(((index < 0) | (index >= size)).any()):
            raise ValueError(f"indices must be in [0, {size}).")
        self.register_buffer("calibration", index)

    def _apply_to_source(self, source, data, *, transpose):
        if self._axis is None:
            return None
        return source._apply_selection(data, self._axis, self.calibration, transpose=transpose)

    def simulate(self, image):
        if self._axis is None:
            image = image.flatten(-len(self.image_shape))
        return image.index_select(self._dimension, self.calibration)

    def adjoint(self, measurements):
        prefix = measurements.shape[:-len(self.measurement_shape)]
        result = measurements.new_zeros((*prefix, *self.image_shape))
        destination = result.flatten(-len(self.image_shape)) if self._axis is None else result
        # Duplicate samples are separate equations and all contribute.
        destination.index_add_(self._dimension, self.calibration, measurements)
        return result


class _Weighting(_MeasurementTransform):
    supports_cuda_graph = True

    @torch.inference_mode(False)
    def __init__(self, system, weights):
        super().__init__(system)
        gains = as_tensor(weights)
        if gains.layout != torch.strided or gains.is_nested or gains.is_quantized:
            raise TypeError("weights must be a dense, unquantized array.")
        if gains.is_complex() and not self.is_complex:
            raise TypeError("A real linear system requires real weights.")
        try:
            torch.broadcast_to(gains, self.image_shape)
        except RuntimeError as exc:
            raise ValueError(f"weights must broadcast to the measurement shape {self.image_shape}.") from exc
        dtype = system.compute_dtype(gains.dtype)
        gains = gains.detach().to(device=system.device, dtype=dtype, copy=True).resolve_conj().resolve_neg()
        if not bool(torch.isfinite(gains).all()):
            raise ValueError("weights must be finite in the compute dtype.")
        # Preserve both components through a surrounding module.to(real_dtype).
        if self.is_complex:
            gains = torch.view_as_real(gains)
        self.register_buffer("calibration", gains.contiguous())

    def compute_dtype(self, input_dtype):
        if self.calibration.dtype == torch.float64:
            return torch.complex128 if self.is_complex else torch.float64
        return super().compute_dtype(input_dtype)

    def _multiply(self, data, *, transpose):
        gains = self.calibration.real.to(dtype=data.real.dtype)
        if self.is_complex:
            gains = torch.view_as_complex(gains.contiguous())
            if transpose:
                gains = gains.conj()
        # Only the fresh product is modified. A masked NaN must not enter
        # either the transformed observation or the adjoint.
        return (data * gains).masked_fill_(gains == 0, 0.0)

    def simulate(self, image):
        return self._multiply(image, transpose=False)

    def adjoint(self, measurements):
        return self._multiply(measurements, transpose=True)


def select_measurements(
    system: TensorLinearSystem, indices: TensorType | Sequence[int], *, axis: str | None = None,
) -> _Composition:
    """Select measurements by a fixed sequence of zero-based indices.

    By default the trailing measurement grid is flattened in row-major order.
    A named acquisition axis such as ``axis="A"`` preserves the other axes.
    Leading batch axes are always independent. Duplicates retain their order
    and contribute additively in the adjoint. A source supporting the named
    axis may evaluate the selection directly. Other cases gather after the
    full simulation. Call ``transform_measurements`` on the result to select
    exactly the same entries from observations.
    """
    _require_system(system)
    return compose(system, _Selection(system, indices, axis))


def weight_measurements(system: TensorLinearSystem, weights: TensorType) -> _Composition:
    """Multiply measurements by fixed gains broadcast over the trailing grid.

    Complex systems support complex gains and use their conjugates for
    the adjoint. Zero gains mask nonfinite data. These are amplitude factors,
    so the corresponding least-squares coefficients are squared magnitudes.
    """
    _require_system(system)
    return compose(system, _Weighting(system, weights))
