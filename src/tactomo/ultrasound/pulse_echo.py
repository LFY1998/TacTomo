"""Weak-scattering RF pulse echoes and matched-pulse delay-and-sum."""

from __future__ import annotations

from dataclasses import replace
from typing import Literal, Sequence

import torch
import torch.nn.functional as F

from ..core import ExecutionConfig, LinearImagingSystem, TensorType
from ..core.tensors import prepare_tensor, restore_tensor
from ._delays import build_delay_operator
from ._signals import dense_real, fixed_pulse
from .geometry import PulseEchoGeometry, _finite


class PulseEchoUltrasound(LinearImagingSystem[TensorType, TensorType]):
    """2D primary echo RF model for fixed, homogeneous propagation.

    Each image coefficient is the relative reflectivity of a point at that
    pixel's center. For every transmit/receive pair, the coefficient scales
    the effective pulse shifted by the two-way travel time. Delays use
    linear interpolation between time samples.
    """

    @torch.inference_mode(False)
    def __init__(
        self,
        geometry: PulseEchoGeometry,
        pulse: TensorType | Sequence[float],
        *,
        pulse_start: float = 0.0,
        layout: Literal["HW", "BCHW"] = "BCHW",
        execution: ExecutionConfig | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(geometry, PulseEchoGeometry):
            raise TypeError("geometry must be a PulseEchoGeometry.")
        if not isinstance(layout, str) or layout not in ("HW", "BCHW"):
            raise ValueError("PulseEchoUltrasound layout must be 'HW' or 'BCHW'.")
        if execution is None:
            execution = ExecutionConfig()
        if not isinstance(execution, ExecutionConfig):
            raise TypeError("execution must be an ExecutionConfig.")

        self._geometry = geometry
        self._layout = layout
        self._execution = execution
        pulse_start = _finite("pulse_start", pulse_start)
        waveform = fixed_pulse(pulse)
        device = execution.resolve_device()
        self.register_buffer("_placement", torch.empty(0, dtype=torch.bool, device=device), persistent=False)

        transport, energy = build_delay_operator(geometry, waveform.double().numpy(), pulse_start)
        # The delay tables and waveform are fixed for this acquisition and
        # should not be replaced by DDP buffer synchronization.
        self._delays = transport.to(device)
        self._delays_transpose = self._delays.transpose(0, 1).coalesce()
        self._pulse = waveform.flip(0).reshape(1, 1, -1).to(device)
        self._energy = energy.to(device)

    @property
    def geometry(self) -> PulseEchoGeometry:
        return self._geometry

    @property
    def layout(self) -> str:
        return self._layout

    @property
    def image_shape(self) -> tuple[int, int]:
        return self.geometry.image_shape

    @property
    def measurement_layout(self) -> str:
        return "TRS" if self.layout == "HW" else "BCTRS"

    @property
    def measurement_shape(self) -> tuple[int, int, int]:
        return self.geometry.measurement_shape

    @property
    def execution(self) -> ExecutionConfig:
        return replace(self._execution, device=self.device)

    @property
    def device(self) -> torch.device:
        return self._placement.device

    @torch.inference_mode(False)
    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        device = self.execution.resolve_device()
        self._delays = self._delays.to(device=device)
        self._delays_transpose = self._delays_transpose.to(device=device)
        self._pulse = self._pulse.to(device=device)
        self._energy = self._energy.to(device=device)
        return self

    def _prepare(self, data, *, measurement):
        shape = self.measurement_shape if measurement else self.image_shape
        layout = self.measurement_layout if measurement else self.layout
        name = "RF measurements" if measurement else "Reflectivity"
        tensor = dense_real(data, name)
        if tensor.ndim != len(layout) or tuple(tensor.shape[-len(shape):]) != shape:
            raise ValueError(f"{name} in {layout} layout require trailing shape {shape}, got {tuple(tensor.shape)}.")
        output_device = tensor.device if isinstance(data, torch.Tensor) else self.device
        return prepare_tensor(tensor, self._execution, device=self.device, dtype=torch.float32), output_device

    def _transport(self, data, *, transpose):
        n_tx, n_rx, samples = self.measurement_shape
        height, width = self.image_shape
        extended = samples + self._pulse.shape[-1] - 1
        prefix = data.shape[:-3] if transpose else data.shape[:-2]
        output_shape = self.image_shape if transpose else self.measurement_shape
        if not data.numel():
            return data.new_empty((*prefix, *output_shape)) + data.sum()

        # Sparse matmul and the RF filter share an FP32 numerical contract.
        with torch.autocast(device_type=data.device.type, enabled=False):
            if transpose:
                rows = data.reshape(-1, 1, samples)
                correlated = F.conv_transpose1d(rows, self._pulse).reshape(-1, n_tx * n_rx * extended)
                result = torch.sparse.mm(self._delays_transpose, correlated.transpose(0, 1)).transpose(0, 1)
            else:
                flat = data.reshape(-1, height * width)
                impulses = torch.sparse.mm(self._delays, flat.transpose(0, 1)).transpose(0, 1)
                result = F.conv1d(impulses.reshape(-1, 1, extended), self._pulse)
            return result.reshape(*prefix, *output_shape)

    def simulate(self, reflectivity: TensorType) -> TensorType:
        """Sum the fractionally delayed pulse echoes at every element pair."""
        data, output_device = self._prepare(reflectivity, measurement=False)
        rf = self._transport(data, transpose=False)
        return restore_tensor(rf, self._execution, device=output_device)

    def adjoint(self, measurements: TensorType) -> TensorType:
        """Apply the matched pulse filter and the transpose of delay interpolation."""
        data, output_device = self._prepare(measurements, measurement=True)
        image = self._transport(data, transpose=True)
        return restore_tensor(image, self._execution, device=output_device)

    def reconstruct(self, measurements: TensorType) -> TensorType:
        """Normalize matched-pulse delay-and-sum by each pixel's RF response energy."""
        data, output_device = self._prepare(measurements, measurement=True)
        image = self._transport(data, transpose=True)
        visible = self._energy > 0
        safe_energy = torch.where(visible, self._energy, 1.0)
        reflectivity = torch.where(visible, image / safe_energy, 0.0)
        return restore_tensor(reflectivity, self._execution, device=output_device)
