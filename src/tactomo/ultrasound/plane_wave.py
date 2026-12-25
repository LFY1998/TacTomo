"""Weak-scattering plane-wave RF, matched adjoint and coherent compounding."""

from __future__ import annotations

from dataclasses import replace
from typing import Literal, Sequence

import torch
import torch.nn.functional as F

from ..core import ExecutionConfig, LinearImagingSystem, TensorType
from ..core._linear import MatchedLinearTransform
from ..core.tensors import prepare_tensor, restore_tensor
from ._plane_wave_delays import PlaneWaveCoordinates, PlaneWaveDelay, pulse_energy_coefficients
from ._signals import ChannelQuadrature, dense_real, fixed_pulse
from .geometry import PlaneWaveGeometry, _finite


class _PlaneWaveRF:
    def __init__(self, coordinates, pulse, pulse_start):
        self.delay = PlaneWaveDelay(coordinates, pulse_start=pulse_start, padding=pulse.numel() - 1)
        self.samples = coordinates.samples
        self.unit_pulse = pulse.numel() == 1 and pulse.item() == 1.0
        self.pulse = pulse.flip(0).reshape(1, 1, -1).to(coordinates.device)

    def _filter(self, traces, transpose):
        if self.unit_pulse:
            return traces
        taps = self.pulse.shape[-1]
        if taps == 1:
            return traces * self.pulse.reshape(())
        length = self.delay.samples if transpose else self.samples
        if not traces.numel():
            return traces.new_empty((*traces.shape[:-1], length))
        rows = traces.reshape(-1, 1, traces.shape[-1])
        result = traces.new_empty((rows.shape[0], 1, length))
        # Give the filter a bounded input tile even when channel data is large.
        step = max(1, (1 << 20) // (max(length, rows.shape[-1]) * taps))
        filter_rows = F.conv_transpose1d if transpose else F.conv1d
        for start in range(0, len(rows), step):
            block = slice(start, start + step)
            result[block] = filter_rows(rows[block], self.pulse)
        return result.reshape(*traces.shape[:-1], length)

    def evaluate(self, data, transpose):
        with torch.autocast(device_type=data.device.type, enabled=False):
            if self.pulse.is_cuda and not self.unit_pulse:
                self.pulse.record_stream(torch.cuda.current_stream(self.pulse.device))
            if transpose:
                return self.delay.evaluate(self._filter(data, True), True)
            return self._filter(self.delay.evaluate(data, False), False)


class PlaneWaveUltrasound(LinearImagingSystem[TensorType, TensorType]):
    """Two-dimensional homogeneous plane-wave RF and delay-and-sum imaging.

    The simulator sums shifted effective RF pulses from point scatterers.
    ``adjoint`` uses the same pulse and recording window. ``beamform``
    operates directly on channel RF using an optional dynamic aperture.
    """

    @torch.inference_mode(False)
    def __init__(
        self,
        geometry: PlaneWaveGeometry,
        pulse: TensorType | Sequence[float] = (1.0,),
        *,
        pulse_start: float = 0.0,
        layout: Literal["HW", "BCHW"] = "BCHW",
        execution: ExecutionConfig | None = None,
    ):
        super().__init__()
        if not isinstance(geometry, PlaneWaveGeometry):
            raise TypeError("geometry must be a PlaneWaveGeometry.")
        if not isinstance(layout, str) or layout not in ("HW", "BCHW"):
            raise ValueError("PlaneWaveUltrasound layout must be 'HW' or 'BCHW'.")
        if execution is None:
            execution = ExecutionConfig()
        if not isinstance(execution, ExecutionConfig):
            raise TypeError("execution must be an ExecutionConfig.")
        self._geometry = geometry
        self._layout = layout
        self._execution = execution
        self._pulse_start = _finite("pulse_start", pulse_start)
        device = execution.resolve_device()
        self._pulse = fixed_pulse(pulse, device)
        self.register_buffer("_placement", torch.empty(0, dtype=torch.bool, device=device), persistent=False)
        self._place_operators()

    @property
    def geometry(self) -> PlaneWaveGeometry:
        return self._geometry

    @property
    def layout(self) -> str:
        return self._layout

    @property
    def image_shape(self) -> tuple[int, int]:
        return self.geometry.image_shape

    @property
    def measurement_shape(self) -> tuple[int, int, int]:
        return self.geometry.measurement_shape

    @property
    def measurement_layout(self) -> str:
        return "TRS" if self.layout == "HW" else "BCTRS"

    @property
    def execution(self) -> ExecutionConfig:
        return replace(self._execution, device=self.device)

    @property
    def device(self) -> torch.device:
        return self._placement.device

    def _place_operators(self):
        self.execution.resolve_device()
        self._pulse = self._pulse.to(self.device)
        self._coordinates = PlaneWaveCoordinates(self.geometry, self.device)
        self._operator = _PlaneWaveRF(self._coordinates, self._pulse, self._pulse_start)
        self._energy = None

    @torch.inference_mode(False)
    def _apply(self, fn, recurse=True):
        previous = self.device
        super()._apply(fn, recurse=recurse)
        if self.device != previous:
            self._place_operators()
        return self

    @torch.inference_mode(False)
    @torch.no_grad()
    def _response_energy(self):
        energy = self._energy
        if energy is None:
            coefficients = pulse_energy_coefficients(self._pulse, self.geometry.n_samples)
            full_precision = self._operator.delay.echo_energy(coefficients)
            energy = full_precision.float()
            # The scalar range check also waits for conversion before caching.
            if bool((full_precision > torch.finfo(torch.float32).max).any()):
                raise ValueError("Matched response energy exceeds float32 range. Rescale the pulse.")
            self._energy = energy
        if energy.is_cuda:
            energy.record_stream(torch.cuda.current_stream(energy.device))
        return energy

    def _prepare(self, data, *, measurement):
        shape = self.measurement_shape if measurement else self.image_shape
        layout = self.measurement_layout if measurement else self.layout
        name = "RF measurements" if measurement else "Reflectivity"
        tensor = dense_real(data, name)
        if tensor.ndim != len(layout) or tuple(tensor.shape[-len(shape):]) != shape:
            raise ValueError(f"{name} in {layout} layout requires trailing shape {shape}, got {tuple(tensor.shape)}.")
        output_device = tensor.device if isinstance(data, torch.Tensor) else self.device
        return prepare_tensor(tensor, self._execution, device=self.device, dtype=torch.float32), output_device

    def simulate(self, reflectivity: TensorType) -> TensorType:
        """Sum delayed pulse echoes into one trace per transmit and receiver."""
        data, output_device = self._prepare(reflectivity, measurement=False)
        rf = MatchedLinearTransform.apply(data, self._operator, False)
        return restore_tensor(rf, self._execution, device=output_device)

    def adjoint(self, measurements: TensorType) -> TensorType:
        """Apply the exact transpose of the sampled pulse and delay operator."""
        data, output_device = self._prepare(measurements, measurement=True)
        image = MatchedLinearTransform.apply(data, self._operator, True)
        return restore_tensor(image, self._execution, device=output_device)

    def reconstruct(self, measurements: TensorType) -> TensorType:
        """Normalize the matched adjoint by each pixel's recorded echo energy."""
        data, output_device = self._prepare(measurements, measurement=True)
        image = MatchedLinearTransform.apply(data, self._operator, True)
        if image.numel():
            energy = self._response_energy()
            visible = energy > 0
            image = torch.where(visible, image / torch.where(visible, energy, 1.0), 0.0)
        return restore_tensor(image, self._execution, device=output_device)

    def beamform(
        self,
        measurements: TensorType,
        *,
        receive_f_number: float | None = None,
        receive_window: Literal["boxcar", "hann", "tukey25"] = "boxcar",
        envelope: bool = False,
        normalize: bool = True,
    ) -> TensorType:
        """Coherently combine linearly interpolated traces with live-weight normalization.

        The optional dynamic receive aperture has half width depth/(2 F#).
        With ``envelope=True``, delay both components of the channel-wise
        analytic signals and return their compounded magnitude.
        """
        if receive_f_number is not None:
            receive_f_number = _finite("receive_f_number", receive_f_number, positive=True)
        if not isinstance(receive_window, str) or receive_window not in ("boxcar", "hann", "tukey25"):
            raise ValueError("receive_window must be 'boxcar', 'hann', or 'tukey25'.")
        if receive_window != "boxcar" and receive_f_number is None:
            raise ValueError(f"receive_window={receive_window!r} requires a receive_f_number.")
        if not isinstance(envelope, bool):
            raise TypeError("envelope must be a bool.")
        if not isinstance(normalize, bool):
            raise TypeError("normalize must be a bool.")
        data, output_device = self._prepare(measurements, measurement=True)
        delay = PlaneWaveDelay(
            self._coordinates, normalize=normalize, f_number=receive_f_number, window=receive_window,
        )
        image = MatchedLinearTransform.apply(data, delay, True)
        if envelope and data.numel():
            trace_quadrature = MatchedLinearTransform.apply(data, ChannelQuadrature, False)
            quadrature = MatchedLinearTransform.apply(trace_quadrature, delay, True)
            image = torch.complex(image, quadrature).abs()
        return restore_tensor(image, self._execution, device=output_device)
