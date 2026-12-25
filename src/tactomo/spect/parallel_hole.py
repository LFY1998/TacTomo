"""Linear expected counts, Poisson observations, and ML-EM for 2D SPECT."""

from __future__ import annotations

from dataclasses import replace
from numbers import Integral, Real
from typing import Literal, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from ..core import ExecutionConfig, LinearImagingSystem, TensorType
from ..core._linear import MatchedLinearTransform, compressed_rows
from ..core._mlem import poisson_mlem
from ..core.tensors import as_tensor, prepare_tensor, restore_tensor
from ._depth_response import DepthTransport, detector_bin_response, sample_depths
from ._projector import build_system_matrix
from .collimator import ParallelHoleCollimator
from .geometry import ParallelHoleGeometry


def _real_tensor(value: TensorType, name: str) -> torch.Tensor:
    tensor = as_tensor(value)
    if tensor.layout != torch.strided or tensor.is_nested or tensor.is_quantized or tensor.is_complex():
        raise TypeError(f"{name} must be a dense, real, unquantized array.")
    return tensor


def _nonnegative(value: torch.Tensor, name: str) -> None:
    if not bool((torch.isfinite(value) & (value >= 0)).all()):
        raise ValueError(f"{name} must be finite and nonnegative.")


def _fixed_attenuation(attenuation, image_shape, device):
    if attenuation is None:
        return None
    if isinstance(attenuation, Real):
        tensor = torch.full(image_shape, float(attenuation), dtype=torch.float64, device=device)
    else:
        tensor = _real_tensor(attenuation, "Attenuation").detach().to(device=device, dtype=torch.float64)
        if tuple(tensor.shape) != image_shape:
            raise ValueError(f"Attenuation must have shape {image_shape}.")
    _nonnegative(tensor, "Attenuation")
    return tensor


def _fixed_response(response, device):
    if response is None:
        return None
    data = response if isinstance(response, (np.ndarray, torch.Tensor)) else np.asarray(response)
    tensor = _real_tensor(data, "Detector response").detach().to(device=device, dtype=torch.float64)
    if tensor.ndim != 1 or tensor.numel() % 2 == 0:
        raise ValueError("Detector response must be a nonempty, odd-length vector.")
    _nonnegative(tensor, "Detector response")
    maximum = tensor.max()
    if not bool(maximum > 0):
        raise ValueError("Detector response must have positive mass.")
    normalized = tensor / maximum
    return (normalized / normalized.sum()).float().reshape(1, 1, -1)


class ParallelHoleSPECT(LinearImagingSystem[TensorType, TensorType]):
    """Primary-photon 2D parallel-hole SPECT with calibrated detector response.

    Activity is in photon emissions per second per pixel and attenuation is
    in inverse mm. The fixed transport and detector response are assembled on
    the configured device. The activity-to-count operator is linear and
    computed in float32. Torch input gradients are available when enabled.
    """

    @torch.inference_mode(False)
    def __init__(
        self,
        geometry: ParallelHoleGeometry,
        *,
        layout: Literal["HW", "BCHW"] = "BCHW",
        attenuation: TensorType | float | None = None,
        collimator: ParallelHoleCollimator | None = None,
        detector_response: TensorType | Sequence[float] | None = None,
        execution: ExecutionConfig | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(geometry, ParallelHoleGeometry):
            raise TypeError("geometry must be a ParallelHoleGeometry.")
        if not isinstance(layout, str) or layout not in ("HW", "BCHW"):
            raise ValueError("ParallelHoleSPECT layout must be 'HW' or 'BCHW'.")
        if collimator is not None:
            if not isinstance(collimator, ParallelHoleCollimator):
                raise TypeError("collimator must be a ParallelHoleCollimator.")
            if geometry.orbit_radius_mm is None:
                raise ValueError("A depth-dependent collimator requires geometry.orbit_radius_mm.")
        if execution is None:
            execution = ExecutionConfig()
        if not isinstance(execution, ExecutionConfig):
            raise TypeError("execution must be an ExecutionConfig.")

        self._geometry = geometry
        self._layout = layout
        self._execution = execution
        self._collimator = collimator
        device = execution.resolve_device()
        self.register_buffer("_placement", torch.empty(0, dtype=torch.bool, device=device), persistent=False)

        # These are derived acquisition constants. DDP must not replace a
        # rank's acquisition with another rank's geometry and coefficients.
        depths = None if collimator is None else sample_depths(geometry, collimator)
        coefficients = _fixed_attenuation(attenuation, geometry.image_shape, device)
        matrix = build_system_matrix(geometry, coefficients, depths, device=device)
        self._depth_transport = None
        if depths is None:
            self._matrix = matrix
            self._transpose = matrix.transpose(0, 1).coalesce()
        else:
            kernels, origin = detector_bin_response(geometry, collimator, depths, device=device)
            self._depth_transport = DepthTransport(
                compressed_rows(matrix), compressed_rows(matrix.transpose(0, 1).coalesce()), kernels,
                (geometry.n_angles, depths.depth_bins, geometry.rays_per_bin, depths.ideal_bins),
                geometry.image_shape, geometry.n_detectors, origin,
            )
        self._response = _fixed_response(detector_response, device)

    @property
    def geometry(self) -> ParallelHoleGeometry:
        return self._geometry

    @property
    def collimator(self) -> ParallelHoleCollimator | None:
        return self._collimator

    @property
    def layout(self) -> str:
        return self._layout

    @property
    def image_shape(self) -> tuple[int, int]:
        return self.geometry.image_shape

    @property
    def measurement_shape(self) -> tuple[int, int]:
        return self.geometry.measurement_shape

    @property
    def measurement_layout(self) -> str:
        return "AU" if self.layout == "HW" else "BCAU"

    @property
    def device(self) -> torch.device:
        return self._placement.device

    @property
    def execution(self) -> ExecutionConfig:
        return replace(self._execution, device=self.device)

    @torch.inference_mode(False)
    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        device = self.execution.resolve_device()
        if self._depth_transport is None:
            self._matrix = self._matrix.to(device=device)
            self._transpose = self._transpose.to(device=device)
        else:
            self._depth_transport = self._depth_transport.to(device)
        if self._response is not None:
            self._response = self._response.to(device=device)
        return self

    def _prepare(self, data, *, measurement):
        shape = self.measurement_shape if measurement else self.image_shape
        layout = self.measurement_layout if measurement else self.layout
        name = "Measurements" if measurement else "Activity"
        tensor = _real_tensor(data, name)
        if tensor.ndim != len(layout) or tuple(tensor.shape[-2:]) != shape:
            raise ValueError(f"{name} in {layout} layout require trailing shape {shape}, got {tuple(tensor.shape)}.")
        output_device = tensor.device if isinstance(data, torch.Tensor) else self.device
        return prepare_tensor(tensor, self._execution, device=self.device, dtype=torch.float32), output_device

    def _blur(self, data, *, transpose):
        if self._response is None or not data.numel():
            return data
        # conv1d is cross-correlation. Positive offsets in the response place
        # counts into the positive direction along the detector.
        kernel = self._response if transpose else self._response.flip(-1)
        detector_count = self.geometry.n_detectors
        rows = data.reshape(-1, 1, detector_count)
        return F.conv1d(rows, kernel, padding=kernel.shape[-1] // 2).reshape(data.shape)

    def _transport(self, data, *, transpose=False):
        input_shape = self.measurement_shape if transpose else self.image_shape
        output_shape = self.image_shape if transpose else self.measurement_shape
        prefix = data.shape[:-2]
        if not data.numel():
            return data.new_empty((*prefix, *output_shape)) + data.sum()

        # Keep the calibrated sparse matrix and its gradient in float32
        # even when the surrounding model runs under mixed precision.
        with torch.autocast(device_type=data.device.type, enabled=False):
            if transpose:
                data = self._blur(data, transpose=True)
            if self._depth_transport is not None:
                result = MatchedLinearTransform.apply(data, self._depth_transport, transpose)
            else:
                transport = self._transpose if transpose else self._matrix
                flat = data.reshape(-1, transport.shape[1])
                result = torch.sparse.mm(transport, flat.transpose(0, 1)).transpose(0, 1).reshape(*prefix, *output_shape)
            return result if transpose else self._blur(result, transpose=False)

    def _background(self, background, measurement):
        if isinstance(background, Real):
            value = torch.tensor(float(background), device=self.device, dtype=torch.float32)
        else:
            value = _real_tensor(background, "Background").detach().to(device=self.device, dtype=torch.float32)
        try:
            value = torch.broadcast_to(value, measurement.shape)
        except RuntimeError as exc:
            raise ValueError("Background must broadcast to the measurement layout.") from exc
        _nonnegative(value, "Background")
        return value

    def simulate(self, activity: TensorType) -> TensorType:
        """Apply the linear expected-count operator without background."""
        data, device = self._prepare(activity, measurement=False)
        return restore_tensor(self._transport(data), self._execution, device=device)

    def adjoint(self, measurements: TensorType) -> TensorType:
        """Apply the discrete transpose of the expected-count operator."""
        data, device = self._prepare(measurements, measurement=True)
        return restore_tensor(self._transport(data, transpose=True), self._execution, device=device)

    @torch.no_grad()
    def observe(
        self,
        activity: TensorType,
        *,
        background: TensorType | float = 0.0,
        generator: torch.Generator | None = None,
    ) -> TensorType:
        """Draw independent Poisson counts including known background."""
        data, device = self._prepare(activity, measurement=False)
        _nonnegative(data, "Activity")
        expected = self._transport(data)
        rate = expected + self._background(background, expected)
        _nonnegative(rate, "Expected counts")
        return restore_tensor(torch.poisson(rate, generator=generator), self._execution, device=device)

    def reconstruct(
        self,
        measurements: TensorType,
        *,
        iterations: int = 20,
        initial: TensorType | None = None,
        background: TensorType | float = 0.0,
    ) -> TensorType:
        """Run Poisson maximum-likelihood expectation maximization (ML-EM)."""
        if isinstance(iterations, bool) or not isinstance(iterations, Integral) or iterations <= 0:
            raise ValueError("iterations must be a positive integer.")
        observed, device = self._prepare(measurements, measurement=True)
        _nonnegative(observed, "Measurements")
        background = self._background(background, observed)

        image_shape = (*observed.shape[:-2], *self.image_shape)
        if initial is None:
            estimate = observed.new_ones(image_shape)
        else:
            estimate, _ = self._prepare(initial, measurement=False)
            if estimate.shape != image_shape:
                raise ValueError("Initial activity must match the batch and channel shape of the measurements.")
            _nonnegative(estimate, "Initial activity")

        sensitivity = self._transport(observed.new_ones(self.measurement_shape), transpose=True)

        def validate_initial_prediction(predicted):
            if bool(((observed > 0) & (predicted <= 0)).any()):
                raise ValueError("Positive measurements require positive prediction from the initial activity or background.")

        estimate = poisson_mlem(
            self._transport, observed, estimate, background, sensitivity, iterations,
            validate_initial_prediction=validate_initial_prediction,
        )
        return restore_tensor(estimate, self._execution, device=device)
