"""Linear expected counts, Poisson observations, and ML-EM for 2D SPECT."""

from __future__ import annotations

from dataclasses import replace
from numbers import Integral, Real
from typing import Literal, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from ..core import ExecutionConfig, TensorLinearSystem, TensorType
from ..core._linear import MatchedLinearTransform, SparseMatrixPair, compressed_rows
from ..core._mlem import known_background, poisson_mlem, real_tensor, require_nonnegative
from ..core.tensors import restore_tensor
from ._depth_response import DepthTransport, detector_bin_response, sample_depths
from ._projector import build_system_matrix
from .collimator import ParallelHoleCollimator
from .geometry import ParallelHoleGeometry


def _fixed_attenuation(attenuation, image_shape, device):
    if attenuation is None:
        return None
    if isinstance(attenuation, Real):
        tensor = torch.full(image_shape, float(attenuation), dtype=torch.float64, device=device)
    else:
        tensor = real_tensor(attenuation, "Attenuation").detach().to(device=device, dtype=torch.float64)
        if tuple(tensor.shape) != image_shape:
            raise ValueError(f"Attenuation must have shape {image_shape}.")
    require_nonnegative(tensor, "Attenuation")
    return tensor


def _fixed_response(response, device):
    if response is None:
        return None
    data = response if isinstance(response, (np.ndarray, torch.Tensor)) else np.asarray(response)
    tensor = real_tensor(data, "Detector response").detach().to(device=device, dtype=torch.float64)
    if tensor.ndim != 1 or tensor.numel() % 2 == 0:
        raise ValueError("Detector response must be a nonempty, odd-length vector.")
    require_nonnegative(tensor, "Detector response")
    maximum = tensor.max()
    if not bool(maximum > 0):
        raise ValueError("Detector response must have positive mass.")
    normalized = tensor / maximum
    return (normalized / normalized.sum()).float().reshape(1, 1, -1)


class ParallelHoleSPECT(TensorLinearSystem):
    """Primary-photon 2D parallel-hole SPECT with calibrated detector response.

    Activity is in photon emissions per second per pixel and attenuation is
    in inverse mm. The fixed transport and detector response are assembled on
    the configured device. The activity-to-count operator is linear and
    computed in float32. Torch input gradients are available when enabled.
    """

    supports_cuda_graph = True
    _fixed_dtype = torch.float32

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
        if depths is None:
            self._operator = SparseMatrixPair.from_coalesced(matrix)
        else:
            kernels, origin = detector_bin_response(geometry, collimator, depths, device=device)
            self._operator = DepthTransport(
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
        self._operator = self._operator.to(device)
        if self._response is not None:
            self._response = self._response.to(device=device)
        return self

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
            if self.collimator is not None:
                result = MatchedLinearTransform.apply(data, self._operator, transpose)
            else:
                result = MatchedLinearTransform.apply(data.flatten(-2), self._operator, transpose)
                result = result.reshape(*prefix, *output_shape)
            return result if transpose else self._blur(result, transpose=False)

    def simulate(self, activity: TensorType) -> TensorType:
        """Apply the linear expected-count operator without background."""
        data, device = self.prepare_input(activity, name="Activity")
        return restore_tensor(self._transport(data), self._execution, device=device)

    def adjoint(self, measurements: TensorType) -> TensorType:
        """Apply the discrete transpose of the expected-count operator."""
        data, device = self.prepare_input(measurements, measurement=True)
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
        data, device = self.prepare_input(activity, name="Activity")
        require_nonnegative(data, "Activity")
        expected = self._transport(data)
        rate = expected + known_background(background, expected)
        require_nonnegative(rate, "Expected counts")
        return restore_tensor(torch.poisson(rate, generator=generator), self._execution, device=device)

    def reconstruct(
        self,
        measurements: TensorType,
        *,
        iterations: int = 20,
        initial: TensorType | None = None,
        background: TensorType | float = 0.0,
        valid_mask: TensorType | None = None,
    ) -> TensorType:
        """Reconstruct nonnegative activity by Poisson ML-EM.

        The optional Boolean ``valid_mask`` broadcasts to the measurement layout.
        False bins contribute neither counts nor sensitivity. Measured zeros
        should remain True. Missing counts and background may contain NaN.
        """
        if isinstance(iterations, bool) or not isinstance(iterations, Integral) or iterations <= 0:
            raise ValueError("iterations must be a positive integer.")
        observed, device = self.prepare_input(measurements, measurement=True)

        image_shape = (*observed.shape[:-2], *self.image_shape)
        if initial is None:
            estimate = observed.new_ones(image_shape)
        else:
            estimate, _ = self.prepare_input(initial, name="Activity")
            if estimate.shape != image_shape:
                raise ValueError("Initial activity must match the batch and channel shape of the measurements.")
            require_nonnegative(estimate, "Initial activity")

        estimate = poisson_mlem(
            self._transport, observed, estimate, background, iterations,
            valid_mask=valid_mask, measurement_shape=self.measurement_shape,
        )
        return restore_tensor(estimate, self._execution, device=device)
