"""Expected counts, Poisson observations, and ML-EM for ring PET."""

from __future__ import annotations

from dataclasses import dataclass, replace
from numbers import Integral, Real
from typing import Literal, Sequence

import numpy as np
import torch

from ..core import ExecutionConfig, LinearImagingSystem, TensorType
from ..core._linear import MatchedLinearTransform, compressed_rows
from ..core._mlem import poisson_mlem
from ..core.tensors import as_tensor, prepare_tensor, restore_tensor
from ._projector import build_system_matrix
from .geometry import RingGeometry
from .tof import PETTimeOfFlight


def _real_tensor(value, name):
    tensor = as_tensor(value)
    if tensor.layout != torch.strided or tensor.is_nested or tensor.is_quantized or tensor.is_complex():
        raise TypeError(f"{name} must be a dense, real, unquantized array.")
    return tensor


def _nonnegative(tensor, name):
    if not bool((torch.isfinite(tensor) & (tensor >= 0)).all()):
        raise ValueError(f"{name} must be finite and nonnegative.")


def _fixed_coefficients(value, shape, name):
    if isinstance(value, Real):
        tensor = torch.full(shape, float(value), dtype=torch.float64, device="cpu")
    else:
        if not isinstance(value, (np.ndarray, torch.Tensor)):
            value = np.asarray(value)
        tensor = _real_tensor(value, name).detach().to(device="cpu", dtype=torch.float64)
        if tensor.ndim == 0:
            tensor = tensor.expand(shape)
        elif tuple(tensor.shape) != shape:
            raise ValueError(f"{name} must be a scalar or have shape {shape}.")
    _nonnegative(tensor, name)
    return tensor.resolve_neg().numpy()


@dataclass(frozen=True)
class _CoincidenceOperator:
    matrix: torch.Tensor
    matrix_transpose: torch.Tensor

    def to(self, device):
        return _CoincidenceOperator(self.matrix.to(device), self.matrix_transpose.to(device))

    def evaluate(self, columns, transpose):
        matrix = self.matrix_transpose if transpose else self.matrix
        with torch.autocast(device_type=columns.device.type, enabled=False):
            result = torch.sparse.mm(matrix, columns.reshape(-1, matrix.shape[1]).T.contiguous()).T
        return result.reshape(*columns.shape[:-1], matrix.shape[0])


class RingPET(LinearImagingSystem[TensorType, TensorType]):
    """Single-slice PET with optional time-of-flight coincidence bins.

    Activity is an effective line-integral rate density, in coincidences per
    second per mm under unit LOR sensitivity. The float32 system matrix includes
    fixed pair sensitivity, acquisition time, and full-LOR attenuation.
    """

    @torch.inference_mode(False)
    def __init__(
        self,
        geometry: RingGeometry,
        *,
        layout: Literal["HW", "BCHW"] = "BCHW",
        attenuation: TensorType | float | None = None,
        sensitivity: TensorType | Sequence[float] | float | None = None,
        tof: PETTimeOfFlight | None = None,
        execution: ExecutionConfig | None = None,
    ):
        super().__init__()
        if not isinstance(geometry, RingGeometry):
            raise TypeError("geometry must be a RingGeometry.")
        if not isinstance(layout, str) or layout not in ("HW", "BCHW"):
            raise ValueError("RingPET layout must be 'HW' or 'BCHW'.")
        if tof is not None and not isinstance(tof, PETTimeOfFlight):
            raise TypeError("tof must be a PETTimeOfFlight.")
        if execution is None:
            execution = ExecutionConfig()
        if not isinstance(execution, ExecutionConfig):
            raise TypeError("execution must be an ExecutionConfig.")

        self._geometry, self._layout, self._execution = geometry, layout, execution
        self._tof = tof
        device = execution.resolve_device()
        self.register_buffer("_placement", torch.empty(0, dtype=torch.bool, device=device), persistent=False)
        mu = None if attenuation is None else _fixed_coefficients(attenuation, self.image_shape, "Attenuation")
        gains = _fixed_coefficients(
            1.0 if sensitivity is None else sensitivity, self.geometry.measurement_shape, "Sensitivity"
        )
        matrix = build_system_matrix(geometry, mu, gains, tof)
        normalization = torch.sparse.sum(matrix, dim=0).to_dense().reshape(self.image_shape)
        if not bool(torch.isfinite(normalization).all()):
            raise ValueError("PET pixel sensitivity must be finite and representable in float32.")
        # Acquisition-specific constants stay private, so distributed modules
        # do not broadcast another rank's geometry over these coefficients.
        if tof is None:
            matrix = matrix.to(device)
            self._operator = _CoincidenceOperator(matrix, matrix.transpose(0, 1).coalesce())
        else:
            self._operator = _CoincidenceOperator(
                compressed_rows(matrix), compressed_rows(matrix.transpose(0, 1).coalesce()),
            ).to(device)
        self._normalization = normalization.to(device)

    @property
    def geometry(self) -> RingGeometry:
        return self._geometry

    @property
    def tof(self) -> PETTimeOfFlight | None:
        return self._tof

    @property
    def device(self) -> torch.device:
        return self._placement.device

    @property
    def execution(self) -> ExecutionConfig:
        return replace(self._execution, device=self.device)

    @property
    def image_shape(self) -> tuple[int, int]:
        return self.geometry.image_shape

    @property
    def measurement_shape(self) -> tuple[int, ...]:
        shape = self.geometry.measurement_shape
        return shape if self.tof is None else (*shape, self.tof.n_bins)

    @property
    def layout(self) -> str:
        return self._layout

    @property
    def measurement_layout(self) -> str:
        layout = "L" if self.layout == "HW" else "BCL"
        return layout if self.tof is None else layout + "T"

    @torch.inference_mode(False)
    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        self._operator = self._operator.to(self.device)
        self._normalization = self._normalization.to(self.device)
        return self

    def _prepare(self, value, *, measurement=False):
        shape, layout, name = (
            (self.measurement_shape, self.measurement_layout, "Measurements")
            if measurement else (self.image_shape, self.layout, "Activity")
        )
        tensor = _real_tensor(value, name)
        if tensor.ndim != len(layout) or tuple(tensor.shape[-len(shape):]) != shape:
            raise ValueError(f"{name} in {layout} layout require trailing shape {shape}, got {tuple(tensor.shape)}.")
        output_device = tensor.device if isinstance(value, torch.Tensor) else self.device
        return prepare_tensor(tensor, self._execution, device=self.device, dtype=torch.float32), output_device

    def _project(self, value, *, transpose=False):
        input_shape = self.measurement_shape if transpose else self.image_shape
        output_shape = self.image_shape if transpose else self.measurement_shape
        shape = (*value.shape[:-len(input_shape)], *output_shape)
        if not value.numel():
            return value.new_empty(shape) + value.sum()
        matrix = self._operator.matrix_transpose if transpose else self._operator.matrix
        result = MatchedLinearTransform.apply(value.reshape(-1, matrix.shape[1]), self._operator, transpose)
        return result.reshape(shape)

    def _background(self, value, shape):
        if isinstance(value, Real):
            tensor = torch.tensor(float(value), device=self.device, dtype=torch.float32)
        else:
            tensor = _real_tensor(value, "Background").detach().to(device=self.device, dtype=torch.float32)
        _nonnegative(tensor, "Background")
        try:
            return torch.broadcast_to(tensor, shape)
        except RuntimeError as exc:
            raise ValueError("Background must broadcast to the measurement layout.") from exc

    def simulate(self, activity: TensorType) -> TensorType:
        """Compute the signal contribution to expected coincidence counts."""
        activity, device = self._prepare(activity)
        return restore_tensor(self._project(activity), self._execution, device=device)

    def adjoint(self, measurements: TensorType) -> TensorType:
        """Apply the discrete transpose of the expected signal operator."""
        measured, device = self._prepare(measurements, measurement=True)
        return restore_tensor(self._project(measured, transpose=True), self._execution, device=device)

    @torch.no_grad()
    def observe(
        self,
        activity: TensorType,
        *,
        background: TensorType | float = 0.0,
        generator: torch.Generator | None = None,
    ) -> TensorType:
        """Draw independent Poisson counts including known background."""
        activity, device = self._prepare(activity)
        _nonnegative(activity, "Activity")
        signal = self._project(activity)
        expected = signal + self._background(background, signal.shape)
        _nonnegative(expected, "Expected counts")
        observations = torch.poisson(expected, generator=generator)
        return restore_tensor(observations, self._execution, device=device)

    def reconstruct(
        self,
        measurements: TensorType,
        *,
        iterations: int = 20,
        initial: TensorType | None = None,
        background: TensorType | float = 0.0,
    ) -> TensorType:
        """Reconstruct nonnegative uptake by Poisson ML-EM."""
        if isinstance(iterations, bool) or not isinstance(iterations, Integral) or iterations < 1:
            raise ValueError("iterations must be a positive integer.")
        observed, device = self._prepare(measurements, measurement=True)
        _nonnegative(observed, "Measurements")
        background = self._background(background, observed.shape)

        image_shape = (*observed.shape[:-len(self.measurement_shape)], *self.image_shape)
        if initial is None:
            estimate = observed.new_ones(image_shape)
        else:
            estimate, _ = self._prepare(initial)
            if estimate.shape != image_shape:
                raise ValueError("Initial activity must match the batch and channel shape of the measurements.")
            _nonnegative(estimate, "Initial activity")

        def validate_initial_prediction(predicted):
            if bool(((observed > 0) & ~(predicted > 0)).any()):
                raise ValueError("Positive measurements require positive prediction from initial activity or background.")

        estimate = poisson_mlem(
            self._project, observed, estimate, background, self._normalization, iterations,
            validate_initial_prediction=validate_initial_prediction,
        )
        return restore_tensor(estimate, self._execution, device=device)
