"""Common callable contract for imaging systems and their linear subset."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Generic, TypeVar

import torch
from torch import nn

from .execution import ExecutionConfig
from .spec import TensorSpec, validate_layout
from .tensors import as_tensor, prepare_tensor
from .types import TensorType

_Scene = TypeVar("_Scene")
_Measurements = TypeVar("_Measurements")


class ImagingSystem(nn.Module, ABC, Generic[_Scene, _Measurements]):
    """A PyTorch module that simulates measurements from a modality's scene."""

    @abstractmethod
    def simulate(self, image: _Scene) -> _Measurements:
        """Generate measurements using this system's acquisition model."""
        raise NotImplementedError

    def forward(self, image: _Scene) -> _Measurements:
        return self.simulate(image)


class LinearImagingSystem(ImagingSystem[_Scene, _Measurements], ABC):
    """An imaging system whose discrete acquisition has a matched adjoint."""

    @abstractmethod
    def adjoint(self, measurements: _Measurements) -> _Scene:
        """Apply the transpose for real inputs or the Hermitian adjoint for complex inputs."""
        raise NotImplementedError


class TensorLinearSystem(LinearImagingSystem[TensorType, TensorType]):
    """Linear operator on explicitly laid out batches of real or complex data.

    Subclasses declare the following metadata as attributes or properties.
    Leading axes identify independent samples and must match on both sides.
    Set is_complex for complex-linear maps. Override compute_dtype when
    calibration or the underlying kernel determines computational precision.
    """

    layout: str
    image_shape: tuple[int, ...]
    measurement_layout: str
    measurement_shape: tuple[int, ...]
    device: torch.device
    execution: ExecutionConfig
    is_complex: bool = False
    # Opt in on each concrete type only if the two directions can be
    # captured without host decisions, mutable state or trainable parameters.
    supports_cuda_graph: bool = False
    _fixed_dtype: torch.dtype | None = None
    calibration_buffers: tuple[str, ...] = ()
    # Direct acquisition partitions must never materialize the full measurement.
    partition_axes: tuple[str, ...] = ()

    @torch.inference_mode(False)
    def _apply(self, fn, recurse=True):
        # Registered calibration belongs on the module device. A training
        # model's .half() must not round coil sensitivities or measured gains.
        calibration = {name: self._buffers[name] for name in self.calibration_buffers}
        super()._apply(fn, recurse=recurse)
        for name, original in calibration.items():
            current = self._buffers[name]
            if original is not None and current.dtype != original.dtype:
                self._buffers[name] = original.to(device=current.device)
        return self

    @property
    def image_spec(self) -> TensorSpec:
        return TensorSpec(self.layout, self.image_shape, is_complex=self.is_complex)

    @property
    def measurement_spec(self) -> TensorSpec:
        spec = TensorSpec(self.measurement_layout, self.measurement_shape, is_complex=self.is_complex)
        if spec.batch_axes != self.image_spec.batch_axes:
            raise ValueError("Image and measurement layouts must have the same independent batch axes.")
        return spec

    def compute_dtype(self, input_dtype: torch.dtype) -> torch.dtype:
        """Effective dtype for this system given a single input array."""
        if not isinstance(input_dtype, torch.dtype):
            raise TypeError("input_dtype must be a torch.dtype.")
        if not self.is_complex and input_dtype.is_complex:
            raise TypeError("This system requires real-valued inputs.")
        if self._fixed_dtype is not None:
            return self._fixed_dtype
        double = input_dtype in (torch.float64, torch.complex128)
        if self.is_complex:
            return torch.complex128 if double else torch.complex64
        return torch.float64 if double else torch.float32

    def prepare_input(
        self, data: TensorType, *, measurement: bool = False, name: str | None = None,
    ) -> tuple[torch.Tensor, torch.device]:
        """Validate and move a dense input, returning it and its output device."""
        tensor = as_tensor(data)
        name = name or ("Measurements" if measurement else "Image")
        if tensor.layout != torch.strided or tensor.is_nested or tensor.is_quantized:
            raise TypeError(f"{name} must be a dense, unquantized array.")
        if not self.is_complex and tensor.is_complex():
            raise TypeError(f"{name} must be real-valued.")
        if measurement:
            validate_layout(tensor, self.measurement_layout, self.measurement_shape, name)
        else:
            validate_layout(tensor, self.layout, self.image_shape, name)
        output_device = tensor.device if isinstance(data, torch.Tensor) else self.device
        dtype = self.compute_dtype(tensor.dtype)
        return prepare_tensor(tensor, self.execution, device=self.device, dtype=dtype), output_device

    def _least_squares_terms(self, image, measurements, weights):
        """Optional fixed-data A* W A, A* W y and per-sample fidelity callback.

        Block execution is a capability, independent of the imaging modality.
        The normal operator must supply its own matched derivative.
        """
        raise TypeError("Use partition(system, axis=...) for BlockSource measurements.")

    def _apply_selection(
        self, data: torch.Tensor, axis: str, indices: torch.Tensor, *, transpose: bool,
    ) -> torch.Tensor | None:
        """Optionally evaluate selected rows, or their exact transpose, directly.

        The composition has validated the data, axis and ordered indices.
        Return None to use the ordinary acquisition and gather/scatter pair.
        """
        return None
