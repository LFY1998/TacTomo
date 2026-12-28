"""Ideal 2D Cartesian MRI on a centered k-space grid."""

from __future__ import annotations

from dataclasses import replace
from typing import Literal

import torch

from ..core import ExecutionConfig, TensorLinearSystem, TensorType
from ..core.spec import validate_layout
from ..core.tensors import as_tensor, prepare_tensor, restore_tensor
from ._common import coil_components, complex_coils, image_grid_shape


_SPATIAL_AXES = (-2, -1)


class CartesianMRI(TensorLinearSystem):
    """Ideal 2D Fourier encoding and zero-filled reconstruction.

    Images use HW or BCHW layout. With fixed coil sensitivities (K,H,W),
    k-space uses KHW or BCKHW. Batches and image channels are independent.
    A binary sampling mask has shape (H,W), or (K,H,W) for multi-coil data.
    Unsampled locations are zero and DC is at (height // 2, width // 2).

    Computation uses complex64, or complex128 when data or sensitivities
    are float64 or complex128.
    """

    supports_cuda_graph = True
    is_complex = True
    calibration_buffers = ("_coil_components", "sampling_mask")

    @torch.inference_mode(False)
    def __init__(
        self,
        image_shape: tuple[int, int],
        *,
        layout: Literal["BCHW", "HW"] = "BCHW",
        sampling_mask: TensorType | None = None,
        coil_sensitivities: TensorType | None = None,
        execution: ExecutionConfig | None = None,
    ) -> None:
        super().__init__()
        shape = image_grid_shape(image_shape)
        if not isinstance(layout, str) or layout not in ("BCHW", "HW"):
            raise ValueError("CartesianMRI layout must be 'BCHW' or 'HW'.")
        if execution is None:
            execution = ExecutionConfig()
        if not isinstance(execution, ExecutionConfig):
            raise TypeError("execution must be an ExecutionConfig.")

        self._image_shape = shape
        self._layout = layout
        self._execution = execution
        device = execution.resolve_device()
        self.register_buffer("_device_reference", torch.empty(0, dtype=torch.bool, device=device), persistent=False)
        self.register_buffer("_coil_components", coil_components(coil_sensitivities, shape, device))
        mask = self._prepare_mask(sampling_mask)
        self.register_buffer("sampling_mask", mask)

    @property
    def image_shape(self) -> tuple[int, int]:
        return self._image_shape

    @property
    def measurement_shape(self) -> tuple[int, ...]:
        """Trailing k-space dimensions, including the coil axis when configured."""
        if self._coil_components is None:
            return self.image_shape
        return (self._coil_components.shape[0], *self.image_shape)

    @property
    def layout(self) -> str:
        return self._layout

    @property
    def measurement_layout(self) -> str:
        if self._coil_components is None:
            return self.layout
        return self.layout[:-2] + "KHW"

    @property
    def coil_sensitivities(self) -> torch.Tensor | None:
        return complex_coils(self._coil_components)

    @property
    def device(self) -> torch.device:
        return self._device_reference.device

    @property
    def execution(self) -> ExecutionConfig:
        return replace(self._execution, device=self.device)

    def compute_dtype(self, input_dtype: torch.dtype) -> torch.dtype:
        if self._coil_components is not None and self._coil_components.dtype in (torch.float64, torch.complex128):
            return torch.complex128
        return super().compute_dtype(input_dtype)

    def _prepare_mask(self, mask: TensorType | None) -> torch.Tensor | None:
        if mask is None:
            return None
        mask = as_tensor(mask).detach()
        shapes = (self.image_shape, self.measurement_shape)
        if (
            mask.layout != torch.strided or mask.is_nested or mask.is_quantized
            or mask.is_complex() or tuple(mask.shape) not in shapes
        ):
            expected = (
                str(self.image_shape) if self._coil_components is None
                else f"{self.image_shape} or {self.measurement_shape}"
            )
            raise ValueError(f"sampling_mask must be a real binary array with shape {expected}.")
        if mask.dtype != torch.bool and not torch.all((mask == 0) | (mask == 1)).item():
            raise ValueError("sampling_mask must contain only zeros and ones.")
        return mask.to(device=self.device, dtype=torch.bool, copy=True)

    def _transform(self, data: TensorType, *, inverse: bool, normalize: bool = False) -> TensorType:
        tensor = as_tensor(data)
        name = "K-space" if inverse else "Image"
        layout = self.measurement_layout if inverse else self.layout
        shape = self.measurement_shape if inverse else self.image_shape
        if tensor.layout != torch.strided or tensor.is_nested or tensor.is_quantized:
            raise TypeError(f"{name} must be a dense, unquantized array.")
        validate_layout(tensor, layout, shape, name)
        output_device = tensor.device if isinstance(data, torch.Tensor) else self.device
        sensitivities = self.coil_sensitivities
        dtype = self.compute_dtype(tensor.dtype)
        tensor = prepare_tensor(tensor, self._execution, device=self.device, dtype=dtype)
        if sensitivities is not None:
            sensitivities = sensitivities.to(dtype=dtype)
            if not inverse:
                tensor = tensor.unsqueeze(-3) * sensitivities
        mask = self.sampling_mask
        if not tensor.numel():
            result = tensor.clone()
        elif inverse:
            if mask is not None:
                tensor = tensor.masked_fill(~mask, 0)
            centered = torch.fft.ifftshift(tensor, dim=_SPATIAL_AXES)
            result = torch.fft.fftshift(
                torch.fft.ifft2(centered, dim=_SPATIAL_AXES, norm="ortho"), dim=_SPATIAL_AXES
            )
        else:
            centered = torch.fft.ifftshift(tensor, dim=_SPATIAL_AXES)
            result = torch.fft.fftshift(
                torch.fft.fft2(centered, dim=_SPATIAL_AXES, norm="ortho"), dim=_SPATIAL_AXES
            )
            if mask is not None:
                result = result.masked_fill(~mask, 0)
        if inverse and sensitivities is not None:
            result = (result * sensitivities.conj()).sum(dim=-3)
            if normalize:
                coil_power = (sensitivities.real.square() + sensitivities.imag.square()).sum(dim=0)
                uncovered = coil_power == 0
                result = (result / coil_power.masked_fill(uncovered, 1)).masked_fill(uncovered, 0)
        return restore_tensor(result, self._execution, device=output_device)

    def simulate(self, image: TensorType) -> TensorType:
        """Apply centered, orthonormal Fourier encoding and the sampling mask."""
        return self._transform(image, inverse=False)

    def adjoint(self, measurements: TensorType) -> TensorType:
        """Apply the complex-Hermitian adjoint of the sampling operator."""
        return self._transform(measurements, inverse=True)

    def reconstruct(self, measurements: TensorType) -> TensorType:
        """Zero-fill k-space and combine coil images with sensitivity normalization."""
        return self._transform(measurements, inverse=True, normalize=True)
