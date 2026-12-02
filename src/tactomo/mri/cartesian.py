"""Ideal 2D Cartesian MRI on a centered k-space grid."""

from __future__ import annotations

from dataclasses import replace
from numbers import Integral
from typing import Literal

import torch

from ..core import ExecutionConfig, LinearImagingSystem, TensorType
from ..core.tensors import as_tensor, prepare_tensor, restore_tensor


_SPATIAL_AXES = (-2, -1)


class CartesianMRI(LinearImagingSystem[TensorType, TensorType]):
    """Ideal single-coil 2D Fourier encoding and zero-filled reconstruction.

    Images and k-space share an HW or BCHW layout. Batches and channels are
    independent. Each uses the same optional binary sampling mask in centered
    k-space order. Unsampled locations are zero and the DC coefficient lies at
    `(height // 2, width // 2)`.

    Computation uses complex64, or complex128 for float64 and complex128
    inputs. The orthonormal Fourier transform maps image values to complex
    k-space. Its Hermitian adjoint is the masked inverse transform.
    """

    def __init__(
        self,
        image_shape: tuple[int, int],
        *,
        layout: Literal["BCHW", "HW"] = "BCHW",
        sampling_mask: TensorType | None = None,
        execution: ExecutionConfig | None = None,
    ) -> None:
        super().__init__()
        try:
            shape = tuple(image_shape)
        except TypeError as exc:
            raise ValueError("image_shape must contain two positive integers (H, W).") from exc
        if len(shape) != 2 or any(
            isinstance(size, bool) or not isinstance(size, Integral) or size <= 0
            for size in shape
        ):
            raise ValueError("image_shape must contain two positive integers (H, W).")
        if not isinstance(layout, str) or layout not in ("BCHW", "HW"):
            raise ValueError("CartesianMRI layout must be 'BCHW' or 'HW'.")
        if execution is None:
            execution = ExecutionConfig()
        if not isinstance(execution, ExecutionConfig):
            raise TypeError("execution must be an ExecutionConfig.")

        self._image_shape = tuple(map(int, shape))
        self._layout = layout
        self._execution = execution
        device = execution.resolve_device()
        self.register_buffer("_device_reference", torch.empty(0, dtype=torch.bool, device=device), persistent=False)
        mask = self._prepare_mask(sampling_mask)
        self.register_buffer("sampling_mask", mask)

    @property
    def image_shape(self) -> tuple[int, int]:
        return self._image_shape

    @property
    def measurement_shape(self) -> tuple[int, int]:
        return self.image_shape

    @property
    def layout(self) -> str:
        return self._layout

    @property
    def device(self) -> torch.device:
        return self._device_reference.device

    @property
    def execution(self) -> ExecutionConfig:
        return replace(self._execution, device=self.device)

    def _prepare_mask(self, mask: TensorType | None) -> torch.Tensor | None:
        if mask is None:
            return None
        mask = as_tensor(mask).detach()
        if (
            mask.layout != torch.strided or mask.is_nested or mask.is_quantized
            or mask.is_complex() or tuple(mask.shape) != self.image_shape
        ):
            raise ValueError(f"sampling_mask must be a real binary array with shape {self.image_shape}.")
        if mask.dtype != torch.bool and not torch.all((mask == 0) | (mask == 1)).item():
            raise ValueError("sampling_mask must contain only zeros and ones.")
        return mask.to(device=self.device, dtype=torch.bool, copy=True)

    def _transform(self, data: TensorType, *, inverse: bool) -> TensorType:
        tensor = as_tensor(data)
        name = "K-space" if inverse else "Image"
        if tensor.layout != torch.strided or tensor.is_nested or tensor.is_quantized:
            raise TypeError(f"{name} must be a dense, unquantized array.")
        if tensor.ndim != len(self.layout) or tuple(tensor.shape[-2:]) != self.image_shape:
            raise ValueError(
                f"{name} in {self.layout} layout requires spatial shape {self.image_shape}, "
                f"got {tuple(tensor.shape)}."
            )
        output_device = tensor.device if isinstance(data, torch.Tensor) else self.device
        dtype = torch.complex128 if tensor.dtype in (torch.float64, torch.complex128) else torch.complex64
        tensor = prepare_tensor(tensor, self._execution, device=self.device, dtype=dtype)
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
        return restore_tensor(result, self._execution, device=output_device)

    def simulate(self, image: TensorType) -> TensorType:
        """Apply centered, orthonormal Fourier encoding and the sampling mask."""
        return self._transform(image, inverse=False)

    def adjoint(self, measurements: TensorType) -> TensorType:
        """Apply the complex-Hermitian adjoint of the sampling operator."""
        return self._transform(measurements, inverse=True)

    def reconstruct(self, measurements: TensorType) -> TensorType:
        """Reconstruct the complex image by zero-filling and inverse Fourier transform."""
        return self.adjoint(measurements)
