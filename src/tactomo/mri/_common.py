"""Shared image-grid and coil calibration conventions."""

from numbers import Integral

import torch

from ..core.tensors import as_tensor


def image_grid_shape(image_shape):
    try:
        shape = tuple(image_shape)
    except TypeError as exc:
        raise ValueError("image_shape must contain two positive integers (H, W).") from exc
    if len(shape) != 2 or any(
        isinstance(size, bool) or not isinstance(size, Integral) or size <= 0
        for size in shape
    ):
        raise ValueError("image_shape must contain two positive integers (H, W).")
    return tuple(map(int, shape))


@torch.inference_mode(False)
def coil_components(maps, image_shape, device):
    if maps is None:
        return None
    maps = as_tensor(maps).detach()
    if (
        maps.layout != torch.strided or maps.is_nested or maps.is_quantized
        or maps.ndim != 3 or not maps.shape[0] or tuple(maps.shape[-2:]) != image_shape
    ):
        raise ValueError(
            f"coil_sensitivities must be a dense array with shape (K, {image_shape[0]}, "
            f"{image_shape[1]}) and at least one coil."
        )
    dtype = torch.complex128 if maps.dtype in (torch.float64, torch.complex128) else torch.complex64
    maps = maps.to(device=device, dtype=dtype, copy=True).resolve_conj().resolve_neg().contiguous()
    if not torch.isfinite(maps).all().item():
        raise ValueError("coil_sensitivities must contain only finite values.")
    return torch.view_as_real(maps)


def complex_coils(components):
    if components is None:
        return None
    # Real storage preserves both parts during nn.Module.to(dtype=...).
    dtype = torch.float64 if components.dtype in (torch.float64, torch.complex128) else torch.float32
    return torch.view_as_complex(components.real.to(dtype=dtype).contiguous())
