"""Bit-packed activity for the realized OS-SART nonnegative projection."""

from functools import lru_cache

import numpy as np
import torch
from torch.nn.functional import pad

from ...core._cuda_launch import launch_raw
from ..kernels._cuda import _cupy, _source


@lru_cache(maxsize=None)
def _kernels(device_index):
    cupy = _cupy()
    with cupy.cuda.Device(device_index):
        module = cupy.RawModule(code=_source("sart_masks.cu"), options=("--std=c++17",))
        return tuple(module.get_function(name) for name in ("sart_pack_clamp_activity", "sart_apply_clamp_activity"))


def _launch(operation, values, *tensors):
    cupy = _cupy()
    stream = torch.cuda.current_stream(values.device)
    count = values.numel()
    block_size = 256
    blocks = min((count + block_size - 1) // block_size, 65535)
    with cupy.cuda.Device(stream.device_index):
        kernel = _kernels(stream.device_index)[operation]
        launch_raw(cupy, kernel, stream, (blocks,), (block_size,), (values, *tensors), (np.int64(count),))


def _use_cuda(values):
    return values.is_cuda and values.dtype == torch.float32 and not torch.compiler.is_compiling()


def pack_clamp_activity(image: torch.Tensor) -> torch.Tensor:
    """Pack the realized ``image >= 0`` mask in logical row-major order."""
    count = image.numel()
    if count and _use_cuda(image):
        packed = torch.empty(((count + 7) // 8,), device=image.device, dtype=torch.uint8)
        _launch(0, image.resolve_neg().contiguous(), packed)
        return packed
    active = (image.flatten() >= 0).to(torch.uint8)
    if count % 8:
        active = pad(active, (0, -count % 8))
    shifts = torch.arange(8, device=image.device, dtype=torch.uint8)
    return (active.reshape(-1, 8) << shifts).sum(dim=-1, dtype=torch.uint8)


def apply_clamp_activity(gradient: torch.Tensor, packed: torch.Tensor) -> torch.Tensor:
    """Apply the derivative of the realized clamp to a same-device tensor."""
    count = gradient.numel()
    if packed.dtype != torch.uint8 or packed.device != gradient.device or packed.shape != ((count + 7) // 8,):
        raise ValueError("Packed activity must have one uint8 per eight elements on the gradient device.")
    if count and _use_cuda(gradient) and not (torch.is_grad_enabled() and gradient.requires_grad):
        values = gradient.resolve_neg().contiguous()
        output = torch.empty_like(values)
        _launch(1, values, packed.resolve_neg().contiguous(), output)
        return output
    shifts = torch.arange(8, device=gradient.device, dtype=torch.uint8)
    active = ((packed[:, None] >> shifts) & 1).flatten()[:count].reshape_as(gradient).bool()
    return torch.where(active, gradient, 0)
