"""Bit-packed activity for the realized OS-SART nonnegative projection."""

from functools import lru_cache

import numpy as np
import torch
from torch.nn.functional import pad

from ...core._cuda_launch import optional_kernels


@lru_cache(maxsize=None)
def _kernels(device_index):
    names = {op: f"sart_{op}_clamp_activity" for op in ("pack", "apply")}
    return optional_kernels("ct/sart_masks", device_index, names)


def _launch(operation, values, *tensors):
    stream = torch.cuda.current_stream(values.device)
    count = values.numel()
    block_size = 256
    blocks = min((count + block_size - 1) // block_size, 65535)
    kernel = _kernels(stream.device_index)[operation]
    kernel.launch(stream, (blocks,), (block_size,), (values, *tensors), (np.int64(count),))


def _use_cuda(values):
    return (
        values.is_cuda and values.dtype == torch.float32 and not torch.compiler.is_compiling()
        and _kernels(values.device.index) is not None
    )


def pack_clamp_activity(image: torch.Tensor) -> torch.Tensor:
    """Pack the realized ``image >= 0`` mask in logical row-major order."""
    count = image.numel()
    if count and _use_cuda(image):
        packed = torch.empty(((count + 7) // 8,), device=image.device, dtype=torch.uint8)
        _launch("pack", image.resolve_neg().contiguous(), packed)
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
    if count and not (torch.is_grad_enabled() and gradient.requires_grad) and _use_cuda(gradient):
        values = gradient.resolve_neg().contiguous()
        output = torch.empty_like(values)
        _launch("apply", values, packed.resolve_neg().contiguous(), output)
        return output
    shifts = torch.arange(8, device=gradient.device, dtype=torch.uint8)
    active = ((packed[:, None] >> shifts) & 1).flatten()[:count].reshape_as(gradient).bool()
    return torch.where(active, gradient, 0)
