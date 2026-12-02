"""Array conversion without assumptions about modality, shape, or precision."""

from __future__ import annotations

import numpy as np
import torch

from .execution import ExecutionConfig
from .types import TensorType


def as_tensor(data: TensorType) -> torch.Tensor:
    """Convert supported arrays to Torch, preserving their dtype and axes."""
    if isinstance(data, torch.Tensor):
        return data
    if not isinstance(data, np.ndarray):
        raise TypeError(f"Expected a torch.Tensor or numpy.ndarray, got {type(data).__name__}.")
    if not data.dtype.isnative:
        data = data.astype(data.dtype.newbyteorder("="))
    if not data.flags.writeable or any(stride < 0 for stride in data.strides):
        data = data.copy()
    return torch.from_numpy(data)


def prepare_tensor(
    tensor: torch.Tensor,
    execution: ExecutionConfig,
    *,
    device: torch.device | str,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Apply execution policy; the caller specifies physical precision."""
    if not execution.differentiable:
        tensor = tensor.detach()
    return tensor.to(device=device, dtype=dtype, copy=execution.copy_input)


def restore_tensor(
    tensor: torch.Tensor,
    execution: ExecutionConfig,
    *,
    device: torch.device | str,
) -> TensorType:
    """Return the requested array format on its output device."""
    if execution.output == "numpy":
        return tensor.detach().cpu().resolve_conj().resolve_neg().numpy()
    return tensor.to(device)
