"""Select and gather measured rays for a continuous planar CT field."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral

import torch

from ..core import TensorType
from ..core.tensors import as_tensor


_SIGNED_VIEWS = {
    torch.uint16: torch.int16,
    torch.uint32: torch.int32,
    torch.uint64: torch.int64,
}


@dataclass(frozen=True)
class CTRayBatch:
    """Flat ray indices and matching line integrals in the same order.

    The flat index for a ray at view ``a`` and detector ``u`` is
    ``a * n_detectors + u``. Both tensors are one-dimensional, with a row
    for each draw, including repeats when sampling with replacement.
    """

    ray_indices: torch.Tensor
    measurements: torch.Tensor


def as_planar_ray_indices(
    ray_indices: TensorType, *, projection_shape: tuple[int, int], device: torch.device | str,
) -> torch.Tensor:
    """Validate flat acquisition indices without reordering or deduplicating them."""
    indices = as_tensor(ray_indices)
    if (indices.layout != torch.strided or indices.is_nested or indices.is_quantized or indices.ndim != 1
            or indices.dtype == torch.bool or indices.is_floating_point() or indices.is_complex()):
        raise TypeError("ray_indices must be a one-dimensional dense integer array.")
    indices = indices.to(device=device, dtype=torch.long)
    if bool(((indices < 0) | (indices >= math.prod(projection_shape))).any()):
        raise ValueError("ray_indices must be within the flattened acquisition grid.")
    return indices


def validate_ray_generator(generator: torch.Generator | None, device: torch.device) -> None:
    if generator is None:
        return
    if not isinstance(generator, torch.Generator):
        raise TypeError("generator must be a torch.Generator.")
    rng_device = generator.device
    # PyTorch may report just "cuda" for generators created without an index.
    if rng_device.type != device.type or (
        rng_device.index is not None and device.index is not None and rng_device.index != device.index
    ):
        raise ValueError(f"generator must be on the compute device ({device}).")


def _selected_values(data: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    # Older PyTorch versions lack index_select for unsigned integers wider
    # than a byte. A same-width signed view preserves all bits of these arrays.
    signed_dtype = _SIGNED_VIEWS.get(data.dtype)
    if signed_dtype is None:
        return data.index_select(0, indices)
    return data.view(signed_dtype).index_select(0, indices).view(data.dtype)


def sample_planar_rays(
    measurements: TensorType,
    ray_count: int,
    *,
    projection_shape: tuple[int, int],
    device: torch.device | str,
    valid_mask: TensorType | None = None,
    replacement: bool = True,
    generator: torch.Generator | None = None,
) -> CTRayBatch:
    """Draw uniformly from an explicit ``(A, U)`` acquisition grid.

    A Boolean mask of the same shape can exclude unmeasured rays. Only
    available rays need finite values. Sampling and gathering execute on
    the requested device. A provided generator must be on that device.
    """
    if isinstance(ray_count, bool) or not isinstance(ray_count, Integral) or ray_count < 0:
        raise ValueError("ray_count must be a nonnegative integer.")
    if not isinstance(replacement, bool):
        raise TypeError("replacement must be a bool.")
    data = as_tensor(measurements)
    if (data.layout != torch.strided or data.is_nested or data.is_quantized
            or data.dtype == torch.bool or data.is_complex()):
        raise TypeError("measurements must be a dense real-valued array.")
    if data.shape != projection_shape:
        raise ValueError(f"measurements must have the (A, U) shape {projection_shape}.")
    data = data.to(device).reshape(-1)
    validate_ray_generator(generator, data.device)

    candidates = None
    available = data.numel()
    finite = torch.isfinite(data) if data.is_floating_point() else None
    if valid_mask is not None:
        mask = as_tensor(valid_mask)
        if mask.layout != torch.strided or mask.is_nested or mask.dtype != torch.bool or mask.shape != projection_shape:
            raise ValueError(f"valid_mask must be a dense Boolean array of shape {projection_shape}.")
        mask = mask.to(data.device).reshape(-1)
        candidates = mask.nonzero(as_tuple=True)[0]
        available = candidates.numel()
        if finite is not None:
            finite = finite | ~mask
    if finite is not None and not bool(finite.all()):
        raise ValueError("measurements must be finite for every available ray.")

    if ray_count == 0:
        indices = torch.empty(0, dtype=torch.long, device=data.device)
    elif available == 0:
        raise ValueError("No rays are available to sample.")
    elif replacement:
        indices = torch.randint(available, (int(ray_count),), device=data.device, generator=generator)
    elif ray_count > available:
        raise ValueError("ray_count exceeds the number of available rays for sampling without replacement.")
    else:
        indices = torch.randperm(available, device=data.device, generator=generator)[:ray_count]
    if candidates is not None:
        indices = candidates.index_select(0, indices)
    return CTRayBatch(indices, _selected_values(data, indices))
