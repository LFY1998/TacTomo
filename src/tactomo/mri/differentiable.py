"""Non-Cartesian acquisition with trainable trajectory and receive sensitivities."""

from __future__ import annotations

from numbers import Integral
from typing import Literal

import torch
from torch.utils.checkpoint import checkpoint as recompute

from ._common import image_grid_shape
from ._nufft import _gridded_transform, make_grid_plan
from .noncartesian import _DirectFourier


_FLOAT = (torch.float32, torch.float64)
_COMPLEX = (torch.complex64, torch.complex128)


def _tensor(value, name, dtypes):
    if (not isinstance(value, torch.Tensor) or value.is_nested or value.layout != torch.strided
            or value.dtype not in dtypes):
        raise TypeError(f"{name} must be a dense Torch tensor with dtype in {dtypes}.")


def encode_with_trajectory(
    image: torch.Tensor,
    trajectory: torch.Tensor,
    *,
    layout: Literal["BCHW", "HW"] = "BCHW",
    coil_sensitivities: torch.Tensor | None = None,
    backend: Literal["direct", "nufft"] = "direct",
    workspace_bytes: int = 16 * 1024**2,
    coil_batch_size: int | None = None,
    checkpoint: bool = True,
) -> torch.Tensor:
    """Encode with gradients to image, (ky, kx) samples and KHW coil maps.

    Coordinates are in cycles per pixel. Use the same layouts as
    NonCartesianMRI. Results are complex on the image device. Exact direct
    derivatives use Fourier moments. NUFFT differentiates the active
    interpolation stencil and is piecewise smooth. Checkpointing recomputes
    per-coil group intermediates and saves memory at the cost of compute.
    """
    _tensor(image, "image", _FLOAT + _COMPLEX)
    _tensor(trajectory, "trajectory", _FLOAT)
    if not isinstance(layout, str) or layout not in ("BCHW", "HW") or image.ndim != len(layout):
        raise ValueError("Use an HW or BCHW image and declare the corresponding layout.")
    shape = image_grid_shape(image.shape[-2:])
    if trajectory.ndim != 2 or trajectory.shape[1] != 2 or not trajectory.shape[0]:
        raise ValueError("trajectory must have shape (N, 2) with at least one point.")
    if not isinstance(backend, str) or backend not in ("direct", "nufft"):
        raise ValueError("backend must be 'direct' or 'nufft'.")
    if isinstance(workspace_bytes, bool) or not isinstance(workspace_bytes, Integral) or workspace_bytes < 32:
        raise ValueError("workspace_bytes must be an integer of at least 32 bytes.")
    if coil_batch_size is not None and (
        isinstance(coil_batch_size, bool) or not isinstance(coil_batch_size, Integral) or coil_batch_size < 1
    ):
        raise ValueError("coil_batch_size must be a positive integer or None.")
    if not isinstance(checkpoint, bool):
        raise TypeError("checkpoint must be a bool.")
    coils = coil_sensitivities
    if coils is not None:
        _tensor(coils, "coil_sensitivities", _FLOAT + _COMPLEX)
        if coils.ndim != 3 or coils.shape[1:] != shape or not coils.shape[0]:
            raise ValueError("coil_sensitivities must have shape (K, H, W) with at least one coil.")

    double = any(v is not None and v.dtype in (torch.float64, torch.complex128)
                 for v in (image, trajectory, coils))
    dtype = torch.complex128 if double else torch.complex64
    image = image.to(dtype=dtype).flatten(-2)
    points = trajectory.to(device=image.device, dtype=image.real.dtype)
    valid = torch.isfinite(points).all()
    if coils is not None:
        coils = coils.to(device=image.device, dtype=dtype).flatten(-2)
        valid = valid & torch.isfinite(coils).all()
    if not bool(valid):
        raise ValueError("trajectory and coil_sensitivities must be finite.")
    if not image.numel():
        tail = (len(points),) if coils is None else (len(coils), len(points))
        zero = image.sum() + points[:0].sum()
        if coils is not None:
            zero = zero + coils[:0].sum()
        return image.new_empty((*image.shape[:-1], *tail)) + zero

    direct = backend == "direct"
    if direct:
        pixels = torch.cartesian_prod(*(
            torch.arange(size, device=image.device, dtype=points.dtype) - size // 2 for size in shape
        ))
        points = points.fmod(1)
    else:
        plan = make_grid_plan(shape, points, calibrating=True)

    replay = checkpoint and torch.is_grad_enabled() and (
        image.requires_grad or points.requires_grad or (coils is not None and coils.requires_grad)
    )

    def encode(data, maps):
        if maps is not None:
            data = data.unsqueeze(-2) * maps
        if direct:
            return _DirectFourier.apply(data, points, pixels, workspace_bytes, False)
        return _gridded_transform(data, *plan, workspace_bytes, False, calibrating=True, checkpoint=replay)

    groups = (coils,) if coils is None or coil_batch_size is None else coils.split(int(coil_batch_size))
    results = []
    with torch.autocast(image.device.type, enabled=False):
        for group in groups:
            if replay:
                result = recompute(encode, image, group, use_reentrant=False, preserve_rng_state=False)
            else:
                result = encode(image, group)
            results.append(result)
    return results[0] if len(results) == 1 else torch.cat(results, dim=-2)
