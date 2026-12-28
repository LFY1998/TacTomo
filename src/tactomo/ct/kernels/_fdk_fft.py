"""Shared-memory FDK row filter for CUDA projections in BCAUV order."""

from functools import lru_cache
import math

import numpy as np
import torch

from ...core._cuda_launch import optional_kernels
from ...core._cuda_sources import FDK_LENGTHS


@lru_cache(maxsize=None)
def _kernels(device_index, n):
    return optional_kernels(f"ct/fdk_filter_{n}", device_index, {n: f"fdk_filter_{n}"})


def twiddles(n, dtype, device):
    phase = torch.arange(n, dtype=torch.float64, device=device) * (-math.pi / n)
    return torch.stack((phase.cos(), phase.sin()), dim=-1).to(dtype)


def try_filter(projections, output, cosine, redundancy, ramp, transpose, workspace, table):
    """Return False if this call needs the general cuFFT implementation."""
    batch, channels, views, nu, nv = projections.shape
    n = ramp.numel() - 1
    if (
        n not in FDK_LENGTHS or not n // 2 < nu <= n
        or max(batch * channels, views) > 65535 or nv > 2**31 - 1
        or workspace < 64 * n  # bound transient storage for building the twiddle table
        or cosine.shape != (nv, nu) or ramp.ndim != 1
        or redundancy.shape not in ((), (1, 1, views, nu, 1))
    ):
        return False
    for tensor in (projections, output, cosine, redundancy, ramp):
        if (
            type(tensor) is not torch.Tensor or tensor.device != projections.device
            or tensor.dtype != torch.float32 or not tensor.is_contiguous() or tensor.is_neg()
        ):
            return False
    kernels = _kernels(projections.device.index, n)
    if kernels is None:
        return False
    twiddle = table(twiddles, (n,), projections.dtype, projections.device)
    stream = torch.cuda.current_stream(projections.device)
    kernels[n].launch(
        stream, (nv, views, batch * channels), (n // 8,),
        (projections, output, cosine, redundancy, twiddle, ramp),
        tuple(map(np.int32, (nu, nv, bool(redundancy.ndim), transpose))),
    )
    return True
