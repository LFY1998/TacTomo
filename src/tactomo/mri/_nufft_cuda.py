"""Fused interpolation for CUDA-resident MRI samples and calibration."""

from functools import lru_cache

import numpy as np
import torch

from ..core._cuda_launch import optional_kernels


_TILE = 32
_THREADS = 128


@lru_cache(maxsize=None)
def _kernels(device_index):
    if torch.cuda.get_device_capability(device_index) < (6, 0):
        return None
    names = {
        ("resample", dtype, spread): f"resample<{scalar}, {components}, {str(spread).lower()}>"
        for scalar, components, dtype in (
            ("float", 1, torch.float32),
            ("float", 2, torch.complex64),
            ("double", 1, torch.float64),
            ("double", 2, torch.complex128),
        )
        for spread in (False, True)
    }
    for scalar, dtype in (("float", torch.complex64), ("double", torch.complex128)):
        for crop in (False, True):
            names["center", dtype, crop] = f"center_image<{scalar}, {str(crop).lower()}>"
    names["spread_tiles"] = f"spread_tiles<{_TILE}, {_THREADS}>"
    names["gather_complex"] = "gather_complex"
    return optional_kernels("mri/nufft", device_index, names, templates=True)


def available(data, *, spread=False):
    if not data.is_cuda or torch.compiler.is_compiling() or type(data) is not torch.Tensor:
        return False
    if spread and torch.are_deterministic_algorithms_enabled():
        return False
    return _kernels(data.device.index) is not None


def spread_plan(indices, grid_shape):
    """Group samples by the first pixel of their wrapped 6x6 stencil."""
    height, width = grid_shape
    rows = (height + _TILE - 1) // _TILE
    columns = (width + _TILE - 1) // _TILE
    bins = rows * columns
    samples = indices.shape[0]
    # Skip the sort for tiny or very sparse trajectories. Tile coordinates,
    # sample indices and the final padded block all have to fit in int32.
    if (
        min(height, width) < 6 or samples < max(8192, bins * 48)
        or max(height, width, samples) >= 2**31 - _THREADS
        or not available(indices, spread=True)
    ):
        return None
    y, x = torch.div(indices[:, :, 0].int(), _TILE, rounding_mode="floor").unbind(1)
    ordered, permutation = torch.sort(y * columns + x)
    boundaries = torch.arange(bins + 1, dtype=torch.int32, device=indices.device)
    starts = torch.searchsorted(ordered, boundaries, out_int32=True)
    return torch.cat((permutation.int(), starts))


def _can_vectorize(source, weights):
    return (
        source.dtype == torch.complex64 and source.shape[0] < 2**31
        and source.data_ptr() % 8 == 0 and weights.data_ptr() % 16 == 0
    )


def resample(source, destination, indices, weights, width, transpose, plan=None):
    kernels = _kernels(source.device.index)
    stream = torch.cuda.current_stream(source.device)
    source = source.resolve_conj().resolve_neg()
    samples = indices.shape[0]
    channels = source.shape[0]
    grid_size = destination.shape[1] if transpose else source.shape[1]
    tensors = (source, destination, indices, weights)
    vectorized = _can_vectorize(source, weights)
    if vectorized and not transpose and source.stride(1) == 1 and max(samples, grid_size) < 2**31:
        grid = ((samples + 63) // 64, min(channels, 65535))
        dims = (np.int32(samples), np.int32(width), np.int32(channels), np.int64(source.stride(0)))
        kernels["gather_complex"].launch(stream, grid, (64,), tensors, dims)
        return
    if vectorized and transpose and plan is not None:
        bins = plan.numel() - samples - 1
        grid = (bins + samples // _THREADS, min(channels, 65535))
        shape = tuple(map(np.int32, (samples, width, grid_size // width, channels)))
        strides = tuple(map(np.int64, source.stride()))
        kernels["spread_tiles"].launch(stream, grid, (_THREADS,), (*tensors, plan), shape + strides)
        return
    count = channels * samples
    dimensions = tuple(map(np.int64, (count, samples, grid_size, width, *source.stride())))
    blocks = min((count + 127) // 128, 65535)
    kernel = kernels["resample", source.dtype, transpose]
    kernel.launch(stream, (blocks,), (128,), tensors, dimensions)


def center_image(data, factors, crop):
    """Fuse deapodization, centering and padding/cropping on the current CUDA stream."""
    stream = torch.cuda.current_stream(data.device)
    kernels = _kernels(stream.device_index)
    height, width = factors.shape
    if crop:
        output = data.new_empty((*data.shape[:-2], height * width))
        count = output.numel()
    else:
        output = data.new_zeros((*data.shape[:-1], 2 * height, 2 * width))
        count = data.numel()
    blocks = min((count + 127) // 128, 65535)
    tensors = (data.resolve_conj().resolve_neg().contiguous(), output, factors)
    dimensions = tuple(map(np.int64, (count, height, width)))
    kernel = kernels["center", data.dtype, crop]
    kernel.launch(stream, (blocks,), (128,), tensors, dimensions)
    return output
