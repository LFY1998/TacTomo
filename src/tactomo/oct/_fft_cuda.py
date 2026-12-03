"""CUDA regridding with PyTorch tensors on the caller's stream."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from ..core._cuda_launch import launch_raw


@lru_cache(maxsize=1)
def _cupy():
    try:
        import cupy
    except (ImportError, OSError):
        return None
    return cupy


@lru_cache(maxsize=None)
def _kernels(device_index):
    cupy = _cupy()
    if cupy is None:
        return None
    code = Path(__file__).with_name("_fft_regridding.cu").read_text(encoding="utf-8")
    try:
        with cupy.cuda.Device(device_index):
            module = cupy.RawModule(code=code, options=("--std=c++17",))
            return tuple(
                tuple(module.get_function(f"oct_{operation}_{precision}") for operation in ("prepare", "transpose"))
                for precision in ("f32", "f64")
            )
    except (OSError, RuntimeError):
        # Incomplete optional CUDA installations may import CuPy while NVRTC
        # cannot load its libraries or headers. PyTorch FFT remains usable.
        return None


def available(device):
    device = torch.device(device)
    index = torch.cuda.current_device() if device.index is None else device.index
    return _kernels(index) is not None


class CUDARegridding:
    """Compact interpolation stencils for the fused gather and its transpose."""

    def __init__(self, lower, upper, fraction, device):
        samples = len(fraction)
        detector = np.concatenate((lower, upper))
        grid = np.tile(np.arange(samples, dtype=np.int32), 2)
        nonzero = np.flatnonzero(np.r_[fraction != 1, fraction != 0])
        order = nonzero[np.argsort(detector[nonzero], kind="stable")]
        counts = np.bincount(detector[order], minlength=samples)
        offsets = np.r_[0, np.cumsum(counts)]
        columns = grid[order]
        self.forward_indices = tuple(
            torch.as_tensor(values, dtype=torch.int32, device=device) for values in (lower, upper)
        )
        self.transpose_indices = tuple(
            torch.as_tensor(values, dtype=torch.int32, device=device) for values in (offsets, columns)
        )
        # Round the interpolation fractions before forming the complementary
        # coefficients, matching how the forward kernel computes each weight.
        self.coefficients = []
        for dtype in (np.float32, np.float64):
            alpha = fraction[columns].astype(dtype)
            values = np.where(order < samples, 1 - alpha, alpha)
            self.coefficients.append(torch.as_tensor(values, device=device))

    @staticmethod
    def _launch(raw, tensors, fft_size, weight, transpose):
        cupy = _cupy()
        stream = torch.cuda.current_stream(raw.device)
        size = raw.numel()
        precision = int(weight.real.dtype == torch.float64)
        dimensions = (np.int64(size), np.int32(weight.numel()))
        if transpose:
            dimensions += (np.int32(fft_size),)
        dimensions += (np.int32(weight.is_complex()),)
        with cupy.cuda.Device(stream.device_index):
            kernel = _kernels(stream.device_index)[precision][int(transpose)]
            launch_raw(cupy, kernel, stream, ((size + 255) // 256,), (256,), tensors, dimensions)

    def prepare(self, raw, background, fraction, weight):
        raw = raw.resolve_neg().contiguous()
        uniform = raw.new_empty(raw.shape, dtype=weight.dtype)
        tensors = (raw, background, *self.forward_indices, fraction, weight, uniform)
        self._launch(raw, tensors, None, weight, False)
        return uniform

    def transpose(self, phased, weight, output):
        phased = phased.contiguous()
        coefficients = self.coefficients[int(weight.real.dtype == torch.float64)]
        tensors = (phased, *self.transpose_indices, coefficients, weight, output)
        self._launch(output, tensors, phased.shape[-1], weight, True)
