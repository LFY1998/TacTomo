"""CUDA regridding with PyTorch tensors on the caller's stream."""

from functools import lru_cache
from typing import NamedTuple

import numpy as np
import torch

from ..core._cuda_launch import optional_kernels
from ..core._tuning import select


class _Launch(NamedTuple):
    threads: int


_CHOICES = (_Launch(256), _Launch(128), _Launch(512))


@lru_cache(maxsize=None)
def _kernels(device_index):
    names = {
        (precision, operation): f"oct_{operation}_{precision}"
        for precision in ("f32", "f64") for operation in ("prepare", "transpose")
    }
    return optional_kernels("oct/fft_regridding", device_index, names)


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
        stream = torch.cuda.current_stream(raw.device)
        size = raw.numel()
        precision = "f64" if weight.real.dtype == torch.float64 else "f32"
        dimensions = (np.int64(size), np.int32(weight.numel()))
        if transpose:
            dimensions += (np.int32(fft_size),)
        dimensions += (np.int32(weight.is_complex()),)
        operation = "transpose" if transpose else "prepare"
        kernel = _kernels(stream.device_index)[precision, operation]
        if size < 256 * 1024:
            kernel.launch(stream, ((size + 255) // 256,), (256,), tensors, dimensions)
            return

        # Both gathers overwrite the entire private output, including samples
        # with an empty transpose stencil. No clearing between trials is needed.
        def run(config):
            threads = config.threads
            kernel.launch(stream, ((size + threads - 1) // threads,), (threads,), tensors, dimensions)

        samples = weight.numel()
        shape = (size // samples, samples, fft_size or 0, int(weight.is_complex()))
        config = select("oct/fft_regridding", f"oct_{operation}_{precision}", raw.device, shape, _CHOICES, run)
        run(config)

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
