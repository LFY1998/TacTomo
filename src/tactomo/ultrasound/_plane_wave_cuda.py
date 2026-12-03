"""CuPy dispatch for plane-wave delays using PyTorch storage and streams."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from ..core._cuda_launch import launch_raw


@lru_cache(maxsize=1)
def _cupy():
    try:
        import cupy
    except ImportError:
        return None
    return cupy


@lru_cache(maxsize=None)
def _kernels(device_index):
    code = Path(__file__).with_name("_plane_wave.cu").read_text(encoding="utf-8")
    module = _cupy().RawModule(code=code, options=("--std=c++17",))
    return module.get_function("ultrasound_gather"), module.get_function("ultrasound_scatter")


def available(transpose):
    return (transpose or not torch.are_deterministic_algorithms_enabled()) and _cupy() is not None


def evaluate_cuda(operator, data, transpose, batch):
    cp = _cupy()
    stream = torch.cuda.current_stream(data.device)
    data = data.resolve_neg().contiguous()
    if transpose:
        rf = data
        image = data.new_empty((batch, operator.pixels))
    else:
        image = data
        rf = data.new_zeros((batch, operator.pairs, operator.samples))
    native_tile_width = max(1, (1 << 20) // (operator.n_rx + operator.coordinates.n_tx))

    with cp.cuda.Device(stream.device_index):
        gather, scatter = _kernels(stream.device_index)
        for start in range(0, operator.pixels, native_tile_width):
            stop = min(start + native_tile_width, operator.pixels)
            pixels = stop - start
            tx, rx, aperture = operator._paths(slice(start, stop))
            weights = aperture.float() if aperture is not None else data
            support = data
            common = tuple(map(np.int64, (operator.pairs, operator.n_rx, operator.samples)))
            flags = (np.int32(aperture is not None), np.int32(operator.normalize))
            dims = tuple(map(np.int64, (batch, pixels, operator.pixels, start)))
            if transpose:
                blocks = min(batch * ((pixels + 31) // 32), 65535)
                launch_raw(
                    cp, gather, stream, (blocks,), (128,), (rf, image, tx, rx, weights),
                    dims + common + flags + (np.int32(0),),
                )
            else:
                if operator.normalize:
                    support = data.new_empty(pixels)
                    mass_dims = tuple(map(np.int64, (1, pixels, pixels, 0)))
                    launch_raw(
                        cp, gather, stream, ((pixels + 31) // 32,), (128,), (rf, support, tx, rx, weights),
                        mass_dims + common + flags + (np.int32(1),),
                    )
                blocks = min((batch * operator.pairs * pixels + 127) // 128, 65535)
                launch_raw(
                    cp, scatter, stream, (blocks,), (128,), (image, rf, tx, rx, weights, support),
                    dims + common + flags,
                )
    return image if transpose else rf
