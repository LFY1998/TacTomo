"""CUDA dispatch for plane-wave delays using PyTorch storage and streams."""

from functools import lru_cache

import numpy as np
import torch

from ..core._cuda_launch import optional_kernels


_PATH_ELEMENTS = 1 << 20
_GATHER_THREADS = 256  # 8 warps per strip, as in ultrasound_gather


@lru_cache(maxsize=None)
def _kernels(device_index):
    names = {name: "ultrasound_" + name for name in ("gather", "scatter", "paths", "filter")}
    return optional_kernels("ultrasound/plane_wave", device_index, names)


def available(transpose, device_index=None):
    if not transpose and torch.are_deterministic_algorithms_enabled():
        return False
    if device_index is None:
        device_index = torch.cuda.current_device()
    return _kernels(device_index) is not None


def filter_pulse(data, pulse, length, transpose):
    stream = torch.cuda.current_stream(data.device)
    result = data.new_empty((*data.shape[:-1], length))
    kernel = _kernels(stream.device_index)["filter"]
    blocks = min((result.numel() + 255) // 256, 65535)
    kernel.launch(
        stream, (blocks,), (256,), (data.resolve_neg(), pulse, result),
        (np.int64(result.numel()), np.int64(length), np.int32(pulse.numel()), np.int32(transpose)),
    )
    return result


def _paths(stream, kernel, operator, start, pixels, storage, weights):
    coords = operator.coordinates
    paths = storage[:(coords.n_tx + coords.n_rx) * pixels].view(-1, pixels)
    calibrated = coords.receive_delay is not None
    latency = coords.receive_delay if calibrated else coords.rx_z
    window = ("boxcar", "hann", "tukey25").index(operator.window)
    blocks = min((paths.numel() + 255) // 256, 65535)
    kernel.launch(
        stream, (blocks,), (256,),
        (coords.x, coords.z, coords.sin, coords.cos, operator.bias, coords.rx_x, coords.rx_z, latency,
         paths, weights),
        (np.int64(start), np.int64(pixels), np.int64(coords.n_tx), np.int64(paths.numel()),
         np.float64(coords.samples_per_meter), np.float64(operator.f_number or 0),
         np.int32(window), np.int32(calibrated)),
    )
    return paths[:coords.n_tx], paths[coords.n_tx:]


def evaluate_cuda(operator, data, transpose, batch, *, quadrature=None):
    stream = torch.cuda.current_stream(data.device)
    data = data.resolve_neg().contiguous()
    if transpose:
        rf = data
        analytic = quadrature is not None
        q = quadrature.contiguous() if analytic else rf
        image = data.new_empty((batch, 2 if analytic else 1, operator.pixels))
    else:
        image = data
        rf = data.new_zeros((batch, operator.pairs, operator.samples))
    # Pack the shorter final tile against its actual width. The next launch
    # overwrites this storage only after its previous consumer on this stream.
    tx_count = operator.coordinates.n_tx
    channels = operator.n_rx + tx_count
    tile = max(1, _PATH_ELEMENTS // channels)
    tile = min(operator.pixels, tile - tile % 128 if tile >= 128 else tile)
    storage = operator.bias.new_empty(channels * tile)
    aperture = operator.f_number is not None
    weights = data.new_empty(operator.n_rx * tile) if aperture else data
    support = data.new_empty(tile) if operator.normalize and not transpose else data
    common = tuple(map(np.int64, (tx_count, operator.n_rx, operator.samples)))
    flags = (np.int32(aperture), np.int32(operator.normalize))

    kernels = _kernels(stream.device_index)
    gather, scatter = kernels["gather"], kernels["scatter"]
    for start in range(0, operator.pixels, tile):
        pixels = min(tile, operator.pixels - start)
        tx, rx = _paths(stream, kernels["paths"], operator, start, pixels, storage, weights)
        dims = tuple(map(np.int64, (batch, pixels, operator.pixels, start)))
        if transpose:
            blocks = min(batch * ((pixels + 31) // 32), 65535)
            gather.launch(
                stream, (blocks,), (_GATHER_THREADS,), (rf, image, tx, rx, weights, q),
                dims + common + flags + (np.int32(0), np.int32(analytic)),
            )
        else:
            if operator.normalize:
                mass_dims = tuple(map(np.int64, (1, pixels, pixels, 0)))
                gather.launch(
                    stream, ((pixels + 31) // 32,), (_GATHER_THREADS,),
                    (rf, support, tx, rx, weights, rf),
                    mass_dims + common + flags + (np.int32(1), np.int32(0)),
                )
            blocks = ((pixels + 127) // 128, min(operator.n_rx, 65535), min(batch, 65535))
            scatter.launch(
                stream, blocks, (128,), (image, rf, tx, rx, weights, support),
                dims + common + flags,
            )
    return image if transpose else rf
