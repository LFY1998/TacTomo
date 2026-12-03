"""Sparse fractional echo delays and per-pixel matched response energy."""

from __future__ import annotations

import numpy as np
import torch

from .geometry import PulseEchoGeometry


def _response_energy(pulse, lower, before, after, n_samples):
    energy = np.zeros(lower.shape, dtype=np.float64)
    waveform = np.pad(pulse, (1, 1))
    for offset, (current, previous) in enumerate(zip(waveform[1:], waveform[:-1])):
        sample = lower + offset
        # Sum only received samples, so a large peak outside the window
        # cannot erase the small received tail through prefix subtraction.
        value = before * current + after * previous
        energy += np.where((sample >= 0) & (sample < n_samples), value * value, 0.0)
    return energy.sum(axis=0)


@torch.inference_mode(False)
def build_delay_operator(geometry: PulseEchoGeometry, pulse: np.ndarray, pulse_start: float):
    height, width = geometry.image_shape
    dz, dx = geometry.pixel_spacing
    x0, z0 = geometry.image_origin
    tx = np.asarray(geometry.transmit_positions, dtype=np.float64)
    rx = np.asarray(geometry.receive_positions, dtype=np.float64)
    receive_delay = None if geometry.receive_delay is None else np.asarray(geometry.receive_delay)
    n_tx, n_rx, n_samples = geometry.measurement_shape
    length = pulse.size
    last_impulse = n_samples - 1
    first_impulse = 1 - length
    extended_count = n_samples + length - 1
    pixel_count = height * width

    pixel_x = np.tile(x0 + dx * np.arange(width), height)
    pixel_z = np.repeat(z0 + dz * np.arange(height), width)
    pixel_indices = np.arange(pixel_count, dtype=np.int64)
    energy = np.zeros(pixel_count, dtype=np.float64)

    rows, columns, values = [], [], []
    pair_batch = max(1, 131072 // pixel_count)
    for start in range(0, n_tx * n_rx, pair_batch):
        pair = np.arange(start, min(start + pair_batch, n_tx * n_rx), dtype=np.int64)
        tx_index, rx_index = np.divmod(pair, n_rx)
        transmit_x, transmit_z = tx[tx_index].T
        receive_x, receive_z = rx[rx_index].T
        distance_tx = np.hypot(pixel_x - transmit_x[:, None], pixel_z - transmit_z[:, None])
        distance_rx = np.hypot(pixel_x - receive_x[:, None], pixel_z - receive_z[:, None])
        arrival = (distance_tx + distance_rx) / geometry.sound_speed
        if receive_delay is not None:
            arrival += receive_delay[rx_index, None]
        delay = (arrival + (pulse_start - geometry.time_origin)) * geometry.sample_rate
        if np.any(~np.isfinite(delay)):
            raise ValueError("Echo delay must be finite for every element pair and pixel.")
        # Outside this interval neither fractional impulse reaches the recording.
        delay = np.clip(delay, -length, n_samples)
        lower = np.floor(delay).astype(np.int64)
        alpha = delay - lower
        before = (1.0 - alpha).astype(np.float32)
        after = alpha.astype(np.float32)
        energy += _response_energy(pulse, lower, before.astype(np.float64), after.astype(np.float64), n_samples)
        for offset, weight in ((0, before), (1, after)):
            impulse = lower + offset
            visible = (impulse >= first_impulse) & (impulse <= last_impulse) & (weight > 0)
            time_index = impulse - first_impulse
            rows.append((pair[:, None] * extended_count + time_index)[visible])
            columns.append(np.broadcast_to(pixel_indices, visible.shape)[visible])
            values.append(weight[visible])

    if np.any(energy > np.finfo(np.float32).max):
        raise ValueError("Matched response energy exceeds float32 range. Rescale the pulse.")
    indices = torch.from_numpy(np.stack((np.concatenate(rows), np.concatenate(columns))))
    weights = torch.from_numpy(np.concatenate(values))
    shape = (n_tx * n_rx * extended_count, pixel_count)
    transport = torch.sparse_coo_tensor(indices, weights, shape).coalesce()
    normalization = torch.from_numpy(np.maximum(energy, 0.0).astype(np.float32)).reshape(height, width)
    return transport, normalization
