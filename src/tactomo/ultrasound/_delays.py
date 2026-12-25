"""Sparse fractional echo delays and per-pixel matched response energy."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .geometry import PulseEchoGeometry


def _response_energy(waveform, lower, before, after, n_samples):
    energy = torch.zeros_like(before)
    for offset, (current, previous) in enumerate(zip(waveform[1:], waveform[:-1])):
        sample = lower + offset
        # Sum only received samples, so a large peak outside the window
        # cannot erase the small received tail through prefix subtraction.
        value = before * current + after * previous
        energy += torch.where((sample >= 0) & (sample < n_samples), value.square(), 0.0)
    return energy.sum(dim=0)


@torch.inference_mode(False)
def build_delay_operator(geometry: PulseEchoGeometry, pulse: torch.Tensor, pulse_start: float):
    height, width = geometry.image_shape
    dz, dx = geometry.pixel_spacing
    x0, z0 = geometry.image_origin
    device = pulse.device
    waveform = F.pad(pulse.double(), (1, 1))
    tx = waveform.new_tensor(geometry.transmit_positions)
    rx = waveform.new_tensor(geometry.receive_positions)
    receive_delay = None if geometry.receive_delay is None else waveform.new_tensor(geometry.receive_delay)
    n_tx, n_rx, n_samples = geometry.measurement_shape
    length = pulse.numel()
    last_impulse = n_samples - 1
    first_impulse = 1 - length
    extended_count = n_samples + length - 1
    pixel_count = height * width

    pixel_x = (x0 + dx * torch.arange(width, device=device, dtype=waveform.dtype)).repeat(height)
    pixel_z = (z0 + dz * torch.arange(height, device=device, dtype=waveform.dtype)).repeat_interleave(width)
    pixel_indices = torch.arange(pixel_count, device=device)
    energy = waveform.new_zeros(pixel_count)
    finite = torch.ones((), device=device, dtype=torch.bool)

    rows, columns, values = [], [], []
    pair_batch = max(1, 131072 // pixel_count)
    for start in range(0, n_tx * n_rx, pair_batch):
        pair = torch.arange(start, min(start + pair_batch, n_tx * n_rx), device=device)
        tx_index, rx_index = pair // n_rx, pair % n_rx
        transmit_x, transmit_z = tx[tx_index].T
        receive_x, receive_z = rx[rx_index].T
        distance_tx = torch.hypot(pixel_x - transmit_x[:, None], pixel_z - transmit_z[:, None])
        distance_rx = torch.hypot(pixel_x - receive_x[:, None], pixel_z - receive_z[:, None])
        arrival = (distance_tx + distance_rx) / geometry.sound_speed
        if receive_delay is not None:
            arrival += receive_delay[rx_index, None]
        delay = (arrival + (pulse_start - geometry.time_origin)) * geometry.sample_rate
        valid = torch.isfinite(delay)
        finite &= valid.all()
        # Outside this interval neither fractional impulse reaches the recording.
        delay = torch.where(valid, delay, -length).clamp_(-length, n_samples)
        lower = delay.floor().long()
        alpha = delay - lower
        before = (1.0 - alpha).float()
        after = alpha.float()
        energy += _response_energy(waveform, lower, before.double(), after.double(), n_samples)
        for offset, weight in ((0, before), (1, after)):
            impulse = lower + offset
            visible = (impulse >= first_impulse) & (impulse <= last_impulse) & (weight > 0)
            time_index = impulse - first_impulse
            rows.append((pair[:, None] * extended_count + time_index)[visible])
            columns.append(pixel_indices.expand_as(visible)[visible])
            values.append(weight[visible])

    if not bool(finite):
        raise ValueError("Echo delay must be finite for every element pair and pixel.")
    if bool((energy > torch.finfo(torch.float32).max).any()):
        raise ValueError("Matched response energy exceeds float32 range. Rescale the pulse.")
    indices = torch.stack((torch.cat(rows), torch.cat(columns)))
    weights = torch.cat(values)
    shape = (n_tx * n_rx * extended_count, pixel_count)
    transport = torch.sparse_coo_tensor(indices, weights, shape, device=device).coalesce()
    normalization = energy.float().reshape(height, width)
    return transport, normalization
