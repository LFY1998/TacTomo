"""Bounded fractional delays for plane-wave RF and coherent beamforming."""

from __future__ import annotations

import math

import numpy as np
import torch

from . import _plane_wave_cuda


_MAX_TILE_VALUES = 1 << 19


class PlaneWaveCoordinates:
    def __init__(self, geometry, device):
        self.shape = geometry.image_shape
        self.n_tx, self.n_rx, self.samples = geometry.measurement_shape
        self.device = device
        x0, z0 = geometry.image_origin
        dz, dx = geometry.pixel_spacing
        height, width = self.shape
        dtype = torch.float64
        x = x0 + dx * torch.arange(width, dtype=dtype, device=device)
        z = z0 + dz * torch.arange(height, dtype=dtype, device=device)
        angles = torch.as_tensor(geometry.transmit_angles, dtype=dtype, device=device)
        receivers = np.asarray(geometry.receive_positions)
        self.sample_rate = geometry.sample_rate
        self.samples_per_meter = self.sample_rate / geometry.sound_speed
        self.time_origin = np.asarray(geometry.time_origin)
        receive_delay = geometry.receive_delay
        receive_bound = 0 if receive_delay is None else max(map(abs, receive_delay)) * self.sample_rate
        # A conservative bound catches overflow before constructing or indexing delays.
        x_bound = max(abs(x0), abs(x0 + dx * (width - 1)))
        z_bound = max(abs(z0), abs(z0 + dz * (height - 1)))
        longest = 2 * (x_bound + z_bound) + np.abs(receivers).max(axis=0).sum()
        self.delay_bound = longest * self.samples_per_meter + receive_bound
        if not math.isfinite(self.delay_bound):
            raise ValueError("Plane-wave delays must be finite in sample units.")
        self.x = x.repeat(height)
        self.z = z.repeat_interleave(width)
        self.sin = angles.sin()
        self.cos = angles.cos()
        self.rx_x = torch.as_tensor(receivers[:, 0].copy(), device=device)
        self.rx_z = torch.as_tensor(receivers[:, 1].copy(), device=device)
        self.receive_delay = (
            None if receive_delay is None else torch.as_tensor(np.asarray(receive_delay) * self.sample_rate, device=device)
        )
        self.zero_bias = self.timing_bias(0.0, 0)

    def timing_bias(self, pulse_start, padding):
        bias = (pulse_start - self.time_origin) * self.sample_rate + padding
        if not math.isfinite(float(np.abs(bias).max()) + float(self.delay_bound)):
            raise ValueError("Plane-wave timing offsets must be finite in sample units.")
        return torch.as_tensor(bias, device=self.device)

    def paths(self, block):
        x, z = self.x[block], self.z[block]
        out = self.sin[:, None] * x + self.cos[:, None] * z
        dx, dz = x - self.rx_x[:, None], z - self.rx_z[:, None]
        back = torch.hypot(dx, dz) * self.samples_per_meter
        if self.receive_delay is not None:
            back.add_(self.receive_delay[:, None])
        return out * self.samples_per_meter, back, dx, dz


class PlaneWaveDelay:
    """Implicit linear interpolation and its transpose over ordered channel pairs."""

    def __init__(self, coordinates, *, pulse_start=0.0, padding=0, normalize=False, f_number=None, window="boxcar"):
        self.coordinates = coordinates
        self.shape = coordinates.shape
        self.pixels = math.prod(self.shape)
        self.n_rx = coordinates.n_rx
        self.pairs = coordinates.n_tx * coordinates.n_rx
        self.samples = coordinates.samples + padding
        self.measurement_shape = (coordinates.n_tx, coordinates.n_rx, self.samples)
        self.bias = coordinates.zero_bias if pulse_start == 0.0 and not padding else coordinates.timing_bias(pulse_start, padding)
        self.normalize = normalize
        self.f_number = f_number
        self.window = window

    def _record_geometry(self):
        if self.bias.is_cuda:
            stream = torch.cuda.current_stream(self.bias.device)
            coords = self.coordinates
            for tensor in (self.bias, coords.x, coords.z, coords.sin, coords.cos, coords.rx_x, coords.rx_z):
                tensor.record_stream(stream)
            if coords.receive_delay is not None:
                coords.receive_delay.record_stream(stream)

    def _paths(self, block):
        transmit, receive, dx, dz = self.coordinates.paths(block)
        weight = None
        if self.f_number is not None:
            # The dynamic aperture uses the depth relative to each receiver.
            offset = dx.abs()
            radius = (0.5 * dz) / self.f_number
            in_aperture = (dz >= 0) & (offset <= radius)
            if self.window in ("hann", "tukey25"):
                ratio = (offset / torch.where(radius > 0, radius, 1.0)).clamp(0, 1)
                if self.window == "tukey25":
                    ratio = (4 * ratio - 3).clamp_min(0)
                weight = torch.where(in_aperture, 0.5 * (1 + torch.cos(math.pi * ratio)), 0.0)
            else:
                weight = in_aperture.to(dtype=torch.float32)
        return transmit + self.bias[:, None], receive, weight

    def _tiles(self, batch):
        budget = max(1, _MAX_TILE_VALUES // max(1, batch))
        pair_step = min(self.pairs, budget, 128)
        pixel_step = max(1, budget // max(pair_step, self.n_rx, self.coordinates.n_tx))
        return pixel_step, pair_step

    def _stencils(self, block, pair_step):
        out, back, aperture = self._paths(block)
        for start in range(0, self.pairs, pair_step):
            stop = min(start + pair_step, self.pairs)
            pair = torch.arange(start, stop, device=out.device)
            tx = torch.div(pair, self.n_rx, rounding_mode="floor")
            rx = pair.remainder(self.n_rx)
            delay = (out.index_select(0, tx) + back.index_select(0, rx)).clamp(-1, self.samples)
            lower = delay.floor().to(dtype=torch.int64)
            fraction = delay - lower
            weight = 1.0 if aperture is None else aperture.index_select(0, rx)
            yield slice(start, stop), lower, fraction, weight

    def _weights(self, lower, fraction, aperture):
        upper = lower + 1
        left = (aperture * (1 - fraction) * (lower >= 0) * (lower < self.samples)).to(dtype=torch.float32)
        right = (aperture * fraction * (upper < self.samples)).to(dtype=torch.float32)
        return lower.clamp(0, self.samples - 1), upper.clamp(0, self.samples - 1), left, right

    def _gather(self, rf, block, pair_step, *, weight_only=False):
        width = block.stop - block.start
        mass = rf.new_zeros(width) if self.normalize else None
        image = rf.new_zeros((rf.shape[0], width)) if not weight_only else None
        for pairs, lower, fraction, aperture in self._stencils(block, pair_step):
            before, after, left, right = self._weights(lower, fraction, aperture)
            if self.normalize:
                mass += (left + right).sum(dim=0)
            if not weight_only:
                rows = rf[:, pairs]
                i = before.expand(rf.shape[0], -1, -1)
                j = after.expand(rf.shape[0], -1, -1)
                early = torch.where(left != 0, rows.gather(2, i) * left, 0.0)
                late = torch.where(right != 0, rows.gather(2, j) * right, 0.0)
                image += (early + late).sum(dim=1)
        return image, mass

    def _scatter(self, image, rf, block, pair_step):
        image = image[:, block]
        if self.normalize:
            _, mass = self._gather(rf, block, pair_step, weight_only=True)
            image = image / torch.where(mass > 0, mass, 1.0)
        for pairs, lower, fraction, aperture in self._stencils(block, pair_step):
            before, after, left, right = self._weights(lower, fraction, aperture)
            rows = rf[:, pairs]
            early = torch.where(left != 0, image[:, None] * left, 0.0)
            late = torch.where(right != 0, image[:, None] * right, 0.0)
            rows.scatter_add_(2, before.expand(image.shape[0], -1, -1), early)
            rows.scatter_add_(2, after.expand(image.shape[0], -1, -1), late)

    def evaluate(self, data, transpose):
        prefix = data.shape[:-3] if transpose else data.shape[:-2]
        output_shape = self.shape if transpose else self.measurement_shape
        if not data.numel():
            return data.new_empty((*prefix, *output_shape))
        batch = math.prod(prefix)
        self._record_geometry()
        if data.is_cuda and _plane_wave_cuda.available(transpose, data.device.index):
            return _plane_wave_cuda.evaluate_cuda(self, data, transpose, batch).reshape(*prefix, *output_shape)
        pixel_step, pair_step = self._tiles(batch)
        if transpose:
            rf = data.reshape(batch, self.pairs, self.samples)
            image = data.new_empty((batch, self.pixels))
        else:
            image = data.reshape(batch, self.pixels)
            rf = data.new_zeros((batch, self.pairs, self.samples))
        for start in range(0, self.pixels, pixel_step):
            block = slice(start, min(start + pixel_step, self.pixels))
            if transpose:
                part, mass = self._gather(rf, block, pair_step)
                image[:, block] = part / torch.where(mass > 0, mass, 1.0) if self.normalize else part
            else:
                self._scatter(image, rf, block, pair_step)
        result = image if transpose else rf
        return result.reshape(*prefix, *output_shape)

    def echo_energy(self, coefficients):
        """Sum the energy of a unit echo clipped to the recording window."""
        self._record_geometry()
        output = self.bias.new_empty(self.pixels)
        pixel_step, pair_step = self._tiles(1)
        for start in range(0, self.pixels, pixel_step):
            block = slice(start, min(start + pixel_step, self.pixels))
            energy = output.new_zeros(block.stop - start)
            for _, lower, fraction, _ in self._stencils(block, pair_step):
                scale, center, residual = coefficients[lower + 1].unbind(-1)
                energy += (scale * (fraction - center).square() + residual).sum(dim=0)
            output[block] = energy
        return output.reshape(self.shape)


def pulse_energy_coefficients(pulse, samples):
    """Clip the interpolated template and write its energy as a sum of squares."""
    count = pulse.numel()
    wave = torch.nn.functional.pad(pulse.double(), (1, 1))
    before = wave[1:]
    difference = wave[:-1] - before
    lower = torch.arange(-count, samples + 1, device=pulse.device)
    bounds = torch.stack(((-lower).clamp_min(0), (samples - lower).clamp_max(count + 1)), dim=1)
    intervals, inverse = torch.unique(bounds, dim=0, return_inverse=True)
    offsets = torch.arange(count + 1, device=pulse.device)
    interval_batch = max(1, (1 << 18) // (count + 1))
    coefficients = []
    for block in intervals.split(interval_batch):
        start, stop = block.unbind(dim=1)
        visible = (offsets >= start[:, None]) & (offsets < stop[:, None])
        prefix = torch.where(visible, before, 0.0)
        delta = torch.where(visible, difference, 0.0)
        scale = delta.square().sum(dim=1)
        center = -(prefix * delta).sum(dim=1) / torch.where(scale > 0, scale, 1)
        residual = prefix + center[:, None] * delta
        coefficients.append(torch.stack((scale, center, residual.square().sum(dim=1)), dim=1))
    return torch.cat(coefficients)[inverse]
