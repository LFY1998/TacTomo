"""Factor a distance-dependent detector response along rays and detector bins."""

from dataclasses import dataclass, replace
import math

import numpy as np
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class DepthSampling:
    """Sampling coordinates shared by the sparse transport and detector response."""

    near: np.ndarray
    intervals: np.ndarray
    depth_pitch: np.ndarray
    first_bin: int
    ideal_bins: int
    depth_bins: int


def view_vectors(geometry):
    cosine, sine = np.cos(geometry.angles), np.sin(geometry.angles)
    cosine[np.abs(cosine) < 1e-12] = 0
    sine[np.abs(sine) < 1e-12] = 0
    return cosine, sine


def sample_depths(geometry, collimator):
    cosine, sine = view_vectors(geometry)
    height, width = geometry.image_shape
    dy, dx = geometry.pixel_spacing
    x_extent, y_extent = width * dx / 2, height * dy / 2
    normal = np.abs(cosine) * x_extent + np.abs(sine) * y_extent
    near = np.minimum(geometry.orbit_radius_mm, normal)
    span = near + normal
    count = np.ceil(span / collimator.depth_step_mm)
    if not np.all(np.isfinite(count) & (count < 2**31)):
        raise ValueError("The image extent and depth_step_mm yield too many collimator depth samples.")
    intervals = np.maximum(1, count.astype(np.int64))
    depth_bins = int(intervals.max()) + 1

    # Trace also the ideal rays outside the recorded panel. Some of their
    # detector response enters edge bins, especially on a truncated panel.
    extent = np.abs(sine) * x_extent + np.abs(cosine) * y_extent
    pitch = geometry.detector_spacing
    center = (geometry.n_detectors - 1) * 0.5 - np.asarray(geometry.detector_offsets_mm) / pitch
    # Bound the union across views by the same tail support used below. A
    # large offset in one view must not expand all the other views' buffers.
    far = (np.asarray(geometry.orbit_radius_mm) + normal).max()
    sigma = math.hypot(collimator._geometric_fwhm(far), collimator.intrinsic_fwhm_mm) / math.sqrt(8 * math.log(2))
    tail_width = 6.5 * (sigma / pitch) + 1
    if not math.isfinite(tail_width):
        raise ValueError("Modeled collimator resolution exceeds the finite detector sampling range.")
    tail = math.ceil(tail_width)
    first = max(-tail, math.floor(np.min(center - extent / pitch)))
    last = min(geometry.n_detectors - 1 + tail, math.ceil(np.max(center + extent / pitch)))
    if first > last:
        first = last = 0  # Finite zero-response support for wholly displaced panels.
    return DepthSampling(near, intervals, span / intervals, first, last - first + 1, depth_bins)


def detector_bin_response(geometry, collimator, sampling, *, device):
    """Bin-integrated Gaussian kernels and the origin of their linear convolution."""
    views, bins, rays = geometry.n_angles, geometry.n_detectors, geometry.rays_per_bin
    pitch = geometry.detector_spacing
    intervals = torch.as_tensor(sampling.intervals, device=device)
    near = torch.as_tensor(sampling.near, device=device)
    depth_pitch = torch.as_tensor(sampling.depth_pitch, device=device)
    radius_mm = torch.tensor(geometry.orbit_radius_mm, dtype=torch.float64, device=device)
    grid = torch.minimum(torch.arange(sampling.depth_bins, device=device), intervals[:, None])
    distance = (radius_mm - near)[:, None] + grid * depth_pitch[:, None]
    fwhm = collimator._geometric_fwhm(distance)
    intrinsic = torch.as_tensor(collimator.intrinsic_fwhm_mm, device=device, dtype=fwhm.dtype)
    sigma = torch.hypot(fwhm, intrinsic).flatten() / math.sqrt(8 * math.log(2))
    if not bool((torch.isfinite(sigma) & (sigma > 0)).all()):
        raise ValueError("Modeled collimator resolution must be positive and finite.")

    near_lag = 1 - sampling.ideal_bins - sampling.first_bin
    far_lag = bins - 1 - sampling.first_bin
    # Omit at most the two Gaussian tails beyond 6.5 standard deviations.
    # One bin of margin includes both the shifted sub-ray and the bin width.
    panel_support = max(abs(near_lag), abs(far_lag))
    radius = math.ceil(min(panel_support, 6.5 * (float(sigma.max()) / pitch) + 1))
    first_lag, last_lag = max(near_lag, -radius), min(far_lag, radius)
    if first_lag > last_lag:
        return torch.zeros((views * sampling.depth_bins * rays, 1, 1), dtype=torch.float32, device=device), 1 - sampling.ideal_bins

    subbin = (torch.arange(rays, dtype=torch.float64, device=device) + 0.5) / rays - 0.5
    lags = torch.arange(first_lag, last_lag + 1, dtype=torch.float64, device=device)
    separation = (lags - subbin[:, None]).abs() * pitch
    response = torch.empty((sigma.numel(), rays, len(lags)), dtype=torch.float32, device=device)
    bands_per_chunk = max(1, 2**20 // (rays * len(lags)))
    for first in range(0, sigma.numel(), bands_per_chunk):
        selected = slice(first, first + bands_per_chunk)
        denominator = sigma[selected, None, None] * math.sqrt(2)
        tail_left = torch.special.erfc((separation - pitch / 2) / denominator)
        tail_right = torch.special.erfc((separation + pitch / 2) / denominator)
        response[selected] = 0.5 * (tail_left - tail_right)
    return response.flatten(0, 1).unsqueeze(1), sampling.first_bin + first_lag


@dataclass(frozen=True)
class DepthTransport:
    """Fixed sparse line integrals, collimator kernels, and detector alignment."""

    matrix: torch.Tensor
    matrix_transpose: torch.Tensor
    kernels: torch.Tensor
    shape: tuple[int, int, int, int]
    image_shape: tuple[int, int]
    panel_bins: int
    origin: int

    def __deepcopy__(self, memo):
        # Clone the two CSR matrices directly, without accessing storage.
        return replace(
            self, matrix=self.matrix.clone(), matrix_transpose=self.matrix_transpose.clone(),
            kernels=self.kernels.clone(),
        )

    def to(self, device):
        return replace(
            self, matrix=self.matrix.to(device), matrix_transpose=self.matrix_transpose.to(device),
            kernels=self.kernels.to(device),
        )

    def _blur(self, data, *, transpose):
        views, bands, rays, ideal_bins = self.shape
        groups, _, kernel_width = self.kernels.shape
        length = ideal_bins + kernel_width - 1
        first, stop = max(0, self.origin), min(self.panel_bins, self.origin + length)
        start_on_buffer, end_on_buffer = first - self.origin, stop - self.origin
        if transpose:
            prefix = data.shape[:-2]
            padded = F.pad(data[..., first:stop], (start_on_buffer, length - end_on_buffer))
            expanded = padded[..., None, None, :].expand(*prefix, views, bands, rays, length)
            result = F.conv1d(expanded.reshape(-1, groups, length), self.kernels, groups=groups)
            return result.reshape(*prefix, *self.shape)
        prefix = data.shape[:-4]
        full = F.conv_transpose1d(data.reshape(-1, groups, ideal_bins), self.kernels, groups=groups)
        projection = full.reshape(*prefix, views, bands, rays, length).sum(dim=(-3, -2))
        return F.pad(projection[..., start_on_buffer:end_on_buffer], (first, self.panel_bins - stop))

    def evaluate(self, data, transpose):
        prefix = data.shape[:-2]
        matrix = self.matrix_transpose if transpose else self.matrix
        with torch.autocast(device_type=data.device.type, enabled=False):
            if transpose:
                data = self._blur(data, transpose=True)
            flat = data.reshape(-1, matrix.shape[1])
            result = torch.sparse.mm(matrix, flat.transpose(0, 1)).transpose(0, 1)
            if transpose:
                return result.reshape(*prefix, *self.image_shape)
            return self._blur(result.reshape(*prefix, *self.shape), transpose=False)
