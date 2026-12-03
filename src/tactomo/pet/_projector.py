"""Compute finite detector-to-detector intersection lengths and PET weights."""

from __future__ import annotations

import numpy as np
import torch

from ._timing import spatial_timing, timed_segments
from .geometry import RingGeometry
from .tof import PETTimeOfFlight


def _axis_crossings(origin, direction, edges):
    stationary = direction == 0
    in_bounds = (origin >= edges[0]) & (origin < edges[-1])
    safe = np.where(stationary, 1.0, direction)
    crossings = (edges - origin[:, None]) / safe[:, None]
    lower = np.where(stationary, -np.inf, np.minimum(crossings[:, 0], crossings[:, -1]))
    upper = np.where(stationary, np.inf, np.maximum(crossings[:, 0], crossings[:, -1]))
    crossings[stationary] = -np.inf
    return lower, upper, crossings, ~stationary | in_bounds


def _intersections(start, direction, x_edges, y_edges, spacing):
    x0, y0 = start.T
    dx, dy = direction.T
    x_min, x_max, tx, x_valid = _axis_crossings(x0, dx, x_edges)
    y_min, y_max, ty, y_valid = _axis_crossings(y0, dy, y_edges)
    entry = np.maximum(0.0, np.maximum(x_min, y_min))
    exit = np.minimum(1.0, np.minimum(x_max, y_max))
    valid = x_valid & y_valid & (entry < exit)
    entry, exit = np.where(valid, entry, 0.0), np.where(valid, exit, 0.0)

    times = np.concatenate((tx, ty, entry[:, None], exit[:, None]), axis=1)
    np.clip(times, entry[:, None], exit[:, None], out=times)
    times.sort(axis=1)
    midpoint = 0.5 * times[:, :-1] + 0.5 * times[:, 1:]
    length = np.diff(times) * np.hypot(dx, dy)[:, None]

    # Midpoints locate each open segment in the piecewise constant grid.
    height, width = len(y_edges) - 1, len(x_edges) - 1
    spacing_y, spacing_x = spacing
    x = np.floor((x0[:, None] + dx[:, None] * midpoint) / spacing_x + width / 2)
    y = np.floor((y0[:, None] + dy[:, None] * midpoint) / spacing_y + height / 2)
    x = x.clip(0, width - 1).astype(np.int64)
    y = y.clip(0, height - 1).astype(np.int64)
    return y * width + x, length, midpoint


def build_system_matrix(
    geometry: RingGeometry, attenuation: np.ndarray | None, sensitivity: np.ndarray, tof: PETTimeOfFlight | None = None,
) -> torch.Tensor:
    height, width = geometry.image_shape
    dy, dx = geometry.pixel_spacing
    x_edges = (np.arange(width + 1, dtype=np.float64) - width / 2) * dx
    y_edges = (np.arange(height + 1, dtype=np.float64) - height / 2) * dy
    positions = geometry.detector_positions_xy_mm
    radius = geometry.detector_radius
    if radius is None:
        radius = np.hypot(positions[:, 0], positions[:, 1]).max()
    roundoff = 8 * np.finfo(np.float64).eps * radius
    pairs = np.asarray(geometry.detector_pairs, dtype=np.int64)
    if tof is not None:
        edges, sigma, bias = spatial_timing(tof, geometry.n_lors)
    if attenuation is not None:
        attenuation = attenuation.reshape(-1)

    rows, pixels, values = [], [], []
    chunk = max(1, 131072 // (height + width + 4))
    for index in range(0, geometry.n_lors, chunk):
        detectors = pairs[index:index + chunk]
        start = positions[detectors[:, 0]]
        delta = positions[detectors[:, 1]] - start
        # Resolve nearly stationary grid axes without discarding a short LOR.
        magnitude = np.abs(delta)
        delta[(magnitude < roundoff) & (magnitude < magnitude.max(axis=1, keepdims=True))] = 0.0
        pixel, length, midpoint = _intersections(start, delta, x_edges, y_edges, geometry.pixel_spacing)
        with np.errstate(over="ignore", invalid="ignore"):
            exposure = geometry.dwell_time * sensitivity[index:index + len(detectors)]
            if attenuation is not None:
                # The two photon paths partition the finite LOR. Their survival
                # factors multiply into this shared transmission for every pixel.
                exposure = exposure * np.exp(-np.sum(attenuation[pixel] * length, axis=1))
            weights = length * exposure[:, None]

        if np.any(~np.isfinite(weights)) or np.any(weights > np.finfo(np.float32).max):
            raise ValueError("PET system weights must be finite and representable in float32.")
        ray, segment = np.nonzero(weights.astype(np.float32))
        if tof is None:
            rows.append(ray + index)
            pixels.append(pixel[ray, segment])
            values.append(weights[ray, segment].astype(np.float32))
        elif ray.size:
            distance = np.hypot(delta[:, 0], delta[:, 1])
            center = (midpoint[ray, segment] - 0.5) * distance[ray] + bias[ray + index]
            for element, timing_bin, fraction in timed_segments(center, length[ray, segment], edges, sigma):
                source_ray, source_segment = ray[element], segment[element]
                mass = (weights[source_ray, source_segment] * fraction).astype(np.float32)
                keep = mass > 0
                rows.append((source_ray[keep] + index) * tof.n_bins + timing_bin[keep])
                pixels.append(pixel[source_ray[keep], source_segment[keep]])
                values.append(mass[keep])

    if rows:
        indices = torch.from_numpy(np.stack((np.concatenate(rows), np.concatenate(pixels))))
        coefficients = torch.from_numpy(np.concatenate(values))
    else:
        indices = torch.empty((2, 0), dtype=torch.int64, device="cpu")
        coefficients = torch.empty(0, dtype=torch.float32, device="cpu")
    n_rows = geometry.n_lors if tof is None else geometry.n_lors * tof.n_bins
    matrix = torch.sparse_coo_tensor(indices, coefficients, (n_rows, height * width), device="cpu")
    return matrix.coalesce()
