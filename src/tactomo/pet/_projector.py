"""Compute finite detector-to-detector intersection lengths and PET weights."""

from __future__ import annotations

import torch

from ._timing import spatial_timing, timed_segments
from .geometry import RingGeometry
from .tof import PETTimeOfFlight


def _axis_crossings(origin, direction, edges):
    stationary = direction == 0
    in_bounds = (origin >= edges[0]) & (origin < edges[-1])
    safe = torch.where(stationary, 1.0, direction)
    crossings = (edges - origin[:, None]) / safe[:, None]
    lower = torch.where(stationary, -torch.inf, torch.minimum(crossings[:, 0], crossings[:, -1]))
    upper = torch.where(stationary, torch.inf, torch.maximum(crossings[:, 0], crossings[:, -1]))
    crossings.masked_fill_(stationary[:, None], -torch.inf)
    return lower, upper, crossings, ~stationary | in_bounds


def _intersections(start, direction, x_edges, y_edges, spacing):
    x0, y0 = start.T
    dx, dy = direction.T
    x_min, x_max, tx, x_valid = _axis_crossings(x0, dx, x_edges)
    y_min, y_max, ty, y_valid = _axis_crossings(y0, dy, y_edges)
    entry = torch.maximum(x_min, y_min).clamp_min(0)
    exit = torch.minimum(x_max, y_max).clamp_max(1)
    valid = x_valid & y_valid & (entry < exit)
    entry, exit = torch.where(valid, entry, 0.0), torch.where(valid, exit, 0.0)

    times = torch.cat((tx, ty, entry[:, None], exit[:, None]), dim=1)
    times = times.clamp_(entry[:, None], exit[:, None]).sort(dim=1).values
    midpoint = 0.5 * times[:, :-1] + 0.5 * times[:, 1:]
    distance = torch.hypot(dx, dy)
    length = torch.diff(times) * distance[:, None]

    # Midpoints locate each open segment in the piecewise constant grid.
    height, width = len(y_edges) - 1, len(x_edges) - 1
    spacing_y, spacing_x = spacing
    x = ((x0[:, None] + dx[:, None] * midpoint) / spacing_x + width / 2).floor_()
    y = ((y0[:, None] + dy[:, None] * midpoint) / spacing_y + height / 2).floor_()
    x = x.clamp_(0, width - 1).to(torch.int64)
    y = y.clamp_(0, height - 1).to(torch.int64)
    return y * width + x, length, midpoint, distance


def build_system_matrix(
    geometry: RingGeometry, attenuation: torch.Tensor | None, sensitivity: torch.Tensor, tof: PETTimeOfFlight | None = None,
) -> torch.Tensor:
    height, width = geometry.image_shape
    dy, dx = geometry.pixel_spacing
    device = sensitivity.device
    x_edges = (torch.arange(width + 1, dtype=torch.float64, device=device) - width / 2) * dx
    y_edges = (torch.arange(height + 1, dtype=torch.float64, device=device) - height / 2) * dy
    positions = torch.as_tensor(geometry.detector_positions_xy_mm, device=device)
    radius = geometry.detector_radius
    if radius is None:
        radius = torch.hypot(*positions.T).max()
    roundoff = 8 * torch.finfo(torch.float64).eps * radius
    pairs = torch.tensor(geometry.detector_pairs, dtype=torch.int64, device=device)
    if tof is not None:
        edges, sigma, bias = spatial_timing(tof, geometry.n_lors, device=device)
    if attenuation is not None:
        attenuation = attenuation.reshape(-1)

    invalid_weights = torch.zeros((), dtype=torch.bool, device=device)
    rows, pixels, values = [], [], []
    chunk = max(1, 131072 // (height + width + 4))
    for index in range(0, geometry.n_lors, chunk):
        detectors = pairs[index:index + chunk]
        start = positions[detectors[:, 0]]
        delta = positions[detectors[:, 1]] - start
        # Resolve nearly stationary grid axes without discarding a short LOR.
        magnitude = delta.abs()
        delta.masked_fill_((magnitude < roundoff) & (magnitude < magnitude.amax(dim=1, keepdim=True)), 0.0)
        pixel, length, midpoint, distance = _intersections(start, delta, x_edges, y_edges, geometry.pixel_spacing)
        exposure = geometry.dwell_time * sensitivity[index:index + len(detectors)]
        if attenuation is not None:
            # The two photon paths partition the finite LOR. Their survival
            # factors multiply into this shared transmission for every pixel.
            exposure = exposure * (-(attenuation[pixel] * length).sum(dim=1)).exp()
        weights = length * exposure[:, None]
        invalid_weights |= (~torch.isfinite(weights) | (weights > torch.finfo(torch.float32).max)).any()

        stored_weights = weights.to(torch.float32)
        ray, segment = torch.nonzero(stored_weights, as_tuple=True)
        if tof is None:
            rows.append(ray + index)
            pixels.append(pixel[ray, segment])
            values.append(stored_weights[ray, segment])
        elif ray.numel():
            center = (midpoint[ray, segment] - 0.5) * distance[ray] + bias[ray + index]
            for element, timing_bin, fraction in timed_segments(center, length[ray, segment], edges, sigma):
                source_ray, source_segment = ray[element], segment[element]
                mass = (weights[source_ray, source_segment] * fraction).to(torch.float32)
                keep = mass > 0
                rows.append((source_ray[keep] + index) * tof.n_bins + timing_bin[keep])
                pixels.append(pixel[source_ray[keep], source_segment[keep]])
                values.append(mass[keep])

    if bool(invalid_weights):
        raise ValueError("PET system weights must be finite and representable in float32.")
    if rows:
        indices = torch.stack((torch.cat(rows), torch.cat(pixels)))
        coefficients = torch.cat(values)
    else:
        indices = torch.empty((2, 0), dtype=torch.int64, device=device)
        coefficients = torch.empty(0, dtype=torch.float32, device=device)
    n_rows = geometry.n_lors if tof is None else geometry.n_lors * tof.n_bins
    matrix = torch.sparse_coo_tensor(indices, coefficients, (n_rows, height * width), device=device)
    return matrix.coalesce()
