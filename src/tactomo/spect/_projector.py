"""Assemble a sparse 2D parallel-hole emission system matrix."""

from __future__ import annotations

import math

import torch

from ._depth_response import DepthSampling, view_vectors
from .geometry import ParallelHoleGeometry


def _clip_axis(origin, direction, edges):
    stationary = direction == 0.0
    on_grid = (origin >= edges[0]) & (origin < edges[-1])
    safe = torch.where(stationary, 1.0, direction)
    crossings = (edges[None] - origin[:, None]) / safe[:, None]
    entry = torch.where(stationary, -torch.inf, torch.minimum(crossings[:, 0], crossings[:, -1]))
    exit = torch.where(stationary, torch.inf, torch.maximum(crossings[:, 0], crossings[:, -1]))
    # A stationary dimension contributes no internal crossings.
    crossings.masked_fill_(stationary[:, None], -torch.inf)
    return entry, exit, crossings, (~stationary | on_grid)


def _segments(cosine, sine, u, x_edges, y_edges, spacing, detector_plane):
    x0, y0 = -sine * u, cosine * u
    x_entry, x_exit, x_crossings, x_possible = _clip_axis(x0, cosine, x_edges)
    y_entry, y_exit, y_crossings, y_possible = _clip_axis(y0, sine, y_edges)
    entry, exit = torch.maximum(x_entry, y_entry), torch.minimum(x_exit, y_exit)
    if detector_plane is not None:
        exit = torch.minimum(exit, detector_plane)
    valid = (exit > entry) & x_possible & y_possible
    entry, exit = torch.where(valid, entry, 0.0), torch.where(valid, exit, 0.0)
    crossings = torch.cat((x_crossings, y_crossings), dim=1)
    crossings = crossings.clamp_(entry[:, None], exit[:, None]).sort(dim=1).values

    lower, upper = crossings[:, :-1], crossings[:, 1:]
    midpoint = lower * 0.5 + upper * 0.5
    height, width = len(y_edges) - 1, len(x_edges) - 1
    dy, dx = spacing
    x = ((x0[:, None] + cosine[:, None] * midpoint) / dx + width * 0.5).floor_()
    y = ((y0[:, None] + sine[:, None] * midpoint) / dy + height * 0.5).floor_()
    pixel = y.clamp_(0, height - 1).long() * width + x.clamp_(0, width - 1).long()
    return pixel, upper - lower, midpoint


def _integrated_transmission(pixel, length, attenuation):
    if attenuation is None:
        return length
    mu = attenuation[pixel]
    # The ray parameter increases toward the detector. Compute the optical
    # depth of downstream segments and integrate survival within each cell.
    depth = mu * length
    downstream = torch.zeros_like(depth)
    downstream[:, :-1] = depth[:, 1:].flip((1,)).cumsum(dim=1).flip((1,))
    attenuating = mu > 0
    integral = -torch.expm1(-depth) / torch.where(attenuating, mu, 1)
    return torch.where(attenuating, integral, length) * (-downstream).exp()


def _entries(rows, pixels, weights):
    ray, segment = (weights > 0).nonzero(as_tuple=True)
    return torch.stack((rows[ray, segment], pixels[ray, segment])), weights[ray, segment]


@torch.inference_mode(False)
def build_system_matrix(
    geometry: ParallelHoleGeometry,
    attenuation: torch.Tensor | None,
    depths: DepthSampling | None = None,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Trace rays and coalesce float32 coefficients on the compute device."""
    height, width = geometry.image_shape
    dy, dx = geometry.pixel_spacing
    detector_count = geometry.n_detectors if depths is None else depths.ideal_bins
    first_bin = 0 if depths is None else depths.first_bin
    quadrature_count = geometry.rays_per_bin
    x_edges = (torch.arange(width + 1, dtype=torch.float64, device=device) - width * 0.5) * dx
    y_edges = (torch.arange(height + 1, dtype=torch.float64, device=device) - height * 0.5) * dy
    cosine, sine = (torch.as_tensor(vector, device=device) for vector in view_vectors(geometry))
    radius = (
        None if geometry.orbit_radius_mm is None
        else torch.tensor(geometry.orbit_radius_mm, dtype=torch.float64, device=device)
    )
    dwell_time = torch.tensor(geometry.dwell_time, dtype=torch.float64, device=device)
    detector_offsets = torch.tensor(geometry.detector_offsets_mm, dtype=torch.float64, device=device)
    quadrature = geometry.detector_spacing / quadrature_count
    normalization = geometry.detector_efficiency * quadrature / (dy * dx)
    if not math.isfinite(normalization):
        raise ValueError("The detector and pixel spacings yield an invalid count scale.")

    index_parts, weight_parts = [], []
    ray_count = geometry.n_angles * detector_count * quadrature_count
    crossing_budget = 2**20 if device.type == "cuda" else 2**17
    chunk_size = max(1, crossing_budget // (height + width + 2))
    if attenuation is not None:
        attenuation = attenuation.reshape(-1)
    if depths is not None:
        near = torch.as_tensor(depths.near, device=device)
        intervals = torch.as_tensor(depths.intervals, device=device)
        depth_pitch = torch.as_tensor(depths.depth_pitch, device=device)

    valid_weights = torch.ones((), dtype=torch.bool, device=device)
    for start in range(0, ray_count, chunk_size):
        rays = torch.arange(start, min(start + chunk_size, ray_count), device=device)
        detector_cells = rays // quadrature_count
        views, bins = detector_cells // detector_count, detector_cells % detector_count
        subray = rays % quadrature_count
        sub_bin = (subray.double() + 0.5) / quadrature_count - 0.5
        u = ((bins + first_bin).double() - (geometry.n_detectors - 1) * 0.5 + sub_bin) * geometry.detector_spacing
        u += detector_offsets[views]
        pixels, lengths, midpoint = _segments(
            cosine[views], sine[views], u, x_edges, y_edges, geometry.pixel_spacing,
            None if radius is None else radius[views],
        )
        weights = _integrated_transmission(pixels, lengths, attenuation)
        weights *= (dwell_time[views] * normalization)[:, None]
        valid_weights &= (torch.isfinite(weights) & (weights <= torch.finfo(torch.float32).max)).all()
        if depths is None:
            index, mass = _entries(detector_cells[:, None].expand_as(pixels), pixels, weights.float())
            index_parts.append(index)
            weight_parts.append(mass)
        else:
            coordinate = (near[views, None] - midpoint) / depth_pitch[views, None]
            coordinate = torch.minimum(coordinate.clamp_min_(0), intervals[views, None])
            lower = torch.minimum(coordinate.long(), intervals[views, None] - 1)
            fraction = coordinate - lower
            row = (((views[:, None] * depths.depth_bins + lower) * quadrature_count) + subray[:, None]) * detector_count
            row += bins[:, None]
            for index, coefficient in ((row, 1 - fraction), (row + quadrature_count * detector_count, fraction)):
                represented, mass = _entries(index, pixels, (weights * coefficient).float())
                index_parts.append(represented)
                weight_parts.append(mass)

    if not bool(valid_weights):
        raise ValueError("Geometry count weights must be finite and representable in float32.")
    rows = geometry.n_angles * detector_count
    if depths is not None:
        rows *= depths.depth_bins * quadrature_count
    matrix = torch.sparse_coo_tensor(
        torch.cat(index_parts, dim=1), torch.cat(weight_parts), (rows, height * width), device=device,
    ).coalesce()
    if not bool(torch.isfinite(matrix.values()).all()):
        raise ValueError("Aggregated count weights exceed the float32 range.")
    return matrix
