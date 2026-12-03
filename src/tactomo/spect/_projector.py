"""Assemble a sparse 2D parallel-hole emission system matrix."""

from __future__ import annotations

import math

import numpy as np
import torch

from ._depth_response import DepthSampling, view_vectors
from .geometry import ParallelHoleGeometry


def _clip_axis(origin, direction, edges):
    stationary = direction == 0.0
    on_grid = (origin >= edges[0]) & (origin < edges[-1])
    safe = np.where(stationary, 1.0, direction)
    crossings = (edges[None] - origin[:, None]) / safe[:, None]
    entry = np.where(stationary, -np.inf, np.minimum(crossings[:, 0], crossings[:, -1]))
    exit = np.where(stationary, np.inf, np.maximum(crossings[:, 0], crossings[:, -1]))
    # A stationary dimension contributes no internal crossings.
    crossings[stationary] = -np.inf
    return entry, exit, crossings, (~stationary | on_grid)


def _segments(cosine, sine, u, x_edges, y_edges, spacing, detector_plane):
    x0, y0 = -sine * u, cosine * u
    x_entry, x_exit, x_crossings, x_possible = _clip_axis(x0, cosine, x_edges)
    y_entry, y_exit, y_crossings, y_possible = _clip_axis(y0, sine, y_edges)
    entry, exit = np.maximum(x_entry, y_entry), np.minimum(x_exit, y_exit)
    if detector_plane is not None:
        exit = np.minimum(exit, detector_plane)
    valid = (exit > entry) & x_possible & y_possible
    entry, exit = np.where(valid, entry, 0.0), np.where(valid, exit, 0.0)
    crossings = np.concatenate((x_crossings, y_crossings), axis=1)
    np.clip(crossings, entry[:, None], exit[:, None], out=crossings)
    crossings.sort(axis=1)

    lower, upper = crossings[:, :-1], crossings[:, 1:]
    midpoint = lower * 0.5 + upper * 0.5
    height, width = len(y_edges) - 1, len(x_edges) - 1
    dy, dx = spacing
    x = np.floor((x0[:, None] + cosine[:, None] * midpoint) / dx + width * 0.5)
    y = np.floor((y0[:, None] + sine[:, None] * midpoint) / dy + height * 0.5)
    pixel = y.clip(0, height - 1).astype(np.int64) * width + x.clip(0, width - 1).astype(np.int64)
    return pixel, upper - lower, midpoint


def _integrated_transmission(pixel, length, attenuation):
    if attenuation is None:
        return length
    mu = attenuation[pixel]
    # The ray parameter increases toward the detector. Compute the optical
    # depth of downstream segments and integrate survival within each cell.
    with np.errstate(over="ignore"):
        depth = mu * length
        downstream = np.zeros_like(depth)
        downstream[:, :-1] = np.cumsum(depth[:, :0:-1], axis=1)[:, ::-1]
    integral = np.divide(-np.expm1(-depth), mu, out=length, where=mu > 0)
    return integral * np.exp(-downstream)


@torch.inference_mode(False)
def build_system_matrix(
    geometry: ParallelHoleGeometry, attenuation: np.ndarray | None, depths: DepthSampling | None = None,
) -> torch.Tensor:
    height, width = geometry.image_shape
    dy, dx = geometry.pixel_spacing
    detector_count = geometry.n_detectors if depths is None else depths.ideal_bins
    first_bin = 0 if depths is None else depths.first_bin
    quadrature_count = geometry.rays_per_bin
    x_edges = (np.arange(width + 1, dtype=np.float64) - width * 0.5) * dx
    y_edges = (np.arange(height + 1, dtype=np.float64) - height * 0.5) * dy
    cosine, sine = view_vectors(geometry)
    radius = None if geometry.orbit_radius_mm is None else np.asarray(geometry.orbit_radius_mm, dtype=np.float64)
    dwell_time = np.asarray(geometry.dwell_time, dtype=np.float64)
    detector_offsets = np.asarray(geometry.detector_offsets_mm, dtype=np.float64)
    quadrature = geometry.detector_spacing / quadrature_count
    normalization = geometry.detector_efficiency * quadrature / (dy * dx)
    if not math.isfinite(normalization):
        raise ValueError("The detector and pixel spacings yield an invalid count scale.")

    row_parts, pixel_parts, weight_parts = [], [], []
    ray_count = geometry.n_angles * detector_count * quadrature_count
    chunk_size = max(1, 131072 // (height + width + 2))
    if attenuation is not None:
        attenuation = attenuation.reshape(-1)

    for start in range(0, ray_count, chunk_size):
        rays = np.arange(start, min(start + chunk_size, ray_count), dtype=np.int64)
        detector_cells = rays // quadrature_count
        views, bins = np.divmod(detector_cells, detector_count)
        subray = rays % quadrature_count
        sub_bin = (subray + 0.5) / quadrature_count - 0.5
        u = (bins + first_bin - (geometry.n_detectors - 1) * 0.5 + sub_bin) * geometry.detector_spacing
        u += detector_offsets[views]
        pixels, lengths, midpoint = _segments(
            cosine[views], sine[views], u, x_edges, y_edges, geometry.pixel_spacing,
            None if radius is None else radius[views],
        )
        weights = _integrated_transmission(pixels, lengths, attenuation)
        weights *= (dwell_time[views] * normalization)[:, None]
        if np.any(~np.isfinite(weights)) or np.any(weights > np.finfo(np.float32).max):
            raise ValueError("Geometry count weights must be finite and representable in float32.")
        if depths is None:
            weights = weights.astype(np.float32)
            positive = weights > 0
            row_parts.append(np.broadcast_to(detector_cells[:, None], weights.shape)[positive])
            pixel_parts.append(pixels[positive])
            weight_parts.append(weights[positive])
        else:
            coordinate = (depths.near[views, None] - midpoint) / depths.depth_pitch[views, None]
            coordinate = np.clip(coordinate, 0, depths.intervals[views, None])
            lower = np.minimum(coordinate.astype(np.int64), depths.intervals[views, None] - 1)
            fraction = coordinate - lower
            row = (((views[:, None] * depths.depth_bins + lower) * quadrature_count) + subray[:, None]) * detector_count
            row += bins[:, None]
            for index, coefficient in ((row, 1 - fraction), (row + quadrature_count * detector_count, fraction)):
                mass = (weights * coefficient).astype(np.float32)
                positive = mass > 0
                row_parts.append(index[positive])
                pixel_parts.append(pixels[positive])
                weight_parts.append(mass[positive])

    indices = torch.from_numpy(np.stack((np.concatenate(row_parts), np.concatenate(pixel_parts))))
    weights = torch.from_numpy(np.concatenate(weight_parts))
    rows = geometry.n_angles * detector_count
    if depths is not None:
        rows *= depths.depth_bins * quadrature_count
    matrix = torch.sparse_coo_tensor(indices, weights, (rows, height * width), device="cpu").coalesce()
    if not bool(torch.isfinite(matrix.values()).all()):
        raise ValueError("Aggregated count weights exceed the float32 range.")
    return matrix
