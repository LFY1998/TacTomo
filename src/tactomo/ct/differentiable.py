"""Discrete Joseph projection with trainable per-view geometry."""

from __future__ import annotations

import math

import torch
from torch.utils.checkpoint import checkpoint as recompute

from ..core import TensorType
from ._continuous_rays import centered_planar_vectors, clip_planar_rays
from ._continuous_sampling import as_planar_ray_indices
from .geometry import ConeBeamGeometry, FanBeamGeometry, ParallelBeamGeometry
from .geometry.base import positive_count
from .types import TensorLayout

__all__ = ["project_with_poses"]


def _centered_cone_vectors(vectors, center, geometry):
    if (
        not isinstance(vectors, torch.Tensor) or vectors.is_nested or vectors.layout != torch.strided
        or vectors.dtype not in (torch.float32, torch.float64)
    ):
        raise TypeError("view_vectors must be a dense float32 or float64 Torch tensor.")
    if vectors.shape != (geometry.n_views, 12):
        raise ValueError(f"view_vectors must have shape ({geometry.n_views}, 12) in acquisition order.")
    source, panel, u, v = vectors.to(center).split(3, dim=-1)
    source, panel = source - center, panel - center
    centered = torch.cat((source, panel, u, v), dim=-1)

    # Check the entire panel once, outside the loop and outside autograd.
    # Match the near-degeneracy thresholds in geometry._cone_views.
    with torch.no_grad():
        limits = torch.finfo(torch.float32)
        norm = torch.linalg.vector_norm
        pitch_u, pitch_v = norm(u, dim=1), norm(v, dim=1)
        normal = torch.linalg.cross(u / pitch_u[:, None], v / pitch_v[:, None])
        area = norm(normal, dim=1)
        delta = panel - source
        distance = (normal * delta).sum(dim=1).abs() / area
        nu, nv = geometry.detector_size
        span = delta.abs() + (nu - 1) / 2 * u.abs() + (nv - 1) / 2 * v.abs()
        valid = (
            torch.isfinite(centered).all(dim=1) & (pitch_u >= limits.tiny) & (pitch_v >= limits.tiny)
            & (area > 32 * limits.eps) & (distance > (32 * limits.eps * norm(delta, dim=1)).clamp_min(limits.tiny))
            & (norm(span, dim=1) <= limits.max) & (norm(source, dim=1) <= limits.max)
        )
        if not bool(valid.all()):
            raise ValueError("view_vectors must be finite, with independent U and V steps and source off the panel.")
    return centered


def _clip_cone_rays(vectors, extent, panel_shape, indices):
    """Intersect finite source-to-detector segments with a centered XYZ box."""
    nu, nv = panel_shape
    source, panel, du, dv = vectors.index_select(0, indices // (nu * nv)).split(3, dim=1)
    u = (indices // nv % nu).to(vectors.dtype) - (nu - 1) * 0.5
    v = (indices % nv).to(vectors.dtype) - (nv - 1) * 0.5
    delta = (panel - source) + u[:, None] * du + v[:, None] * dv
    length = torch.linalg.vector_norm(delta, dim=1)
    direction = delta / length[:, None]
    # Use the closest point on the infinite ray to limit cancellation when
    # the source is far away from the reconstruction grid.
    source_t = (source * direction).sum(dim=1)
    origin = source - source_t[:, None] * direction
    parallel = direction == 0
    safe = torch.where(parallel, 1.0, direction)
    a, b = (-extent - origin) / safe, (extent - origin) / safe
    near = torch.where(parallel, -torch.inf, torch.minimum(a, b)).amax(dim=1)
    far = torch.where(parallel, torch.inf, torch.maximum(a, b)).amin(dim=1)
    entry = torch.maximum(near, source_t)
    exit = torch.minimum(far, source_t + length)
    hits = (exit > entry) & ((~parallel) | (origin.abs() <= extent)).all(dim=1)
    path = torch.where(hits, exit - entry, 0.0)
    start = torch.where(hits[:, None], origin + entry[:, None] * direction, 0.0)
    return start, path[:, None] * direction, path


def _integrate(image, segment, sizes, strides, pitch, cells):
    """Integrate through each major slab with linear or bilinear interpolation."""
    start, delta, path = segment
    start = start / pitch + (sizes.to(start.dtype) - 1) * 0.5
    delta = delta / pitch
    major = delta.abs().argmax(dim=1, keepdim=True)
    first = start.gather(1, major)
    span = delta.gather(1, major)
    last = first + span
    # Unused cells and misses have exactly zero length. Keep even masked
    # denominators finite so all-miss batches have zero, finite derivatives.
    span = torch.where(span != 0, span, 1.0)
    width = sizes.index_select(0, major[:, 0])[:, None]
    left = torch.maximum(torch.minimum(first, last), cells - 0.5)
    right = torch.minimum(torch.maximum(first, last), cells + 0.5)
    hit = (right > left) & (cells < width)
    length = torch.where(hit, right - left, 0.0) * (path[:, None] / span.abs())
    t = torch.where(hit, (0.5 * (left + right) - first) / span, 0.0)

    def interpolate_axis(offset):
        axis = (major + offset) % sizes.numel()
        coordinate = start.gather(1, axis) + t * delta.gather(1, axis)
        last = sizes.index_select(0, axis[:, 0])[:, None] - 1
        coordinate = torch.minimum(coordinate.clamp_min(0.0), last)
        low = coordinate.to(sizes.dtype)
        high = torch.minimum(low + 1, last)
        stride = strides.index_select(0, axis[:, 0])[:, None]
        return low * stride, high * stride, (coordinate - low).to(image.dtype)

    def neighbors(*corners):
        # One gather also gives one input-sized scatter in the backward pass.
        indices = torch.stack(corners)
        sampled = image.index_select(1, indices.flatten())
        return sampled.reshape(image.shape[0], *indices.shape).unbind(dim=1)

    base = torch.minimum(cells.to(sizes.dtype), width - 1) * strides.index_select(0, major[:, 0])[:, None]
    low, high, fraction = interpolate_axis(1)
    if sizes.numel() == 2:
        lower, upper = neighbors(base + low, base + high)
    else:
        bottom, top, weight = interpolate_axis(2)
        ll, lh, hl, hh = neighbors(base + low + bottom, base + low + top, base + high + bottom, base + high + top)
        lower, upper = torch.lerp(ll, lh, weight), torch.lerp(hl, hh, weight)
    values = torch.lerp(lower, upper, fraction)
    return (values * length.to(image.dtype)).sum(dim=-1)


def project_with_poses(
    image: torch.Tensor,
    geometry: ParallelBeamGeometry | FanBeamGeometry | ConeBeamGeometry,
    view_vectors: torch.Tensor,
    *,
    layout: str | TensorLayout = "BCHW",
    ray_indices: TensorType | None = None,
    ray_chunk_size: int | None = None,
    checkpoint: bool = False,
) -> torch.Tensor:
    """Project discrete CT data with differentiable per-view world vectors.

    The geometry fixes the reconstruction grid and acquisition shape. Provide
    world vectors in geometry.view_vectors order. The result follows the input
    image's dtype and device. Poses are shared across independent leading axes.
    Use XYZ, BXYZ or BCXYZ for cone-beam data.

    Optional flat ray indices replace AU or AUV with one axis in selection
    order. Checkpointing recomputes the Joseph stencil in backward. Gradients
    are piecewise, with no smoothness guarantee at changes in dominant axis,
    voxel boundaries or ray visibility. For fixed geometry prefer CTSimulator.
    """
    if not isinstance(geometry, (ParallelBeamGeometry, FanBeamGeometry, ConeBeamGeometry)):
        raise TypeError("Expected parallel, fan or cone CT geometry.")
    if (
        not isinstance(image, torch.Tensor) or image.is_nested or image.layout != torch.strided
        or image.dtype not in (torch.float32, torch.float64)
    ):
        raise TypeError("image must be a dense float32 or float64 Torch tensor.")
    if not isinstance(checkpoint, bool):
        raise TypeError("checkpoint must be a bool.")
    cone = isinstance(geometry, ConeBeamGeometry)
    layout = TensorLayout(layout)
    shape = geometry.volume_size if cone else geometry.img_size_2d
    leading = tuple(image.shape[:len(layout.leading_axes)])
    if layout.spatial_rank != len(shape) or tuple(image.shape) != (*leading, *shape) or image.ndim != len(layout):
        raise ValueError(f"image must follow layout {layout.value} and spatial shape {shape}.")
    batch = math.prod(leading)
    if ray_chunk_size is None:
        ray_chunk_size = max(1, 131_072 // (max(shape) * max(1, batch)))
    positive_count("ray_chunk_size", ray_chunk_size)
    chunk = int(ray_chunk_size)

    opts = {"device": image.device, "dtype": torch.float64}
    center = torch.tensor(geometry.volume_center if cone else geometry.image_center, **opts)
    if cone:
        vectors = _centered_cone_vectors(view_vectors, center, geometry)
        detector_shape = geometry.detector_size
        axes = shape
        pitch = torch.tensor(geometry.voxel_size, **opts)
        strides = (shape[1] * shape[2], shape[2], 1)
    else:
        fan = isinstance(geometry, FanBeamGeometry)
        vectors = centered_planar_vectors(view_vectors, center, geometry.n_views, fan=fan)
        detector_shape = (geometry.n_detectors,)
        # In planar CT, X increases across columns and Y across rows.
        axes = shape[::-1]
        pitch = torch.full((2,), geometry.pixel_size, **opts)
        strides = (1, shape[1])
    # A stencil stores two or four offsets per sampled slab. Keep small
    # grids compact, and widen offsets before constructing larger stencils.
    index_dtype = torch.int32 if math.prod(shape) < 2**31 else torch.int64
    sizes = torch.tensor(axes, device=image.device, dtype=index_dtype)
    strides = torch.tensor(strides, device=image.device, dtype=index_dtype)
    extent = sizes * pitch * 0.5
    cells = torch.arange(max(shape), **opts)[None]
    full_shape = (geometry.n_views, *detector_shape)
    indices = None
    if ray_indices is not None:
        # Flatten each panel in row-major UV order for the shared validator.
        indices = as_planar_ray_indices(
            ray_indices, projection_shape=(geometry.n_views, math.prod(detector_shape)), device=image.device,
        )
    output_shape = full_shape if indices is None else (indices.numel(),)
    count = math.prod(output_shape)
    if not batch or not count:
        empty = image.new_empty((*leading, *output_shape))
        return empty + image[:0].sum() + vectors[:0].sum().to(image.dtype)

    def project_block(flat, poses, rays):
        if cone:
            segment = _clip_cone_rays(poses, extent, detector_shape, rays)
        else:
            segment = clip_planar_rays(poses, extent, detector_shape[0], rays, fan=fan)
        return _integrate(flat, segment, sizes, strides, pitch, cells)

    flat = image.reshape(batch, math.prod(shape))
    blocks = []
    for i in range(0, count, chunk):
        rays = (torch.arange(i, min(count, i + chunk), device=image.device) if indices is None
                else indices[i:i + chunk])
        if checkpoint and torch.is_grad_enabled():
            block = recompute(project_block, flat, vectors, rays, use_reentrant=False, preserve_rng_state=False)
        else:
            block = project_block(flat, vectors, rays)
        blocks.append(block)
    return torch.cat(blocks, dim=1).reshape(*leading, *output_shape)
