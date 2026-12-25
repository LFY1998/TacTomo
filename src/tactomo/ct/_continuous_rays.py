"""Selected planar CT rays clipped to the image's physical field of view."""

from __future__ import annotations

from dataclasses import replace

import torch

from .geometry import FanBeamGeometry, ParallelBeamGeometry


@torch.inference_mode(False)
def planar_ray_data(
    geometry: ParallelBeamGeometry | FanBeamGeometry,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prepare image-centered view vectors, the world center, and XY half extents."""
    options = {"dtype": torch.float64, "device": device}
    center = torch.tensor(geometry.image_center, **options)
    height, width = geometry.img_size_2d
    half_extent = torch.tensor((width / 2, height / 2), **options) * geometry.pixel_size
    if geometry.is_calibrated:
        vectors = torch.tensor(geometry.view_vectors, **options)
        vectors[:, 2:4] -= center
        if isinstance(geometry, FanBeamGeometry):
            vectors[:, :2] -= center
    else:
        # Generate centered poses directly, preserving small offsets even when
        # the world center is much farther from zero than the size of the image.
        centered = replace(geometry, image_center=(0.0, 0.0), auto_validate_sampling=False)
        vectors = torch.tensor(centered.view_vectors, **options)
    return vectors, center, half_extent


def clip_planar_rays(
    vectors: torch.Tensor,
    half_extent: torch.Tensor,
    n_detectors: int,
    ray_indices: torch.Tensor,
    *,
    fan: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return center-relative entry, displacement and physical length per ray."""
    views = vectors.index_select(0, ray_indices // n_detectors)
    primary, detector, step = views.split(2, dim=-1)
    u = ray_indices.remainder(n_detectors).to(dtype=vectors.dtype) - (n_detectors - 1) * 0.5
    if fan:
        delta = detector - primary + u[:, None] * step
        direction = delta / torch.linalg.vector_norm(delta, dim=-1, keepdim=True)
    else:
        direction = primary / torch.linalg.vector_norm(primary, dim=-1, keepdim=True)

    # Anchor the ray at its closest point to the image center. This avoids
    # subtracting source-to-image distances when calculating a short chord.
    normal = torch.stack((-direction[:, 1], direction[:, 0]), dim=-1)
    if fan:
        offset = (primary * normal).sum(dim=-1)
    else:
        offset = (detector * normal).sum(dim=-1) + u * (step * normal).sum(dim=-1)
    origin = offset[:, None] * normal

    # Use the Joseph projector's near-parallel tolerance and closed FOV edges.
    stationary = direction.abs() < 1e-7
    safe_direction = torch.where(stationary, 1.0, direction)
    first = (-half_extent - origin) / safe_direction
    second = (half_extent - origin) / safe_direction
    entry = torch.where(stationary, -torch.inf, torch.minimum(first, second)).amax(dim=-1)
    exit = torch.where(stationary, torch.inf, torch.maximum(first, second)).amin(dim=-1)
    if fan:
        entry = torch.maximum(entry, (primary * direction).sum(dim=-1))
        detector_point = detector + u[:, None] * step
        exit = torch.minimum(exit, (detector_point * direction).sum(dim=-1))

    hits = (exit > entry) & ((~stationary) | (origin.abs() <= half_extent)).all(dim=-1)
    lengths = torch.where(hits, exit - entry, 0.0)
    safe_entry = torch.where(hits, entry, 0.0)
    entry_xy = torch.where(hits[:, None], origin + safe_entry[:, None] * direction, 0.0)
    return entry_xy, lengths[:, None] * direction, lengths
