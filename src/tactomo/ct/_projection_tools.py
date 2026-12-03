"""CT projection conversions that depend on a slice plane or an image grid."""

from numbers import Integral
from typing import Literal

import numpy as np
import torch

from ..core import TensorType
from ..core.tensors import as_tensor
from .geometry import ConeBeamGeometry, FanBeamGeometry
from .simulator import CTSimulator


def cone_to_fan_slice(
    projections: TensorType, geometry: ConeBeamGeometry, *, interpolation: Literal["exact", "linear"] = "exact",
) -> tuple[TensorType, FanBeamGeometry]:
    """Extract the source plane of a coplanar cone acquisition as fan-beam line integrals.

    Projections have trailing AUV axes. Every source must lie in one XY
    plane and panel U must be parallel to it. The default reads an actual
    detector row per view. ``linear`` allows a virtual row between sampled
    rows, with approximate values from axial interpolation. The fan image
    grid is (Y, X), corresponding to the transposed XY slice of the cone grid.
    """
    if not isinstance(geometry, ConeBeamGeometry):
        raise TypeError("geometry must be a ConeBeamGeometry.")
    if interpolation not in ("exact", "linear"):
        raise ValueError("interpolation must be 'exact' or 'linear'.")
    data = as_tensor(projections)
    if data.layout != torch.strided or data.is_nested or not data.is_floating_point():
        raise TypeError("projections must be a dense floating-point array of line integrals.")
    shape = (geometry.n_views, *geometry.detector_size)
    if data.shape[-3:] != shape:
        raise ValueError(f"projections must have trailing AUV shape {shape}.")
    sx, sy, _ = geometry.voxel_size
    if sx != sy:
        raise ValueError("The fan image grid requires equal X and Y voxel spacing.")

    source, panel, step_u, step_v = geometry.view_vectors.reshape(-1, 4, 3).transpose(1, 0, 2)
    plane_z = source[0, 2]
    u_center, v_center = geometry.detector_center
    axial_step = step_v[:, 2]
    if np.any(axial_step == 0):
        raise ValueError("Detector V must cross the source plane in every view.")
    # Compare departures in detector row units rather than absolute world Z.
    tolerance = 1e-6
    axial_deviation = np.maximum(np.abs(source[:, 2] - plane_z), np.abs(step_u[:, 2]) * max(1, u_center))
    if np.any(axial_deviation > tolerance * np.abs(axial_step)):
        raise ValueError("Sources and detector U require a shared XY plane. Use reproject() for a helical trajectory.")
    rows = v_center + (plane_z - panel[:, 2]) / axial_step
    last_row = geometry.detector_size[1] - 1
    if np.any((rows < -tolerance) | (rows > last_row + tolerance)):
        raise ValueError("The source plane falls outside the acquired detector rows in at least one view.")
    rows = rows.clip(0, last_row)
    nearest = np.rint(rows)
    if interpolation == "exact" and np.any(np.abs(rows - nearest) > tolerance):
        raise ValueError("An acquired row must intersect the source plane. Use interpolation='linear' for a virtual row.")

    view_shape = (1,) * (data.ndim - 3) + (geometry.n_views, 1, 1)
    lower = nearest if interpolation == "exact" else np.floor(rows)
    lower_indices = torch.as_tensor(lower, dtype=torch.int64, device=data.device).reshape(view_shape)
    indices = lower_indices.expand(*data.shape[:-1], 1)
    slice_data = data.gather(-1, indices).squeeze(-1)
    if interpolation == "linear":
        upper = data.gather(-1, (indices + 1).clamp_max(last_row)).squeeze(-1)
        fraction = torch.as_tensor(rows - lower, dtype=data.dtype, device=data.device).reshape(view_shape[:-1])
        slice_data = torch.lerp(slice_data, upper, fraction)
    if not isinstance(projections, torch.Tensor):
        slice_data = slice_data.numpy()

    image_size = geometry.volume_size[1::-1]
    image_center = geometry.volume_center[:2]
    if geometry.is_calibrated:
        centers = panel[:, :2] + (rows - v_center)[:, None] * step_v[:, :2]
        vectors = np.concatenate((source[:, :2], centers, step_u[:, :2]), axis=1)
        fan = FanBeamGeometry.from_vectors(
            image_size, geometry.detector_size[0], vectors, pixel_size=sx, image_center=image_center, unit=geometry.unit,
        )
    else:
        fan = FanBeamGeometry(
            image_size, geometry.n_views, geometry.detector_size[0], geometry.source_distance, geometry.detector_distance,
            detector_spacing=geometry.detector_spacing[0], detector_offset=geometry.detector_offset[0],
            angle_range=geometry.angle_range, angle_endpoint=geometry.includes_endpoint,
            pixel_size=sx, image_center=image_center, unit=geometry.unit,
        )
    return slice_data, fan


def _grid(geometry):
    if isinstance(geometry, ConeBeamGeometry):
        return geometry.volume_size, geometry.voxel_size, geometry.volume_center, geometry.unit
    return geometry.img_size_2d, (geometry.pixel_size, geometry.pixel_size), geometry.image_center, geometry.unit


def reproject(
    projections: TensorType, source: CTSimulator, target: CTSimulator, *, axial_slice: int | None = None,
) -> TensorType:
    """Reconstruct on the source grid and forward-project with the target acquisition.

    Without ``axial_slice``, both scanners must have the same spatial grid,
    units, and layout. To project a 3D acquisition into a planar target,
    provide a zero-based Z index and match the target's (Y, X) grid to the
    source's transverse plane. Batch and channel axes must agree. Results
    use the source's chosen reconstruction algorithm. Gradients can flow
    when both scanners use differentiable Torch execution.
    """
    if not isinstance(source, CTSimulator) or not isinstance(target, CTSimulator):
        raise TypeError("source and target must be configured CTSimulator instances.")
    source_grid = _grid(source.geometry)
    target_grid = _grid(target.geometry)
    if axial_slice is None:
        if source.layout != target.layout or source_grid != target_grid:
            raise ValueError("Reprojection requires matching image grids, physical units, and tensor layouts.")
        return target.project(source.reconstruct(projections))
    if source.layout.spatial_rank != 3 or target.layout.spatial_rank != 2:
        raise ValueError("axial_slice requires a 3D source and a 2D target.")
    shape, spacing, center, unit = source_grid
    if isinstance(axial_slice, bool) or not isinstance(axial_slice, Integral) or not 0 <= axial_slice < shape[2]:
        raise ValueError("axial_slice must be a zero-based Z index within the source volume.")
    slice_grid = shape[1::-1], spacing[1::-1], center[:2], unit
    if source.layout.leading_axes != target.layout.leading_axes or target_grid != slice_grid:
        raise ValueError("Planar reprojection requires a matching transverse image grid, physical units, and leading axes.")
    volume = source.reconstruct(projections)
    return target.project(volume[..., int(axial_slice)].swapaxes(-2, -1))
