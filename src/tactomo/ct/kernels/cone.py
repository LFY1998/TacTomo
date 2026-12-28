"""Geometry plans and native entry points for cone beam."""

from typing import NamedTuple

import numpy as np
import torch

from ...core._tuning import select
from ..geometry import ConeBeamGeometry
from ._cuda import launch
from ._operators import OperatorPlan, register_linear


def make_plan(geometry: ConeBeamGeometry) -> OperatorPlan:
    if geometry.is_calibrated:
        return OperatorPlan(geometry.volume_size, geometry.detector_size, geometry.voxel_size, ())
    du, dv = geometry.detector_spacing
    cu, cv = geometry.detector_center
    ou, ov = geometry.detector_offset
    source, detector = geometry.source_distance, geometry.detector_distance
    sdd = source + detector
    endpoint = geometry.includes_endpoint and geometry.n_angles > 1
    step = geometry.scan_range / (geometry.n_angles - int(endpoint))
    # Convert the ramp's spatial-frequency scale to the isocenter plane.
    inner = float(np.float32(step)) * geometry.magnification
    terminal = inner * (0.5 if endpoint else 1.0)
    return OperatorPlan(
        geometry.volume_size, geometry.detector_size,
        (du, dv, ou - cu * du, ov - cv * dv, source, detector, *geometry.voxel_size),
        (1.0 / du, 1.0 / dv, cu - ou / du, cv - ov / dv, source, sdd, *geometry.voxel_size,
         terminal, inner, terminal),
    )


def calibrated_view_tables(geometry, device):
    vectors = geometry.view_vectors
    source = vectors[:, :3]
    # Center in float64 before native conversion to preserve local precision.
    positions = np.concatenate((source - geometry.volume_center, vectors[:, 3:6] - source), axis=1)
    steps = vectors[:, 6:]
    return tuple(
        torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32)).to(device)
        for values in (positions, steps)
    )


def _launch_rays(data, output, cos, sin, image_shape, detector_shape, parameters, transpose):
    symbol = "cone_project_transpose" if transpose else "cone_project"
    count = data.numel() if transpose else output.numel()
    dimensions = (data.shape[0], cos.numel(), *detector_shape, *image_shape)
    launch("cone.cu", symbol, count, (data, output, cos, sin, *dimensions, *parameters))


def _launch_calibrated_rays(data, output, positions, steps, image_shape, detector_shape, parameters, transpose):
    count = data.numel() if transpose else output.numel()
    dimensions = (data.shape[0], positions.shape[0], *detector_shape, *image_shape)
    launch("cone.cu", "cone_calibrated_rays", count,
           (data, output, positions, steps, *dimensions, *parameters, int(transpose)))


def _launch_focal_rays(data, output, cos, sin, image_shape, detector_shape, parameters, transpose):
    count = data.numel() if transpose else output.numel()
    dimensions = (data.shape[0], cos.numel(), *detector_shape, *image_shape)
    launch("cone.cu", "cone_focal_rays", count,
           (data, output, cos, sin, *dimensions, *parameters, int(transpose)))


class _FDKBlock(NamedTuple):
    block_size: int


_BLOCKS = tuple(_FDKBlock(n) for n in (128, 64, 256, 512))
_LARGE_BLOCKS = (_BLOCKS[-1], *_BLOCKS[:-1])


def _launch_pixels(data, output, cos, sin, image_shape, detector_shape, parameters, transpose):
    if cos.numel() < 2:
        raise ValueError("FDK backprojection requires at least two views")
    symbol = "cone_fdk_transpose" if transpose else "cone_fdk"
    count = data.numel() if transpose else output.numel()
    dimensions = (data.shape[0], cos.numel(), *detector_shape, *image_shape)
    args = (data, output, cos, sin, *dimensions, *parameters)
    if transpose or not data.is_cuda or count == 0:
        launch("cone.cu", symbol, count, args)
        return

    # Only the full gather overwrites the destination on every trial.
    # Group four nearby XY tiles per block by default for large full scans.
    choices = _LARGE_BLOCKS if count >= 2**23 and data.numel() >= 2**26 else _BLOCKS

    def gather(choice):
        launch("cone.cu", symbol, count, args, block_size=choice.block_size)

    choice = select("ct/cone", symbol, data.device, dimensions, choices, gather)
    gather(choice)


def launch_fdk_slab(
    projections, volume, cosine, sine, plan, a_start, n_angles, z_start, *,
    transpose=False, detector_v_start=None,
):
    """Gather into a z-slab, or scatter its transpose into a detector view block."""
    views = cosine.numel()
    a_end = a_start + views
    geometry_parameters = plan.pixel_parameters[:-3]
    first, inner, last = plan.pixel_parameters[-3:]
    chunk_first = first if a_start == 0 else inner
    chunk_last = last if a_end == n_angles else inner
    if views == 1 and a_end == n_angles:
        chunk_first = chunk_last
    dimensions = (volume.shape[0], views, *plan.detector_shape, *volume.shape[1:])
    parameters = (
        *geometry_parameters, chunk_first, inner, chunk_last, z_start, plan.image_shape[-1],
    )
    if transpose:
        launch(
            "cone.cu", "cone_fdk_slab_transpose", volume.numel(),
            (volume, projections, cosine, sine, *dimensions, *parameters),
        )
    elif detector_v_start is None:
        launch(
            "cone.cu", "cone_fdk_slab", volume.numel(),
            (projections, volume, cosine, sine, *dimensions, *parameters, int(a_start > 0)),
        )
    else:
        launch(
            "cone.cu", "cone_fdk_cropped_slab", volume.numel(),
            (projections, volume, cosine, sine, *dimensions, *parameters, int(a_start > 0),
             detector_v_start, projections.shape[-1]),
        )


RAYS = register_linear("cone_rays", _launch_rays, image_rank=3, parameter_count=9, projects=True)
CALIBRATED_RAYS = register_linear(
    "cone_calibrated_rays", _launch_calibrated_rays, image_rank=3, parameter_count=3, projects=True, view_shape=(6,),
)
FOCAL_RAYS = register_linear("cone_focal_rays", _launch_focal_rays, image_rank=3, parameter_count=12, projects=True)
PIXELS = register_linear("cone_pixels", _launch_pixels, image_rank=3, parameter_count=12, projects=False)
