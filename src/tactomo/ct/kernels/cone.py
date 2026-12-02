"""Geometry plans and native entry points for cone beam."""

import numpy as np

from ..geometry import ConeBeamGeometry
from ._cuda import launch
from ._operators import OperatorPlan, register_linear


def make_plan(geometry: ConeBeamGeometry) -> OperatorPlan:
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


def _launch_rays(data, output, cos, sin, image_shape, detector_shape, parameters, transpose):
    symbol = "cone_project_transpose" if transpose else "cone_project"
    count = data.numel() if transpose else output.numel()
    dimensions = (data.shape[0], cos.numel(), *detector_shape, *image_shape)
    launch("cone.cu", symbol, count, (data, output, cos, sin, *dimensions, *parameters))


def _launch_pixels(data, output, cos, sin, image_shape, detector_shape, parameters, transpose):
    if cos.numel() < 2:
        raise ValueError("FDK backprojection requires at least two views")
    symbol = "cone_fdk_transpose" if transpose else "cone_fdk"
    count = data.numel() if transpose else output.numel()
    dimensions = (data.shape[0], cos.numel(), *detector_shape, *image_shape)
    launch("cone.cu", symbol, count, (data, output, cos, sin, *dimensions, *parameters))


def launch_fdk_slab(
    projections, volume, cosine, sine, plan, a_start, n_angles, z_start, *,
    transpose=False,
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
    else:
        launch(
            "cone.cu", "cone_fdk_slab", volume.numel(),
            (projections, volume, cosine, sine, *dimensions, *parameters, int(a_start > 0)),
        )


RAYS = register_linear("cone_rays", _launch_rays, image_rank=3, parameter_count=9, projects=True)
PIXELS = register_linear("cone_pixels", _launch_pixels, image_rank=3, parameter_count=12, projects=False)
