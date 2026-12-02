"""Geometry plans and native entry points for parallel and fan beams."""

import math

import numpy as np

from ..geometry import FanBeamGeometry, ParallelBeamGeometry
from ._cuda import launch
from ._operators import OperatorPlan, register_linear


def make_plan(geometry: ParallelBeamGeometry | FanBeamGeometry) -> OperatorPlan:
    pixel_size = geometry.pixel_size
    spacing = geometry.detector_spacing
    center = geometry.detector_center
    offset = geometry.detector_offset
    if isinstance(geometry, FanBeamGeometry):
        source = geometry.source_distance
        sdd = source + geometry.detector_distance
        redundancy = 0
    else:
        source = sdd = 0.0
        redundancy = {"full": 1, "adaptive": 2}.get(geometry.scan_mode, 0)

    endpoint = geometry.includes_endpoint and geometry.n_angles > 1
    intervals = geometry.n_angles - int(endpoint)
    step = geometry.scan_range / intervals
    terminal = float(np.float32(step * (0.5 if endpoint else 1.0)))
    return OperatorPlan(
        geometry.img_size_2d, (geometry.n_detectors,),
        (spacing / pixel_size, center, offset / pixel_size, source / pixel_size, sdd / pixel_size, pixel_size),
        (1.0 / spacing, center - offset / spacing, source, sdd, pixel_size, step,
         terminal, terminal, float(max(0.0, geometry.scan_range - math.pi)), float(redundancy)),
    )


def _launch_rays(data, output, cos, sin, image_shape, detector_shape, parameters, transpose):
    height, width = image_shape
    detectors, = detector_shape
    batches, views = data.shape[0], cos.numel()
    launch(
        "planar.cu", "planar_rays", batches * views * detectors,
        (data, output, cos, sin, np.int64(batches), height, width, views, detectors, *parameters, int(transpose)),
    )


def _launch_pixels(data, output, cos, sin, image_shape, detector_shape, parameters, transpose):
    height, width = image_shape
    detectors, = detector_shape
    batches, views = data.shape[0], cos.numel()
    *scalars, overlap, redundancy = parameters
    launch(
        "planar.cu", "planar_pixels", batches * height * width,
        (data, output, cos, sin, np.int64(batches), height, width, views, detectors,
         *scalars, int(redundancy), overlap, int(transpose)),
    )


RAYS = register_linear("planar_rays", _launch_rays, image_rank=2, parameter_count=6, projects=True)
PIXELS = register_linear("planar_pixels", _launch_pixels, image_rank=2, parameter_count=10, projects=False)
