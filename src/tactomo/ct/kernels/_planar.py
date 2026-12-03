"""Geometry plans and native entry points for parallel and fan beams."""

import math

import numpy as np
import torch

from ..geometry import FanBeamGeometry, ParallelBeamGeometry
from ._cuda import launch
from ._operators import OperatorPlan, register_linear


def make_plan(geometry: ParallelBeamGeometry | FanBeamGeometry) -> OperatorPlan:
    pixel_size = geometry.pixel_size
    if geometry.is_calibrated:
        return OperatorPlan(
            geometry.img_size_2d, (geometry.n_detectors,), (pixel_size, float(isinstance(geometry, FanBeamGeometry))), (),
        )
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


def calibrated_view_tables(geometry, device):
    source_or_direction, detector, step = np.split(geometry.view_vectors, 3, axis=1)
    # Subtract the world positions in double precision before conversion to pixels.
    detector_xy = (detector - geometry.image_center) / geometry.pixel_size
    step_xy = step / geometry.pixel_size
    if isinstance(geometry, FanBeamGeometry):
        source_xy = (source_or_direction - geometry.image_center) / geometry.pixel_size
        center_ray = (detector - source_or_direction) / geometry.pixel_size
        positions = np.column_stack((source_xy, center_ray))
    else:
        direction = source_or_direction / np.hypot.reduce(source_or_direction, axis=1)[:, None]
        normal = np.column_stack((-direction[:, 1], direction[:, 0]))
        # Remove displacements along the beam before encoding infinite parallel lines.
        positions = np.column_stack((direction, (detector_xy * normal).sum(1), (step_xy * normal).sum(1)))
    detector_table = np.column_stack((step_xy, detector_xy))
    return tuple(
        torch.from_numpy(np.ascontiguousarray(table, dtype=np.float32)).to(device)
        for table in (positions, detector_table)
    )


def _launch_rays(data, output, cos, sin, image_shape, detector_shape, parameters, transpose, *, symbol="planar_rays"):
    height, width = image_shape
    detectors, = detector_shape
    batches, views = data.shape[0], cos.numel()
    launch(
        "planar.cu", symbol, batches * views * detectors,
        (data, output, cos, sin, np.int64(batches), height, width, views, detectors, *parameters, int(transpose)),
    )


def _launch_calibrated_rays(data, output, positions, detector_table, image_shape, detector_shape, parameters, transpose):
    height, width = image_shape
    detectors, = detector_shape
    batches, views = data.shape[0], positions.shape[0]
    pixel_size, fan = parameters
    launch(
        "planar.cu", "planar_calibrated_rays", batches * views * detectors,
        (data, output, positions, detector_table, np.int64(batches), height, width, views, detectors,
         pixel_size, int(fan), int(transpose)),
    )


def _launch_focal_rays(data, output, cos, sin, image_shape, detector_shape, parameters, transpose):
    _launch_rays(data, output, cos, sin, image_shape, detector_shape, parameters, transpose,
                 symbol="planar_focal_rays")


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
CALIBRATED_RAYS = register_linear(
    "planar_calibrated_rays", _launch_calibrated_rays, image_rank=2, parameter_count=2, projects=True, view_shape=(4,),
)
FOCAL_RAYS = register_linear("planar_focal_rays", _launch_focal_rays, image_rank=2, parameter_count=8, projects=True)
PIXELS = register_linear("planar_pixels", _launch_pixels, image_rank=2, parameter_count=10, projects=False)
