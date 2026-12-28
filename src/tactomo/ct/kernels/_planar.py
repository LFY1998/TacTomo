"""Geometry plans and native entry points for parallel and fan beams."""

import math
from functools import lru_cache
from typing import NamedTuple

import numpy as np
import torch

from ...core._tuning import select
from ..geometry import FanBeamGeometry, ParallelBeamGeometry
from ._cuda import _CUDA_MODULES, launch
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


def _transposed_image(image, rays, transpose):
    # Across neighboring detectors, X-major rays visit adjacent rows. A
    # transposed copy makes these accesses contiguous even for the adjoint.
    if not image.is_cuda:
        return None
    batches, height, width = image.shape
    # Skip the copy when there is too little work to amortize either the
    # extra launch or the read/write of the whole image. Bound scratch only.
    side = min(height, width)
    threshold = 64 if transpose or side < 256 else (24 if side < 512 else 16)
    if (batches * rays * side < threshold * 1024**2
            or rays < (64 if transpose else 32) * max(height, width) or image.nbytes > 64 * 1024**2):
        return None
    try:
        transposed = image.transpose(-1, -2)
        if transpose:
            return image.new_zeros(transposed.shape)
        return transposed.contiguous()
    except torch.cuda.OutOfMemoryError:
        return None


class _Launch(NamedTuple):
    threads: int
    rows: int = 0
    views: int = 0


@lru_cache(maxsize=256)
def _adjoint_choices(device, batches, height, width, views, detectors):
    """Keep small or skinny acquisitions on the direct scatter kernel."""
    work = batches * views * detectors * min(height, width)
    compact = min(height, width) >= 128 and max(height, width) <= 256 and work < 8 * 1024**2
    if (not batches or height + width > 3072 or min(height, width) < 32
            or max(height, width) > 4 * min(height, width) or detectors < 128
            or max(views, detectors) >= 2**30
            or work < (2 if compact else 8) * 1024**2):
        return ()
    props = torch.cuda.get_device_properties(device)
    # One CTA accumulates both major directions. Reserve at most 24 KiB
    # shared and leave enough independent strips to occupy the device.
    if getattr(props, "shared_memory_per_block", 49152) < 24576:
        return ()
    # Short strips expose more parallelism on small images. Below two
    # million sample sites, host launch overhead usually dominates.
    rows = min(8 if compact else 16, 6144 // (height + width))
    strips = batches * ((max(height, width) + rows - 1) // rows)
    groups = (8 * props.multi_processor_count + strips - 1) // strips
    views_per_group = max(1, min(32, views // groups))
    passes = (detectors + 511) // 512
    threads = ((detectors + passes * 32 - 1) // (passes * 32)) * 32
    # For awkward detector counts, compare a warp-aligned block with a
    # power-of-two block and shorter or longer view reductions.
    return tuple(dict.fromkeys((
        _Launch(threads, rows, views_per_group),
        _Launch(512, rows, views_per_group),
        _Launch(256, rows, views_per_group),
        _Launch(threads, rows, max(1, views_per_group // 2)),
        _Launch(threads, rows, min(views, views_per_group * 2)),
        _Launch(threads, max(1, rows * 2 // 3), views_per_group),
    )))


_GATHER_CHOICES = (_Launch(64), _Launch(128), _Launch(256))


def _pack_workspace(data, height, width):
    # Only amortize the extra kernel on large repeated strip traversals.
    # Bound transient storage to 32 MiB and retain the workspace-free path.
    rays = data.numel()
    if min(height, width) < 256 or rays * min(height, width) < 64 * 1024**2 or rays > 2**21:
        return None
    try:
        return data.new_empty((rays, 4))
    except torch.cuda.OutOfMemoryError:
        return None


def _run_rays(symbol, data, output, tables, image_shape, detector_shape, scalars, transpose):
    height, width = image_shape
    detectors, = detector_shape
    batches, views = data.shape[0], tables[0].shape[0]
    dims = (batches, height, width, views, detectors)
    args = (data, output, *tables, *dims, *scalars)
    choices = _adjoint_choices(data.device, *dims) if transpose and data.is_cuda else ()
    count = batches * views * detectors
    if not choices:
        workspace = _transposed_image(output if transpose else data, views * detectors, transpose)
        if workspace is None or transpose:
            launch("planar.cu", symbol, count, (*args, int(transpose)), workspace=workspace)
            if workspace is not None:
                output.add_(workspace.transpose(-1, -2))
            return

    module = _CUDA_MODULES[symbol]
    calibrated = symbol == "planar_calibrated_rays"
    beam = "fan" if (scalars[1] if calibrated else scalars[3]) else "parallel"
    if choices:
        records = _pack_workspace(data, height, width)
        # Packed strips traverse one flat interval of rays across views.
        # Detector-aligned blocks no longer avoid a tail on each view.
        if records is not None and detectors >= 512 and choices[0].threads != 512:
            default = choices[0]._replace(threads=512)
            choices = (default, *(c for c in choices if c != default))
        prefix = symbol.removesuffix("_rays")
        kernel = prefix + ("_tiled_adjoint" if records is None else "_packed_adjoint")

        def prepare():
            if records is not None:
                launch("planar.cu", symbol, count, (*args, 2), workspace=records)

        tiled_args = args if records is None else (records, output, *tables, *dims)
        prepare()

        def scatter(config):
            threads, rows, group = config
            blocks = batches * ((max(width, height) + rows - 1) // rows) * ((views + group - 1) // group)
            launch("planar.cu", kernel, blocks * threads, (*tiled_args, rows, group), block_size=threads)

        def trial(config):
            scatter(config)
            # The private output starts at zero. Restore it for the next
            # candidate and for the actual call, without cloning the image.
            output.zero_()
            prepare()

        config = select(module, kernel + "/" + beam, data.device, dims, choices, trial)
        scatter(config)
        return

    def gather(config):
        launch("planar.cu", symbol, count, (*args, 0), workspace=workspace, block_size=config.threads)

    config = select(module, symbol + "/" + beam, data.device, dims, _GATHER_CHOICES, gather)
    gather(config)


def _launch_rays(data, output, cos, sin, image_shape, detector_shape, parameters, transpose, *, symbol="planar_rays"):
    _run_rays(symbol, data, output, (cos, sin), image_shape, detector_shape, parameters, transpose)


def _launch_calibrated_rays(data, output, positions, detector_table, image_shape, detector_shape, parameters, transpose):
    pixel_size, fan = parameters
    _run_rays(
        "planar_calibrated_rays", data, output, (positions, detector_table), image_shape, detector_shape,
        (pixel_size, int(fan)), transpose,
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
        (data, output, cos, sin, batches, height, width, views, detectors,
         *scalars, int(redundancy), overlap, int(transpose)),
    )


RAYS = register_linear("planar_rays", _launch_rays, image_rank=2, parameter_count=6, projects=True)
CALIBRATED_RAYS = register_linear(
    "planar_calibrated_rays", _launch_calibrated_rays, image_rank=2, parameter_count=2, projects=True, view_shape=(4,),
)
FOCAL_RAYS = register_linear("planar_focal_rays", _launch_focal_rays, image_rank=2, parameter_count=8, projects=True)
PIXELS = register_linear("planar_pixels", _launch_pixels, image_rank=2, parameter_count=10, projects=False)
