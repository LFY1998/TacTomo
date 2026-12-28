"""Memory-bounded application of the circular FDK operator and its transpose."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch.autograd.function import once_differentiable

from ...core._partition import available_bytes as _available_cuda_bytes
from ..components.filters import (
    RedundancyWeighter,
    _fdk_parameters,
    _filter_fdk_block,
    _filter_table,
    _parker_weights,
)
from ..geometry import ConeBeamGeometry
from ..kernels._operators import OperatorPlan, check_scatter_determinism
from ..kernels.cone import launch_fdk_slab
from ..types import FilterType


_MIN_PINNED_OFFLOAD_BYTES = 16 * 1024**2
_MAX_PINNED_SLAB_BYTES = 64 * 1024**2
_MIN_PINNED_UPLOAD_BYTES = 256 * 1024**2
_MAX_PINNED_UPLOAD_BYTES = 64 * 1024**2
_MIN_OFFLOAD_SAVINGS_BYTES = 16 * 1024**2
_MIN_HOST_STREAM_BYTES = 256 * 1024**2
_MIN_REPEATED_SLAB_PROJECTION_BYTES = 512 * 1024**2
# Padded real rows, complex spectra and cuFFT scratch, in float32.
_FFT_BYTES_PER_SAMPLE = 6 * 4


@dataclass(frozen=True)
class StreamingFDKPlan:
    geometry: ConeBeamGeometry
    operators: OperatorPlan
    filter_type: FilterType
    workspace_bytes: int


@dataclass(frozen=True)
class _TileShape:
    views: int
    columns: int
    depth: int


def full_fdk_fits(data, projector, workspace_bytes):
    """Estimate peak allocations on the compute device for the fast path."""
    if projector.device.type != "cuda" or not data.numel():
        return True
    nu, nv = projector.geometry.detector_size
    padded = 1 << (2 * nu - 1).bit_length()
    conversion_bytes = 0
    if (
        data.device != projector.device or data.dtype != torch.float32
        or not data.is_contiguous() or data.is_neg()
    ):
        conversion_bytes = data.numel() * 4
    filtered_bytes = data.numel() * 4
    output_bytes = math.prod(projector.image_shape) * data.shape[0] * data.shape[1] * 4
    # The output volume and FFT temporaries are allocated during different stages.
    fft_view = data.shape[0] * data.shape[1] * nv * padded * _FFT_BYTES_PER_SAMPLE
    fft_bytes = max(fft_view, min(workspace_bytes, data.shape[2] * fft_view))
    estimate = conversion_bytes + filtered_bytes + max(output_bytes, fft_bytes + 8 * nu * nv)
    return estimate <= _available_cuda_bytes(projector.device) * 0.75


def _preferred_columns(nu, device):
    """Favor more views per tile when the CUDA row FFT is available."""
    if device is not None and device.type == "cuda":
        from ...core._cuda_sources import FDK_LENGTHS
        from ..kernels._fdk_fft import _kernels

        n = 1 << (nu - 1).bit_length()
        if n in FDK_LENGTHS and _kernels(device.index, n) is not None:
            # Keep a usable cuFFT tile even if the fused path declines a
            # particular block. The output and raw views still fit together.
            return 16
    return 64


def _tile_shape(plan, budget, *, volume_resident=False, device=None):
    nx, ny, nz = plan.operators.image_shape
    nu, nv = plan.operators.detector_shape
    padded = 1 << (2 * nu - 1).bit_length()
    detector_bytes = 4 * nu * nv
    geometry_bytes = 2 * detector_bytes + 8 * padded
    view_bytes = 2 * detector_bytes + 16 * nu
    plane_bytes = 8 * nx * ny
    fft_row_bytes = _FFT_BYTES_PER_SAMPLE * padded
    minimum = geometry_bytes + view_bytes + fft_row_bytes + (0 if volume_resident else plane_bytes)
    if budget < minimum:
        slab_requirement = "" if volume_resident else ", and one Z plane"
        raise ValueError(
            f"Streaming FDK needs at least {minimum} bytes of workspace for one view, "
            f"one FFT row{slab_requirement}. Effective workspace is {budget} bytes."
        )
    if volume_resident:
        views, columns = _detector_tiles(
            nu, nv, padded, budget - geometry_bytes, plan.geometry.n_angles, _preferred_columns(nu, device),
        )
        return _TileShape(views, columns, nz)
    # Balance accumulator depth and detector work. FFTs can group V columns
    # independently to make even a high-resolution single view fit the budget.
    depth = min(nz, 1 + (budget - minimum) // (2 * plane_bytes))
    detector_budget = budget - geometry_bytes - depth * plane_bytes
    views, columns = _detector_tiles(nu, nv, padded, detector_budget, plan.geometry.n_angles, 4)
    return _TileShape(views, columns, depth)


def _detector_tiles(nu, nv, padded, budget, view_count, preferred_columns):
    view_bytes = 8 * nu * nv + 16 * nu
    fft_row_bytes = _FFT_BYTES_PER_SAMPLE * padded
    views = min(
        view_count,
        max(1, budget // (view_bytes + min(nv, preferred_columns) * fft_row_bytes)),
    )
    columns = min(nv, (budget - views * view_bytes) // (views * fft_row_bytes))
    return views, columns


def _slab_detector_windows(plan, depth):
    """Bound all detector V neighbors of each slab over the full scan."""
    nx, ny, nz = plan.operators.image_shape
    nv = plan.operators.detector_shape[-1]
    _, inv_dv, _, v_center, source, sdd, dx, dy, dz = plan.operators.pixel_parameters[:-3]
    radius = 0.5 * math.hypot((nx - 1) * dx, (ny - 1) * dy)
    # The native projector evaluates the coordinates in float32. Inflate the
    # axial interval before division, where near-source cancellation matters.
    axial_slack = math.ldexp(source + radius, -19)
    low = source - radius - axial_slack
    high = min(sdd * (1 + 2**-21), source + radius + axial_slack)
    if low <= 0 or not math.isfinite(high):
        return (slice(0, nv),) * math.ceil(nz / depth)

    magnification = (sdd / high, sdd / low)
    center = (nz - 1) / 2
    scale = dz * inv_dv
    windows = []
    for start in range(0, nz, depth):
        stop = min(start + depth, nz)
        rays = tuple((z - center) * scale * mag for z in (start, stop - 1) for mag in magnification)
        if not all(math.isfinite(ray) for ray in rays):
            return (slice(0, nv),) * math.ceil(nz / depth)
        # Include interpolation neighbors, detector edge clamping and an
        # absolute roundoff margin even when the detector offset cancels v.
        halo = 2 + math.ldexp(max(map(abs, rays)) + abs(v_center), -18)
        first = max(0, min(nv, math.floor(min(rays) + v_center - halo)))
        last = max(0, min(nv, math.ceil(max(rays) + v_center + halo) + 1))
        windows.append(slice(first, last))
    return tuple(windows)


def _slab_major_worthwhile(plan, tiles, windows):
    view_blocks = math.ceil(plan.geometry.n_angles / tiles.views)
    # Keeping a slab resident avoids an upload and download of the volume
    # between view blocks. Account for repeated input and filter work where
    # slab detector windows overlap.
    avoided_volume_bytes = 8 * (view_blocks - 1) * math.prod(plan.operators.image_shape)
    nu, nv = plan.operators.detector_shape
    detector_columns = sum(window.stop - window.start for window in windows)
    extra_projection_bytes = 4 * plan.geometry.n_angles * nu * (detector_columns - nv)
    return avoided_volume_bytes - extra_projection_bytes >= _MIN_OFFLOAD_SAVINGS_BYTES


def _resident_slab_schedule(plan, tiles):
    depth = min(plan.operators.image_shape[-1], 2 * tiles.depth)
    windows = _slab_detector_windows(plan, depth)
    return depth, windows


def host_fdk_prefers_stream(data, plan, compute_device, output_device):
    """Select a low-transfer schedule for large host-resident inference scans."""
    if (
        compute_device.type != "cuda" or data.device.type != "cpu" or not data.numel()
        or (torch.is_grad_enabled() and data.requires_grad)
    ):
        return False
    projection_bytes = math.prod(data.shape[2:]) * 4
    if projection_bytes < _MIN_HOST_STREAM_BYTES:
        return False
    volume_resident = output_device == compute_device
    available = _available_cuda_bytes(compute_device)
    if volume_resident:
        available -= math.prod(plan.operators.image_shape) * data.shape[0] * data.shape[1] * 4
    budget = min(plan.workspace_bytes, int(available * 0.75))
    try:
        tiles = _tile_shape(plan, budget, volume_resident=volume_resident)
    except ValueError:
        return False
    if volume_resident:
        return 2 * projection_bytes > budget
    if output_device.type != "cpu":
        return False
    depth, windows = _resident_slab_schedule(plan, tiles)
    if depth == plan.operators.image_shape[-1]:
        return True
    # Re-filtering overlapping detector columns can cost more than the full
    # pass on smaller scans. Cap this extra work at one full detector pass.
    columns = sum(window.stop - window.start for window in windows)
    detector_columns = plan.operators.detector_shape[-1]
    low_overlap = 4 * columns <= 5 * detector_columns
    large_scan = projection_bytes >= _MIN_REPEATED_SLAB_PROJECTION_BYTES and columns <= 2 * detector_columns
    return (low_overlap or large_scan) and _slab_major_worthwhile(plan, tiles, windows)


def _to_compute(tensor, device):
    return tensor.to(device=device, dtype=torch.float32).resolve_neg().contiguous()


def _filter_views(projection, cosine, redundancy, ramp, columns, transpose):
    output = None
    if projection.is_cuda:
        from ..kernels._fdk_fft import try_filter

        # The tile planner reserves padded rows for the cuFFT fallback. The
        # fused FFT needs only a twiddle table in global memory, so it can
        # process the entire detector window (also for the transpose).
        padded = 2 * (ramp.numel() - 1)
        workspace = projection.shape[2] * columns * padded * _FFT_BYTES_PER_SAMPLE
        output = torch.empty_like(projection, memory_format=torch.contiguous_format)
        if try_filter(projection, output, cosine, redundancy, ramp, transpose, workspace, _filter_table):
            return output
    if columns >= projection.shape[-1]:
        del output
        return _filter_fdk_block(projection, cosine, redundancy, ramp, transpose).contiguous()
    if output is None:
        output = torch.empty_like(projection, memory_format=torch.contiguous_format)
    for start in range(0, projection.shape[-1], columns):
        view = slice(start, start + columns)
        output[..., view] = _filter_fdk_block(
            projection[..., view], cosine[view], redundancy, ramp, transpose
        )
    return output


def _try_pinned_buffers(size, slots, device):
    with torch.cuda.device(device):
        try:
            return tuple(torch.empty(size, dtype=torch.float32, device="cpu", pin_memory=True) for _ in range(slots))
        except RuntimeError:
            # The pinned host allocator can be unavailable or run out of memory.
            return (None,) * slots


class _PinnedViewUpload:
    """Stage pageable host projections in a reusable pinned buffer."""

    def __init__(self, buffer, device):
        self.buffer = buffer
        self.stream = torch.cuda.current_stream(device)
        self.ready = torch.cuda.Event()
        self.busy = False

    @classmethod
    def try_create(cls, source, device, block_samples):
        if (
            device.type != "cuda" or source.device.type != "cpu" or source.is_pinned()
            or math.prod(source.shape[2:]) * 4 < _MIN_PINNED_UPLOAD_BYTES
            or block_samples <= 0
        ):
            return None
        block_samples = min(block_samples, _MAX_PINNED_UPLOAD_BYTES // 4)
        buffer, = _try_pinned_buffers(block_samples, 1, device)
        return None if buffer is None else cls(buffer, device)

    def upload(self, source):
        views = self.buffer.numel() // math.prod(source.shape[1:])
        if not views:
            return _to_compute(source, self.stream.device)
        data = torch.empty(source.shape, device=self.stream.device, dtype=torch.float32)
        # Keep the FFT block intact even if its upload needs multiple DMA
        # calls. The pinned allocation holds only whole view rows.
        for block, target in zip(source.split(views), data.split(views)):
            if self.busy:
                self.ready.synchronize()
            host = self.buffer[:block.numel()].view(block.shape)
            host.copy_(block)
            target.copy_(host, non_blocking=True)
            self.ready.record(self.stream)
            self.busy = True
        return data


def _stream_output_slabs(data, output, plan, cosine, sine, depth, windows, budget):
    """Keep each output slab resident until all contributing views are filtered."""
    geometry = plan.geometry
    operators = plan.operators
    nx, ny, nz = operators.image_shape
    nu, nv = operators.detector_shape
    padded = 1 << (2 * nu - 1).bit_length()
    detector_budget = budget - 8 * (nu * nv + padded) - 4 * nx * ny * depth
    device = cosine.device
    filter_cosine, ramp = _fdk_parameters(geometry, plan.filter_type, torch.float32, device)
    storage = torch.empty(nx * ny * depth, dtype=torch.float32, device=device)
    stage = None
    if (
        device.type == "cuda" and depth < nz and nx * ny * nz * 4 >= _MIN_PINNED_OFFLOAD_BYTES
        and storage.numel() * 4 <= _MAX_PINNED_SLAB_BYTES
    ):
        stage, = _try_pinned_buffers(storage.numel(), 1, device)
    completion = torch.cuda.Event() if stage is not None else None
    stream = torch.cuda.current_stream(device) if stage is not None else None
    schedules = []
    capacity = 0
    preferred = _preferred_columns(nu, device)
    for window in windows:
        width = window.stop - window.start
        if width:
            views, columns = _detector_tiles(nu, width, padded, detector_budget, geometry.n_angles, preferred)
            if nu * width * 4 <= _MAX_PINNED_UPLOAD_BYTES:
                capacity = max(capacity, views * nu * width)
        else:
            views = columns = 0
        schedules.append((window, width, views, columns))
    uploader = _PinnedViewUpload.try_create(data, device, capacity)
    for batch in range(data.shape[0]):
        for channel in range(data.shape[1]):
            source = data[batch, channel]
            target = output[batch, channel]
            for index, (window, width, views, columns) in enumerate(schedules):
                start = index * depth
                count = min(depth, nz - start)
                target_slab = target[..., start:start + count]
                if not width:
                    target_slab.zero_()
                    continue
                slab = storage[:nx * ny * count].view(nx, ny, count)
                crop = {"detector_v_start": window.start} if width < nv else {}
                for a_start in range(0, geometry.n_angles, views):
                    a_end = min(a_start + views, geometry.n_angles)
                    angles = slice(a_start, a_end)
                    block = source[angles, :, window]
                    measured = _to_compute(block, device) if uploader is None else uploader.upload(block)
                    redundancy = _parker_weights(geometry, measured.dtype, device, a_start, a_end - a_start)
                    filtered = _filter_views(
                        measured[None, None], filter_cosine[window], redundancy, ramp, columns, False,
                    )[0, 0]
                    del measured, redundancy
                    launch_fdk_slab(
                        filtered[None], slab[None], cosine[angles], sine[angles],
                        operators, a_start, geometry.n_angles, start, **crop,
                    )
                    del filtered
                if stage is not None:
                    # DMA into contiguous host memory, then unpack into the
                    # strided result after the caller's stream finishes it.
                    host = stage[:slab.numel()].view_as(slab)
                    host.copy_(slab, non_blocking=True)
                    completion.record(stream)
                    completion.synchronize()
                    target_slab.copy_(host)
                else:
                    target_slab.copy_(slab)


class _PinnedSlabTransport:
    """Pack strided host slabs before contiguous, asynchronous CUDA copies."""

    def __init__(self, hosts, device, depth):
        self.hosts = hosts
        self.device = device
        self.depth = depth
        self.events = (torch.cuda.Event(), torch.cuda.Event())

    @classmethod
    def try_create(cls, image_shape, tiles, device):
        nx, ny, nz = image_shape
        plane_bytes = nx * ny * 4
        if nz * plane_bytes < _MIN_PINNED_OFFLOAD_BYTES:
            return None
        depth = min(tiles.depth, _MAX_PINNED_SLAB_BYTES // plane_bytes)
        if depth == 0:
            return None
        hosts = _try_pinned_buffers(nx * ny * depth, 2, device)
        if hosts[0] is None:
            return None
        return cls(hosts, device, depth)

    def _unpack(self, slot, target):
        self.events[slot].synchronize()
        target.copy_(self.hosts[slot][:target.numel()].view_as(target))

    def accumulate(self, target, filtered, cosine, sine, operators, a_start, views):
        staged = [None, None]
        stream = torch.cuda.current_stream(self.device)
        # Allocate the device slab after filtering so its working set doesn't
        # overlap the transient FFT buffers. Both transfer slots reuse it
        # in order on the same stream.
        storage = torch.empty(self.hosts[0].shape, dtype=torch.float32, device=self.device)
        for index, z_start in enumerate(range(0, target.shape[-1], self.depth)):
            slot = index % 2
            if staged[slot] is not None:
                self._unpack(slot, staged[slot])
            target_slab = target[..., z_start:z_start + self.depth]
            host = self.hosts[slot][:target_slab.numel()].view_as(target_slab)
            slab = storage[:target_slab.numel()].view_as(target_slab)
            if a_start:
                host.copy_(target_slab)
                slab.copy_(host, non_blocking=True)
            launch_fdk_slab(
                filtered.unsqueeze(0), slab.unsqueeze(0), cosine, sine,
                operators, a_start, views, z_start, transpose=False,
            )
            host.copy_(slab, non_blocking=True)
            self.events[slot].record(stream)
            staged[slot] = target_slab
        for slot, target_slab in enumerate(staged):
            if target_slab is not None:
                self._unpack(slot, target_slab)


def _stream_tiles(data, output, plan, cosine, sine, tiles, transpose, *, view_span=None):
    """Filter each view block once and accumulate its contribution in global Z slabs."""
    operators = plan.operators
    geometry = plan.geometry
    device = cosine.device
    filter_cosine, ramp = _fdk_parameters(geometry, plan.filter_type, torch.float32, device)
    nx, ny, nz = operators.image_shape
    nu, nv = operators.detector_shape
    views = geometry.n_angles
    first, stop = (0, views) if view_span is None else (view_span.start, view_span.stop)
    transfer = None
    uploader = None
    if view_span is None and not transpose and nu * nv * 4 <= _MAX_PINNED_UPLOAD_BYTES:
        uploader = _PinnedViewUpload.try_create(data, device, tiles.views * nu * nv)
    if (
        view_span is None and not transpose and device.type == "cuda" and output.device.type == "cpu"
        and tiles.depth < nz and tiles.views < views
    ):
        transfer = _PinnedSlabTransport.try_create(operators.image_shape, tiles, device)

    for batch in range(data.shape[0]):
        for channel in range(data.shape[1]):
            target = output[batch, channel]
            for a_start in range(first, stop, tiles.views):
                a_end = min(a_start + tiles.views, stop)
                local = slice(a_start - first, a_end - first)
                angle_cos, angle_sin = cosine[a_start:a_end], sine[a_start:a_end]
                if transpose:
                    filtered = torch.zeros((a_end - a_start, nu, nv), dtype=torch.float32, device=device)
                else:
                    block = data[batch, channel, local]
                    measured = _to_compute(block, device) if uploader is None else uploader.upload(block)
                    redundancy = RedundancyWeighter.compute_weights(
                        measured[None, None], geometry, view_start=a_start
                    )
                    filtered = _filter_views(
                        measured[None, None], filter_cosine, redundancy, ramp, tiles.columns, False
                    )[0, 0]
                    del measured, redundancy

                if transfer is not None:
                    transfer.accumulate(target, filtered, angle_cos, angle_sin, operators, a_start, views)
                    del filtered
                    continue

                if not transpose and target.device == device and target.dtype == torch.float32:
                    # The output allocation is already resident. Treat the
                    # whole channel as one slab for this view block.
                    launch_fdk_slab(
                        filtered.unsqueeze(0), target.unsqueeze(0), angle_cos, angle_sin,
                        operators, a_start, views, 0,
                    )
                    del filtered
                    continue

                for z_start in range(0, nz, tiles.depth):
                    z_end = min(z_start + tiles.depth, nz)
                    if transpose:
                        slab = _to_compute(data[batch, channel, :, :, z_start:z_end], device)
                    else:
                        target_slab = target[..., z_start:z_end]
                        if a_start > first:
                            slab = _to_compute(target_slab, device)
                        elif first:
                            # The gather kernel adds for global angles > 0.
                            # A new partial transpose starts from zero locally.
                            slab = torch.zeros(target_slab.shape, dtype=torch.float32, device=device)
                        else:
                            slab = torch.empty((nx, ny, z_end - z_start), dtype=torch.float32, device=device)
                    launch_fdk_slab(
                        filtered.unsqueeze(0), slab.unsqueeze(0), angle_cos, angle_sin,
                        operators, a_start, views, z_start, transpose=transpose,
                    )
                    if not transpose:
                        target_slab.copy_(slab)
                    del slab

                if transpose:
                    redundancy = RedundancyWeighter.compute_weights(
                        filtered[None, None], geometry, view_start=a_start
                    )
                    target[local].copy_(
                        _filter_views(filtered[None, None], filter_cosine, redundancy, ramp, tiles.columns, True)[0, 0]
                    )
                    del redundancy
                del filtered


def _apply_stream(data, cosine, sine, plan, output_device, dtype, transpose):
    if transpose and cosine.is_cuda and data.numel():
        check_scatter_determinism("Streamed FDK backward")
    trailing_shape = (
        (plan.geometry.n_angles, *plan.operators.detector_shape)
        if transpose else plan.operators.image_shape
    )
    try:
        output = torch.empty((*data.shape[:2], *trailing_shape), device=output_device, dtype=dtype)
    except torch.OutOfMemoryError as exc:
        if not transpose and output_device.type == "cuda":
            raise torch.OutOfMemoryError(
                "The final FDK volume does not fit on the output device. Set offload_output=True."
            ) from exc
        raise
    if not data.numel():
        return output

    budget = plan.workspace_bytes
    if cosine.is_cuda:
        budget = min(budget, int(_available_cuda_bytes(cosine.device) * 0.75))
    volume_resident = not transpose and output.device == cosine.device
    tiles = _tile_shape(plan, budget, volume_resident=volume_resident, device=cosine.device)
    if not transpose and cosine.is_cuda and output_device.type == "cpu":
        # This path has one resident accumulator and no device staging slab.
        depth, windows = _resident_slab_schedule(plan, tiles)
        if depth == plan.operators.image_shape[-1] or _slab_major_worthwhile(plan, tiles, windows):
            try:
                _stream_output_slabs(data, output, plan, cosine, sine, depth, windows, budget)
                return output
            except torch.OutOfMemoryError:
                # Fall back to view-major tiling, which rewrites every slab.
                pass
    while True:
        try:
            _stream_tiles(data, output, plan, cosine, sine, tiles, transpose)
            return output
        except torch.OutOfMemoryError:
            if not cosine.is_cuda or (tiles.views == tiles.columns == 1 and (volume_resident or tiles.depth == 1)):
                raise
            # Retry after the failed call's temporaries have left scope. Keep
            # the output allocation and overwrite its contents on the next pass.
        tiles = _TileShape(
            max(1, tiles.views // 2), max(1, tiles.columns // 2),
            tiles.depth if volume_resident else max(1, tiles.depth // 2),
        )


class StreamedFDK(torch.autograd.Function):
    """Eager streamed FDK with the corresponding first-order transpose."""

    @staticmethod
    def forward(ctx, data, cosine, sine, plan, output_device):
        ctx.save_for_backward(cosine, sine)
        ctx.plan = plan
        ctx.input_device = data.device
        ctx.input_dtype = data.dtype
        return _apply_stream(data, cosine, sine, plan, output_device, torch.float32, False)

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        cosine, sine = ctx.saved_tensors
        output = _apply_stream(
            gradient, cosine, sine, ctx.plan, ctx.input_device, ctx.input_dtype, True
        )
        return output, None, None, None, None
