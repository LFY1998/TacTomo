"""Independent, differentiable Z slabs for out-of-core circular FDK."""

from __future__ import annotations

from collections.abc import Iterator

import torch
from torch.autograd.function import once_differentiable

from ...core import TensorType
from ...core._blocks import BlockSource
from ...core._partition import budget_bytes, plan_blocks, resolve_devices, waves
from ..components.filters import _fdk_parameters, _parker_weights, _validate_fdk_scan
from ..kernels._operators import check_scatter_determinism
from ..kernels.cone import launch_fdk_slab
from ._fdk_streaming import (
    _FFT_BYTES_PER_SAMPLE, StreamingFDKPlan, _detector_tiles, _filter_views, _preferred_columns,
    _slab_detector_windows, _to_compute,
)
from ._slab_pipeline import ViewUpload, pipeline, use_pipeline
from .analytical import FDKReconstructor


def _apply(data, cosine, sine, plan, span, window, *, transpose=False, target=None, dtype=torch.float32, transfer=None):
    device = cosine.device
    geometry, operators = plan.geometry, plan.operators
    nx, ny, _ = operators.image_shape
    nu, nv = operators.detector_shape
    depth = span.stop - span.start
    if transpose:
        if cosine.is_cuda and data.numel():
            check_scatter_determinism("FDK slab backward")
        output = torch.empty((*data.shape[:2], geometry.n_angles, nu, nv), dtype=dtype, device=target)
        # The existing transpose scatters into the full detector. Never
        # truncate interpolation neighbors at a slab boundary.
        width = nv
        window = slice(0, nv)
    else:
        width = window.stop - window.start
        output = torch.empty((*data.shape[:2], nx, ny, depth), dtype=dtype, device=device)
    if not width or not data.numel():
        return output.zero_()

    padded = 1 << (2 * nu - 1).bit_length()
    slab_bytes = 4 * nx * ny * depth * data.shape[0] * data.shape[1]
    # During backward a projection-sized result has just been allocated. The
    # caller may also have retained other slabs since the plan was created.
    if transpose:
        remaining = budget_bytes((device,), plan.workspace_bytes) - slab_bytes
    else:
        remaining = budget_bytes((device,), plan.workspace_bytes - slab_bytes)
    remaining -= 8 * (nu * nv + padded)
    minimum = 8 * nu * width + 16 * nu + _FFT_BYTES_PER_SAMPLE * padded
    if remaining < minimum:
        raise torch.OutOfMemoryError("Insufficient FDK workspace after allocation. Reduce slab_depth or free memory.")
    views, columns = _detector_tiles(
        nu, width, padded, remaining, geometry.n_angles, _preferred_columns(nu, device),
    )
    weight, ramp = _fdk_parameters(geometry, plan.filter_type, torch.float32, device)
    crop = {"detector_v_start": window.start} if width < nv else {}

    upload = None if transfer is None else ViewUpload((views, nu, width), transfer)
    for b in range(data.shape[0]):
        for c in range(data.shape[1]):
            slab = _to_compute(data[b, c], device) if transpose else output[b, c]
            for start in range(0, geometry.n_angles, views):
                end = min(start + views, geometry.n_angles)
                angles = slice(start, end)
                parker = _parker_weights(geometry, torch.float32, device, start, end - start)
                if transpose:
                    rows = torch.zeros((1, end - start, nu, nv), dtype=torch.float32, device=device)
                else:
                    block = data[b, c, angles, :, window]
                    source = _to_compute(block, device) if upload is None else upload.upload(block)
                    rows = _filter_views(source[None, None], weight[window], parker, ramp, columns, False)[0]
                    if upload is not None:
                        upload.filtered()
                    del source, block

                launch_fdk_slab(
                    rows, slab[None], cosine[angles], sine[angles], operators,
                    start, geometry.n_angles, span.start, transpose=transpose, **crop,
                )
                if transpose:
                    output[b, c, angles].copy_(_filter_views(rows[None], weight, parker, ramp, columns, True)[0, 0])
                del rows, parker
    return output


class _Slab(torch.autograd.Function):
    @staticmethod
    def forward(ctx, data, cosine, sine, plan, span, window):
        ctx.save_for_backward(cosine, sine)
        ctx.plan, ctx.span = plan, span
        ctx.input_device, ctx.dtype = data.device, data.dtype
        return _apply(data, cosine, sine, plan, span, window)

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        cosine, sine = ctx.saved_tensors
        result = _apply(gradient, cosine, sine, ctx.plan, ctx.span, None, transpose=True,
                        target=ctx.input_device, dtype=ctx.dtype)
        return result, None, None, None, None, None


def iter_fdk(scanner, projections: TensorType | BlockSource, *, devices=None, slab_depth: int | None = None,
             workspace_bytes: int | None = None, output_device="cpu") -> Iterator[tuple[slice, torch.Tensor]]:
    """Yield ordered (Z slice, tensor) pairs without an assembled volume.

    Use a scanner with an FDK reconstructor. Devices compute disjoint slabs.
    The size limit covers scratch and the current slab on each compute device.
    Consume blocks as they arrive, e.g. write to a NumPy memory map. Backward
    is first order and needs full-sized projection gradients. A BlockSource
    allows direct reads of detector windows without a resident projection
    tensor. Keep host inputs open and unchanged until iteration ends or the
    iterator is closed. Large CUDA-to-CPU scans may prefetch one slab per GPU.
    """
    recon = getattr(scanner, "reconstructor", None)
    if not isinstance(recon, FDKReconstructor):
        raise TypeError("iter_fdk requires a CT scanner configured for FDK.")
    projector = recon.analytic_projector
    geometry = projector.geometry
    _validate_fdk_scan(geometry)
    if projector.execution.output != "torch":
        raise ValueError("iter_fdk requires output='torch'.")
    devices = resolve_devices(devices, projector.device)
    target, = resolve_devices((output_device,), projector.device)
    if isinstance(projections, BlockSource):
        data = projections.for_layout(
            projector.projection_layout, projector.projection_shape, batch_ndim=2, dtype=torch.float32,
        )
        meta = None
    else:
        data, meta = projector._prepare_sinogram_input(projections, prepare_storage=False)
    budget = budget_bytes(devices, recon.filter.workspace_bytes if workspace_bytes is None else workspace_bytes)
    plan = StreamingFDKPlan(geometry, projector._plan, recon.filter.filter_type, budget)
    nx, ny, nz = projector.image_shape
    nu, nv = geometry.detector_size
    padded = 1 << (2 * nu - 1).bit_length()
    # Reserve the full detector for the matching transpose even when the
    # forward can crop the detector height for a particular slab.
    fixed = 8 * (nu * nv + padded) + 8 * nu * nv + 16 * nu + _FFT_BYTES_PER_SAMPLE * padded
    plane = nx * ny * 4 * max(1, data.shape[0] * data.shape[1])
    blocks = plan_blocks("Z", nz, devices, slab_depth, budget, fixed=fixed, per_item=plane)
    schedule = pipeline if len(blocks) > 1 and use_pipeline(data, target, devices, nz * plane) else waves
    if schedule is pipeline:
        # Filling almost the entire workspace with Z slices can leave
        # room for only one angle per launch. Reserve up to a quarter for
        # additional input/filtered view pairs, still allowing a thin slab.
        reserve = min(budget // 4, 16 * (8 * nu * nv + 16 * nu), budget - fixed - plane)
        blocks = plan_blocks("Z", nz, devices, slab_depth, budget, fixed=fixed + reserve, per_item=plane)
    windows = _slab_detector_windows(plan, blocks.chunk_size)
    tables = {d: tuple(t.to(d) for t in projector._angle_tensors()) for d in devices}

    def compute(device, part, transfer=None):
        window = windows[part.start // blocks.chunk_size]
        if transfer is not None or not isinstance(data, torch.Tensor):
            return _apply(data, *tables[device], plan, part, window, transfer=transfer)
        return _Slab.apply(data, *tables[device], plan, part, window)

    pending = schedule(blocks, compute)
    try:
        for part, result in pending:
            yield part, projector._restore_output(result, meta, output_device=target)
            del result
    finally:
        pending.close()
