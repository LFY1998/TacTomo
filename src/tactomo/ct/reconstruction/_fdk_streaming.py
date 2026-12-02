"""Memory-bounded application of the circular FDK operator and its transpose."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch.autograd.function import once_differentiable

from ..components.filters import RedundancyWeighter, _fdk_parameters, _filter_fdk_block
from ..geometry import ConeBeamGeometry
from ..kernels._operators import OperatorPlan, check_scatter_determinism
from ..kernels.cone import launch_fdk_slab
from ..types import FilterType


@dataclass(frozen=True)
class StreamingFDKPlan:
    geometry: ConeBeamGeometry
    operators: OperatorPlan
    filter_type: FilterType
    workspace_bytes: int
    copy_input: bool


@dataclass(frozen=True)
class _TileShape:
    views: int
    columns: int
    depth: int


def _available_cuda_bytes(device):
    free, _ = torch.cuda.mem_get_info(device)
    reusable = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    return free + max(0, reusable)


def full_fdk_fits(data, projector, workspace_bytes):
    """Estimate peak allocations on the compute device for the fast path."""
    if projector.device.type != "cuda" or not data.numel():
        return True
    nu, nv = projector.geometry.detector_size
    padded = 1 << (2 * nu - 1).bit_length()
    conversion_bytes = 0
    if (
        data.device != projector.device or data.dtype != torch.float32
        or not data.is_contiguous() or data.is_neg() or projector.execution.copy_input
    ):
        conversion_bytes = data.numel() * 4
    filtered_bytes = data.numel() * 4
    output_bytes = math.prod(projector.image_shape) * data.shape[0] * data.shape[1] * 4
    # The output volume and FFT temporaries are allocated during different stages.
    fft_view = data.shape[0] * data.shape[1] * nv * padded * 24
    fft_bytes = max(fft_view, min(workspace_bytes, data.shape[2] * fft_view))
    estimate = conversion_bytes + filtered_bytes + max(output_bytes, fft_bytes + 8 * nu * nv)
    return estimate <= _available_cuda_bytes(projector.device) * 0.75


def _tile_shape(plan, budget):
    nx, ny, nz = plan.operators.image_shape
    nu, nv = plan.operators.detector_shape
    padded = 1 << (2 * nu - 1).bit_length()
    detector_bytes = 4 * nu * nv
    geometry_bytes = 2 * detector_bytes + 8 * padded
    view_bytes = 2 * detector_bytes + 16 * nu
    plane_bytes = 8 * nx * ny
    fft_row_bytes = 24 * padded
    minimum = geometry_bytes + view_bytes + plane_bytes + fft_row_bytes
    if budget < minimum:
        raise ValueError(
            f"Streaming FDK needs at least {minimum} bytes of workspace for one view, "
            f"one FFT row, and one Z plane. Effective workspace is {budget} bytes."
        )
    # Balance accumulator depth and detector work. FFTs can group V columns
    # independently to make even a high-resolution single view fit the budget.
    depth = min(nz, 1 + (budget - minimum) // (2 * plane_bytes))
    detector_budget = budget - geometry_bytes - depth * plane_bytes
    views = min(
        plan.geometry.n_angles,
        max(1, detector_budget // (view_bytes + min(nv, 4) * fft_row_bytes)),
    )
    columns = min(nv, (detector_budget - views * view_bytes) // (views * fft_row_bytes))
    return _TileShape(views, columns, depth)


def _to_compute(tensor, device, *, copy=False):
    return tensor.to(device=device, dtype=torch.float32, copy=copy).resolve_neg().contiguous()


def _filter_views(projection, cosine, redundancy, ramp, columns, transpose):
    if columns >= projection.shape[-1]:
        return _filter_fdk_block(projection, cosine, redundancy, ramp, transpose).contiguous()
    output = torch.empty_like(projection, memory_format=torch.contiguous_format)
    for start in range(0, projection.shape[-1], columns):
        view = slice(start, start + columns)
        output[..., view] = _filter_fdk_block(
            projection[..., view], cosine[view], redundancy, ramp, transpose
        )
    return output


def _stream_tiles(data, output, plan, cosine, sine, tiles, transpose):
    """Filter each view block once and accumulate its contribution in global Z slabs."""
    operators = plan.operators
    geometry = plan.geometry
    device = cosine.device
    filter_cosine, ramp = _fdk_parameters(geometry, plan.filter_type, torch.float32, device)
    nx, ny, nz = operators.image_shape
    nu, nv = operators.detector_shape
    views = geometry.n_angles
    for batch in range(data.shape[0]):
        for channel in range(data.shape[1]):
            source = data[batch, channel]
            target = output[batch, channel]
            for a_start in range(0, views, tiles.views):
                a_end = min(a_start + tiles.views, views)
                angle_cos, angle_sin = cosine[a_start:a_end], sine[a_start:a_end]
                if transpose:
                    filtered = torch.zeros((a_end - a_start, nu, nv), dtype=torch.float32, device=device)
                else:
                    measured = _to_compute(source[a_start:a_end], device, copy=plan.copy_input)
                    redundancy = RedundancyWeighter.compute_weights(
                        measured[None, None], geometry, view_start=a_start
                    )
                    filtered = _filter_views(
                        measured[None, None], filter_cosine, redundancy, ramp, tiles.columns, False
                    )[0, 0]
                    del measured, redundancy

                for z_start in range(0, nz, tiles.depth):
                    z_end = min(z_start + tiles.depth, nz)
                    if transpose:
                        slab = _to_compute(source[..., z_start:z_end], device)
                    else:
                        target_slab = target[..., z_start:z_end]
                        if target_slab.device == device and target_slab.is_contiguous():
                            slab = target_slab
                        elif a_start:
                            slab = _to_compute(target_slab, device)
                        else:
                            slab = torch.empty((nx, ny, z_end - z_start), dtype=torch.float32, device=device)
                    launch_fdk_slab(
                        filtered.unsqueeze(0), slab.unsqueeze(0), angle_cos, angle_sin,
                        operators, a_start, views, z_start, transpose=transpose,
                    )
                    if not transpose and slab is not target_slab:
                        target_slab.copy_(slab)
                    del slab

                if transpose:
                    redundancy = RedundancyWeighter.compute_weights(
                        filtered[None, None], geometry, view_start=a_start
                    )
                    target[a_start:a_end].copy_(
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
    tiles = _tile_shape(plan, budget)
    while True:
        try:
            _stream_tiles(data, output, plan, cosine, sine, tiles, transpose)
            return output
        except torch.OutOfMemoryError:
            if not cosine.is_cuda or tiles == _TileShape(1, 1, 1):
                raise
            # Retry after the failed call's temporaries have left scope. Keep
            # the output allocation and overwrite its contents on the next pass.
        tiles = _TileShape(
            max(1, tiles.views // 2), max(1, tiles.columns // 2), max(1, tiles.depth // 2)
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
