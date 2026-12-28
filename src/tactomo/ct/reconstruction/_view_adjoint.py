"""View-wise transpose of the full circular FDK reconstruction."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from math import prod

import torch
from torch.autograd.function import once_differentiable

from ...core import BlockSource, TensorType
from ...core._partition import budget_bytes, plan_blocks, positive_size, resolve_devices, waves
from ..components.filters import _validate_fdk_scan
from ..kernels._operators import check_scatter_determinism
from ._fdk_streaming import (
    _FFT_BYTES_PER_SAMPLE, StreamingFDKPlan, _stream_tiles, _tile_shape,
)
from .analytical import FDKReconstructor


def _apply(data, cosine, sine, plan, tiles, part, *, transpose, target, dtype):
    device = cosine.device
    if transpose and device.type == "cuda" and data.numel():
        check_scatter_determinism("FDK adjoint")
    tail = ((part.stop - part.start, *plan.operators.detector_shape)
            if transpose else plan.operators.image_shape)
    # Forward gathering for a nonzero first global angle adds to its destination.
    # The partial derivative starts from zero even if part.start is nonzero.
    factory = torch.empty if transpose else torch.zeros
    output = factory((*data.shape[:2], *tail), device=target, dtype=dtype)
    if data.numel():
        if device.type == "cuda":
            # Later calls may see retained outputs or a newly allocated
            # volume gradient. Recheck scratch after that allocation.
            scratch = plan.workspace_bytes - (output.nbytes if transpose else 0)
            available = budget_bytes((device,), scratch)
            if available < scratch:
                try:
                    fit = _tile_shape(plan, available)
                except ValueError as exc:
                    raise torch.OutOfMemoryError("Not enough workspace for the FDK view block.") from exc
                tiles = replace(fit, depth=min(fit.depth, tiles.depth))
        _stream_tiles(data, output, plan, cosine, sine, tiles, transpose, view_span=part)
    return output


class _ViewAdjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, data, cosine, sine, plan, tiles, part):
        ctx.save_for_backward(cosine, sine)
        ctx.settings = plan, tiles, part
        ctx.device, ctx.dtype = data.device, data.dtype
        return _apply(data, cosine, sine, plan, tiles, part, transpose=True,
                      target=cosine.device, dtype=torch.float32)

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        result = _apply(gradient, *ctx.saved_tensors, *ctx.settings, transpose=False,
                        target=ctx.device, dtype=ctx.dtype)
        return result, None, None, None, None, None


def iter_fdk_adjoint(
    scanner, volume: TensorType | BlockSource, *, devices=None, view_chunk_size: int | None = None,
    slab_depth: int | None = None, workspace_bytes: int | None = None, output_device="cpu",
) -> Iterator[tuple[slice, torch.Tensor]]:
    """Yield the FDK input gradient in acquisition order, one view group at a time.

    Supply a volume-shaped upstream gradient, optionally a CPU BlockSource.
    Each view group visits all Z slabs, applies transpose filtering once, and
    returns an independent AUV block with any declared batch axes. For the
    physical line-integral projector use scanner.project instead.
    """
    recon = getattr(scanner, "reconstructor", None)
    if not isinstance(recon, FDKReconstructor):
        raise TypeError("iter_fdk_adjoint requires a CT scanner configured for FDK.")
    projector = recon.analytic_projector
    geometry = projector.geometry
    _validate_fdk_scan(geometry)
    if projector.execution.output != "torch":
        raise ValueError("iter_fdk_adjoint requires output='torch'.")
    devices = resolve_devices(devices, projector.device)
    target, = resolve_devices((output_device,), projector.device)
    if isinstance(volume, BlockSource):
        data = volume.for_layout(projector.layout, projector.image_shape, batch_ndim=2, dtype=torch.float32)
    else:
        data, _ = projector._prepare_input(
            volume, projector.image_shape, name="Volume", layout=projector.layout, prepare_storage=False,
        )

    budget = budget_bytes(devices, recon.filter.workspace_bytes if workspace_bytes is None else workspace_bytes)
    plan = StreamingFDKPlan(geometry, projector._plan, recon.filter.filter_type, budget)
    nx, ny, _ = projector.image_shape
    nu, nv = projector.projection_shape[1:]
    padded = 1 << (2 * nu - 1).bit_length()
    # Reserve at least one batched detector view before planning the scratch
    # for transpose scattering and the weighted FFT. Shrink the group if its
    # own output would exceed the remaining workspace.
    output_view = 4 * nu * nv * max(1, prod(data.shape[:2]))
    tiles = _tile_shape(plan, budget - output_view)
    if slab_depth is not None:
        tiles = replace(tiles, depth=min(tiles.depth, positive_size(slab_depth, "slab_depth")))
    fixed = 8 * (nu * nv + padded + nx * ny * tiles.depth)
    per_view = output_view + 8 * nu * nv + 16 * nu + _FFT_BYTES_PER_SAMPLE * padded * tiles.columns
    limit = tiles.views
    if view_chunk_size is not None:
        limit = min(limit, positive_size(view_chunk_size, "view_chunk_size"))
    blocks = plan_blocks("A", geometry.n_angles, devices, limit, budget, fixed=fixed, per_item=per_view)
    tables = {d: tuple(t.to(d) for t in projector._angle_tensors()) for d in devices}

    def compute(device, part):
        if isinstance(data, BlockSource):
            return _apply(data, *tables[device], plan, tiles, part, transpose=True,
                          target=device, dtype=torch.float32)
        return _ViewAdjoint.apply(data, *tables[device], plan, tiles, part)

    for part, result in waves(blocks, compute):
        yield part, projector._restore_output(result, None, output_device=target)
        del result
