"""Kaiser–Bessel interpolation on a two-times oversampled Fourier grid."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch.nn.functional import pad

from . import _nufft_cuda


_WIDTH = 6
_BETA = math.pi * math.sqrt((0.75 * _WIDTH) ** 2 - 0.8)
_AXES = (-2, -1)


class _GridPlan(NamedTuple):
    indices: torch.Tensor
    weights: torch.Tensor
    deapodization: torch.Tensor
    spread_plan: torch.Tensor | None = None


def _interpolation_stencils(image_shape, trajectory, *, calibrating=False):
    points = trajectory.to(torch.float64).remainder(1)
    grid_size = torch.tensor([2 * size for size in image_shape], dtype=points.dtype, device=points.device)
    location = points * grid_size
    offsets = torch.arange(_WIDTH, device=points.device)
    nearest = (location.floor().to(torch.int64) - _WIDTH // 2 + 1)[..., None] + offsets
    distance = (location[..., None] - nearest) * (2 / _WIDTH)
    normalization = torch.special.i0(torch.tensor(_BETA, dtype=points.dtype, device=points.device))
    support = (1 - distance.square()).clamp_min_(0)
    if calibrating:
        # I0(beta sqrt(z)) is analytic at z=0 although sqrt' is infinite.
        # The edge belongs to the stencil selected by floor(location).
        small = support < 1e-7
        z = (_BETA**2 / 4) * support
        regular = torch.special.i0(_BETA * torch.where(small, 1.0, support).sqrt())
        weights = torch.where(small, 1 + z * (1 + z * (0.25 + z / 36)), regular) / normalization
    else:
        weights = torch.special.i0(_BETA * support.sqrt_()) / normalization
    indices = nearest.remainder(grid_size.to(torch.int64)[None, :, None]).contiguous()
    return indices, weights.to(trajectory.dtype).contiguous(), normalization


def make_grid_plan(image_shape, trajectory, *, calibrating=False):
    """Calibrate the two separable stencils and the image-domain correction."""
    indices, weights, normalization = _interpolation_stencils(image_shape, trajectory, calibrating=calibrating)
    correction = []
    for size in image_shape:
        coordinates = torch.arange(size, device=trajectory.device, dtype=torch.float64) - size // 2
        argument = (math.pi * _WIDTH / (2 * size)) * coordinates
        root = (_BETA**2 - argument.square()).sqrt_()
        correction.append((normalization / _WIDTH) * root / root.sinh())
    deapodization = (correction[0][:, None] * correction[1][None, :]) / math.sqrt(math.prod(image_shape))
    spread = None
    if not calibrating and trajectory.is_cuda and trajectory.dtype == torch.float32:
        try:
            spread = _nufft_cuda.spread_plan(indices, tuple(2 * size for size in image_shape))
        except torch.cuda.OutOfMemoryError:
            # Sorting is optional. Direct spreading uses the same calibration.
            pass
    return _GridPlan(indices, weights, deapodization.to(trajectory.dtype), spread)


def _trainable_samples(source, indices, weights, width, samples, channels, checkpoint):
    from torch.utils.checkpoint import checkpoint as recompute

    def gather(grid, neighbors, factors):
        y, x = neighbors.unbind(1)
        row, column = factors.unbind(1)
        linear = (y[:, :, None] * width + x[:, None, :]).flatten()
        kernel = (row[:, :, None] * column[:, None, :]).flatten(1)
        values = grid.index_select(-1, linear).unflatten(-1, kernel.shape)
        return (values * kernel).sum(-1)

    batches = []
    for grid in source.split(channels):
        parts = []
        for neighbors, factors in zip(indices.split(samples), weights.split(samples)):
            if checkpoint:
                part = recompute(gather, grid, neighbors, factors, use_reentrant=False, preserve_rng_state=False)
            else:
                part = gather(grid, neighbors, factors)
            parts.append(part)
        batches.append(torch.cat(parts, dim=-1))
    return torch.cat(batches)


def _resample(data, indices, weights, grid_shape, workspace_bytes, transpose, spread_plan=None,
              *, calibrating=False, checkpoint=False):
    """Interpolate a Fourier grid or spread its exact transpose."""
    samples = indices.shape[0]
    grid_elements = math.prod(grid_shape)
    length = grid_elements if transpose else samples
    output_shape = (*data.shape[:-1], length)
    if not data.numel():
        return data.new_empty(output_shape)

    source = data.reshape(-1, data.shape[-1])
    stencil_bytes = _WIDTH**2 * (indices.element_size() + weights.element_size())
    values_bytes = 2 * _WIDTH**2 * data.element_size()
    batch_size = min(source.shape[0], (workspace_bytes - stencil_bytes) // values_bytes)
    if batch_size < 1:
        raise ValueError(
            f"NUFFT interpolation needs at least {stencil_bytes + values_bytes} workspace bytes "
            "for one sample and channel."
        )
    sample_count = workspace_bytes // (stencil_bytes + batch_size * values_bytes)
    if calibrating:
        return _trainable_samples(
            source, indices, weights, grid_shape[1], sample_count, batch_size, checkpoint,
        ).reshape(output_shape)
    output = data.new_empty(output_shape)
    destination = output.reshape(-1, length)
    if transpose:
        destination.zero_()
    if _nufft_cuda.available(source, spread=transpose):
        _nufft_cuda.resample(source, destination, indices, weights, grid_shape[1], transpose, spread_plan)
        return output

    for start in range(0, samples, sample_count):
        block = slice(start, start + sample_count)
        y, x = indices[block].unbind(1)
        row, column = weights[block].unbind(1)
        linear = (y[:, :, None] * grid_shape[1] + x[:, None, :]).reshape(-1)
        kernel = (row[:, :, None] * column[:, None, :]).flatten(1)
        for offset in range(0, source.shape[0], batch_size):
            batch = slice(offset, offset + batch_size)
            if transpose:
                contributions = (source[batch, block, None] * kernel).flatten(-2)
                destination[batch].index_add_(-1, linear, contributions)
            else:
                gathered = source[batch].index_select(-1, linear).unflatten(-1, kernel.shape)
                destination[batch, block] = gathered.mul_(kernel).sum(-1)
    return output


def density_compensation(image_shape, trajectory, iterations, workspace_bytes):
    """Apply the Pipe–Menon update with the positive gridding stencil Gram operator."""
    indices, kernel, _ = _interpolation_stencils(image_shape, trajectory)
    grid_shape = tuple(2 * size for size in image_shape)
    values = trajectory.new_ones(trajectory.shape[0])
    for _ in range(iterations):
        grid = _resample(values, indices, kernel, grid_shape, workspace_bytes, True)
        response = _resample(grid, indices, kernel, grid_shape, workspace_bytes, False)
        values = values / response
    return values / values.sum() * math.prod(image_shape)


def _gridded_transform(data, indices, weights, deapodization, spread_plan, workspace_bytes, transpose,
                       *, calibrating=False, checkpoint=False):
    image_shape = deapodization.shape
    grid_shape = tuple(2 * dim for dim in image_shape)
    height, width = image_shape
    top = grid_shape[0] // 2 - height // 2
    left = grid_shape[1] // 2 - width // 2
    if not data.numel():
        return data.new_empty((*data.shape[:-1], height * width if transpose else indices.shape[0]))
    weights = weights.to(data.real.dtype)
    deapodization = deapodization.to(data.real.dtype)

    with torch.autocast(device_type=data.device.type, enabled=False):
        native = not calibrating and _nufft_cuda.available(data)
        if transpose:
            grid = _resample(data, indices, weights, grid_shape, workspace_bytes, True, spread_plan)
            image = torch.fft.ifft2(grid.unflatten(-1, grid_shape), norm="forward")
            del grid
            if native:
                return _nufft_cuda.center_image(image, deapodization, crop=True)
            padded = torch.fft.fftshift(image, dim=_AXES)
            cropped = padded[..., top:top + height, left:left + width]
            return (cropped * deapodization).flatten(-2)
        if native:
            padded = _nufft_cuda.center_image(data, deapodization, crop=False)
        else:
            image = data.unflatten(-1, image_shape) * deapodization
            padded = torch.fft.ifftshift(pad(image, (left, width - left, top, height - top)), dim=_AXES)
        grid = torch.fft.fft2(padded).flatten(-2)
        del padded
        return _resample(grid, indices, weights, grid_shape, workspace_bytes, False,
                         calibrating=calibrating, checkpoint=checkpoint)


class GriddedFourier(torch.autograd.Function):
    """Replay the same gridding calibration for the complex adjoint."""

    @staticmethod
    def forward(data, indices, weights, deapodization, spread_plan, workspace_bytes, transpose):
        return _gridded_transform(data, indices, weights, deapodization, spread_plan, workspace_bytes, transpose)

    @staticmethod
    def setup_context(ctx, inputs, output):
        _, *plan, ctx.workspace_bytes, ctx.transpose = inputs
        ctx.save_for_backward(*plan)
        ctx.save_for_forward(*plan)

    @staticmethod
    def backward(ctx, gradient):
        derivative = GriddedFourier.apply(gradient, *ctx.saved_tensors, ctx.workspace_bytes, not ctx.transpose)
        return derivative, None, None, None, None, None, None

    @staticmethod
    def jvp(ctx, direction, _indices, _weights, _deapodization, _spread_plan, _workspace_bytes, _transpose):
        return GriddedFourier.apply(direction, *ctx.saved_tensors, ctx.workspace_bytes, ctx.transpose)

    @staticmethod
    def vmap(info, in_dims, data, indices, weights, deapodization, spread_plan, workspace_bytes, transpose):
        mapped, *calibration_dims = in_dims
        if any(dim is not None for dim in calibration_dims):
            raise ValueError("Non-Cartesian MRI calibration is fixed across mapped inputs.")
        args = (indices, weights, deapodization, spread_plan, workspace_bytes, transpose)
        if mapped is None:
            return GriddedFourier.apply(data, *args), None
        return GriddedFourier.apply(data.movedim(mapped, 0), *args), 0
