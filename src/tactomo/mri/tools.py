"""Prepare scanner trajectories and centered calibration data for MRI."""

from __future__ import annotations

import math
from numbers import Integral, Real
from typing import Literal

import torch

from ..core import TensorType
from ..core.tensors import as_tensor
from ._common import image_grid_shape
from ._nufft import density_compensation


__all__ = ["estimate_density_compensation", "extract_cartesian_acs", "trajectory_to_cycles_per_pixel"]


def trajectory_to_cycles_per_pixel(
    trajectory: TensorType,
    *,
    units: Literal["cycles/pixel", "rad/pixel", "cycles/mm", "rad/mm", "cycles/fov"],
    order: Literal["xy", "yx"],
    pixel_spacing_mm: tuple[float, float] | None = None,
    image_shape: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Convert trajectory coordinates to TacTomo's (ky, kx) cycles per pixel.

    The last axis holds two coordinates. All sample axes and the sample order
    are preserved. Physical units require ``pixel_spacing_mm=(dy, dx)``.
    ``cycles/fov`` requires the target ``image_shape=(H, W)`` and denotes
    signed Fourier-bin offsets from DC. Coordinates are neither wrapped nor
    clipped. The result is float64 for float64 input and float32 otherwise.
    """
    if units not in ("cycles/pixel", "rad/pixel", "cycles/mm", "rad/mm", "cycles/fov"):
        raise ValueError("Unsupported trajectory units.")
    if order not in ("xy", "yx"):
        raise ValueError("order must be 'xy' or 'yx'.")
    coordinates = as_tensor(trajectory)
    if (
        coordinates.layout != torch.strided or coordinates.is_nested or coordinates.is_quantized
        or coordinates.is_complex() or coordinates.dtype == torch.bool or coordinates.ndim < 2
        or coordinates.shape[-1] != 2 or not coordinates.numel()
    ):
        raise ValueError("trajectory must be a nonempty dense real array with two coordinates on its last axis.")

    angular_scale = 1 / math.tau if units in ("rad/mm", "rad/pixel") else 1.0
    if units in ("cycles/mm", "rad/mm"):
        try:
            spacing = tuple(pixel_spacing_mm)
        except TypeError as exc:
            raise ValueError("Physical trajectory units require pixel_spacing_mm=(dy, dx).") from exc
        if len(spacing) != 2 or any(
            isinstance(value, bool) or not isinstance(value, Real)
            or not math.isfinite(value) or value <= 0 for value in spacing
        ):
            raise ValueError("pixel_spacing_mm must contain two positive finite values (dy, dx).")
        scale = tuple(float(value) * angular_scale for value in spacing)
    elif units == "cycles/fov":
        scale = tuple(1 / size for size in image_grid_shape(image_shape))
    else:
        scale = (angular_scale, angular_scale)

    dtype = torch.float64 if coordinates.dtype == torch.float64 else torch.float32
    coordinates = coordinates.to(dtype=dtype)
    if order == "xy":
        coordinates = coordinates.flip(-1)
    converted = coordinates * coordinates.new_tensor(scale)
    if not bool(torch.isfinite(converted).all()):
        raise ValueError("The trajectory must be finite and representable in cycles per pixel.")
    return converted


def extract_cartesian_acs(kspace: TensorType, acs_shape: tuple[int, int]) -> torch.Tensor:
    """Extract a centered Cartesian calibration block from the final (H, W) axes.

    DC is at (H//2, W//2) on input and stays at the center bin of the output
    for every even/odd shape combination. Leading axes are retained. The
    returned Torch tensor is a view of the centered input; supply acquired
    calibration samples in this region.
    """
    data = as_tensor(kspace)
    if data.layout != torch.strided or data.is_nested or data.is_quantized or data.ndim < 2:
        raise ValueError("kspace must be a dense array with centered (H, W) last axes.")
    height, width = data.shape[-2:]
    rows, columns = image_grid_shape(acs_shape)
    if rows > height or columns > width:
        raise ValueError("acs_shape must fit within the Cartesian k-space grid.")
    top, left = height // 2 - rows // 2, width // 2 - columns // 2
    return data[..., top:top + rows, left:left + columns]


@torch.inference_mode(False)
@torch.no_grad()
def estimate_density_compensation(
    trajectory: TensorType,
    image_shape: tuple[int, int],
    *,
    iterations: int = 10,
    workspace_bytes: int = 16 * 1024**2,
) -> torch.Tensor:
    """Estimate positive density-compensation weights for a fixed 2D trajectory.

    Trajectory rows are (ky, kx) in cycles per pixel, in acquisition order.
    Pipe–Menon iteration uses the NUFFT's matched Kaiser–Bessel gridding
    stencils. ``workspace_bytes`` bounds interpolation blocks; the fixed
    stencils and oversampled grid also occupy memory. Weights sum to H * W
    for the orthonormal Fourier convention and stay on the input device.
    They are float64 for float64 trajectory data and float32 otherwise.

    Use ``mri.adjoint(samples * weights)`` for density-weighted gridding.
    Passing the weights to ``reconstruct(..., sample_weights=weights)``
    instead changes the least-squares data weighting.
    """
    shape = image_grid_shape(image_shape)
    if isinstance(iterations, bool) or not isinstance(iterations, Integral) or iterations < 1:
        raise ValueError("iterations must be a positive integer.")
    if isinstance(workspace_bytes, bool) or not isinstance(workspace_bytes, Integral) or workspace_bytes < 1:
        raise ValueError("workspace_bytes must be a positive integer.")
    points = as_tensor(trajectory).detach()
    if (
        points.layout != torch.strided or points.is_nested or not points.is_floating_point()
        or points.ndim != 2 or points.shape[1] != 2 or not points.shape[0]
    ):
        raise ValueError("trajectory must be a nonempty dense floating-point array of shape (N, 2).")
    points = points.to(dtype=torch.float64 if points.dtype == torch.float64 else torch.float32)
    if not bool(torch.isfinite(points).all()):
        raise ValueError("trajectory must contain only finite coordinates.")
    with torch.autocast(device_type=points.device.type, enabled=False):
        result = density_compensation(shape, points, int(iterations), int(workspace_bytes))
    if not bool((torch.isfinite(result) & (result > 0)).all()):
        raise ValueError("Density-compensation weights are not positive and finite for this trajectory.")
    return result
