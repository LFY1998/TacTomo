"""Fixed receiver calibration for Cartesian and non-Cartesian MRI."""

from __future__ import annotations

import math
from numbers import Integral, Real

import torch
from torch.nn.functional import pad

from ..core import ExecutionConfig, TensorType
from ..core.tensors import as_tensor
from ._common import complex_coils, image_grid_shape
from .noncartesian import NonCartesianMRI


def _signal(data, name):
    tensor = as_tensor(data)
    if tensor.layout != torch.strided or tensor.is_nested or tensor.is_quantized:
        raise ValueError(f"{name} must be a dense, unquantized array.")
    dtype = torch.complex128 if tensor.dtype in (torch.float64, torch.complex128) else torch.complex64
    return tensor.to(dtype=dtype)


def _check_finite(tensor, name):
    if not torch.isfinite(tensor).all().item():
        raise ValueError(f"{name} must contain only finite values.")


def _coil_axis(tensor, axis):
    if isinstance(axis, bool) or not isinstance(axis, Integral) or not -tensor.ndim <= axis < tensor.ndim:
        raise ValueError("coil_axis must identify one array dimension.")
    if tensor.shape[axis] == 0:
        raise ValueError("The coil dimension must contain at least one receiver.")
    return int(axis)


def _snapshots(data, axis, name):
    tensor = _signal(data, name)
    coil_axis = _coil_axis(tensor, axis)
    count = tensor.shape[coil_axis]
    snapshots = tensor.movedim(coil_axis, 0).reshape(count, -1)
    if not snapshots.shape[-1]:
        raise ValueError(f"{name} must contain at least one snapshot.")
    _check_finite(snapshots, name)
    return snapshots


@torch.no_grad()
def estimate_noise_covariance(noise: TensorType, *, coil_axis: int = 0) -> torch.Tensor:
    """Estimate complex receiver covariance from centered noise-only snapshots.

    All other dimensions index snapshots. Uses the unbiased sample covariance
    with entries E[n_i conj(n_j)]. The result is on the noise input's device.
    """
    snapshots = _snapshots(noise, coil_axis, "Noise")
    count = snapshots.shape[-1]
    if count < 2:
        raise ValueError("Noise covariance requires at least two snapshots.")
    normalized = (snapshots - snapshots.mean(dim=-1, keepdim=True)) / math.sqrt(count - 1)
    covariance = normalized @ normalized.mH
    return 0.5 * covariance + 0.5 * covariance.mH


class CoilTransform(torch.nn.Module):
    """A fixed receiver-axis matrix for prewhitening and coil compression."""

    @torch.inference_mode(False)
    def __init__(self, matrix: TensorType):
        super().__init__()
        matrix = _signal(matrix, "Receiver matrix")
        if matrix.ndim != 2 or not all(matrix.shape):
            raise ValueError("Receiver matrix must have shape (output_coils, input_coils).")
        _check_finite(matrix, "Receiver matrix")
        components = torch.view_as_real(matrix.detach().resolve_conj().resolve_neg()).clone()
        self.register_buffer("_components", components)

    @classmethod
    @torch.no_grad()
    def fit(
        cls,
        calibration: TensorType,
        *,
        noise_covariance: TensorType | None = None,
        n_coils: int | None = None,
        coil_axis: int = 0,
    ) -> CoilTransform:
        """Whiten with Cholesky, then retain leading whitened signal components.

        Use noise-only data for covariance and signal data for compression.
        The same resulting transform can be applied to k-space and coil maps.
        """
        snapshots = _snapshots(calibration, coil_axis, "Calibration")
        count, samples = snapshots.shape
        retained = count if n_coils is None else n_coils
        if isinstance(retained, bool) or not isinstance(retained, Integral) or not 1 <= retained <= count:
            raise ValueError("n_coils must be between 1 and the number of input coils.")
        if retained < count and retained > samples:
            raise ValueError("Compression requires at least n_coils calibration snapshots.")

        dtype = snapshots.dtype
        whiten = torch.eye(count, dtype=torch.complex128, device=snapshots.device)
        if noise_covariance is not None:
            covariance = _signal(noise_covariance, "noise_covariance")
            if tuple(covariance.shape) != (count, count):
                raise ValueError(f"noise_covariance must have shape ({count}, {count}).")
            _check_finite(covariance, "noise_covariance")
            tolerance = 16 * torch.finfo(covariance.real.dtype).eps
            dtype = torch.promote_types(dtype, covariance.dtype)
            covariance = covariance.to(device=snapshots.device, dtype=torch.complex128)
            maximum = covariance.abs().max()
            if ((covariance - covariance.mH).abs().max() > tolerance * maximum).item():
                raise ValueError("noise_covariance must be Hermitian.")
            lower, info = torch.linalg.cholesky_ex(0.5 * covariance + 0.5 * covariance.mH)
            if info.item():
                raise ValueError("noise_covariance must be positive definite.")
            whiten = torch.linalg.solve_triangular(lower, whiten, upper=False)

        if retained < count:
            weighted = whiten @ snapshots.to(dtype=torch.complex128)
            weighted = weighted / math.sqrt(samples)
            correlation = weighted @ weighted.mH
            _, vectors = torch.linalg.eigh(correlation)
            whiten = vectors[:, -retained:].flip(1).mH @ whiten
        return cls(whiten.to(dtype=dtype))

    @property
    def matrix(self) -> torch.Tensor:
        """Matrix with measurement order (output_coils, input_coils)."""
        return complex_coils(self._components)

    def forward(self, data: TensorType, *, coil_axis: int = 0) -> torch.Tensor:
        """Apply the fixed transform, preserving other axes and data gradients."""
        tensor = _signal(data, "Receiver data")
        axis = _coil_axis(tensor, coil_axis)
        matrix = self.matrix
        if tensor.shape[axis] != matrix.shape[1]:
            raise ValueError(f"coil_axis must contain {matrix.shape[1]} input coils.")
        dtype = torch.promote_types(matrix.dtype, tensor.dtype)
        matrix = matrix.to(device=tensor.device, dtype=dtype)
        return (tensor.to(dtype=dtype).movedim(axis, -1) @ matrix.mT).movedim(-1, axis)


def _weights(sample_weights, shape, data):
    weights = as_tensor(sample_weights)
    if (
        weights.layout != torch.strided or weights.is_nested or weights.is_quantized
        or weights.is_complex() or tuple(weights.shape) != tuple(shape)
    ):
        raise ValueError(f"sample_weights must be a dense, real array of shape {tuple(shape)}.")
    weights = weights.to(device=data.device, dtype=torch.float64)
    if not (torch.isfinite(weights) & (weights >= 0)).all().item():
        raise ValueError("sample_weights must be finite and nonnegative.")
    return weights


def _calibration_window(radius, limit):
    relative = (radius / limit).clamp_max(1)
    return torch.where(radius < limit, torch.cos((math.pi / 2) * relative).square(), 0.0)


def _windowed_signal(data, taper, weights):
    if weights is not None:
        weights = torch.where(taper > 0, weights, 0.0)
        peak = weights.max()
        taper = taper * (weights / torch.where(peak > 0, peak, 1.0))
    # A common scale cancels in the image/RSS ratio. Isolate the passband
    # first so unused samples cannot set that scale.
    real, imaginary = data.real * taper, data.imag * taper
    scale = torch.maximum(real.abs().max(), imaginary.abs().max())
    scale = torch.where(scale > 0, scale, 1.0)
    dtype = data.real.dtype
    return torch.complex((real / scale).to(dtype=dtype), (imaginary / scale).to(dtype=dtype))


def _cartesian_coil_images(data, image_shape, radius, sample_weights):
    if data.ndim != 3 or not all(data.shape):
        raise ValueError("Cartesian calibration must have shape (K, H, W).")
    height, width = data.shape[-2:]
    out_height, out_width = data.shape[-2:] if image_shape is None else image_grid_shape(image_shape)
    if out_height < height or out_width < width:
        raise ValueError("The image_shape must contain the centered Cartesian calibration grid.")
    row = (torch.arange(height, device=data.device, dtype=torch.float64) - height // 2) / out_height
    col = (torch.arange(width, device=data.device, dtype=torch.float64) - width // 2) / out_width
    frequency = torch.hypot(row[:, None], col[None])
    taper = _calibration_window(frequency, radius)
    weights = _weights(sample_weights, (height, width), data) if sample_weights is not None else None
    top, left = out_height // 2 - height // 2, out_width // 2 - width // 2
    centered = pad(_windowed_signal(data, taper, weights), (left, out_width - width - left, top, out_height - height - top))
    return torch.fft.fftshift(torch.fft.ifft2(torch.fft.ifftshift(centered, dim=(-2, -1)), norm="ortho"), dim=(-2, -1))


def _noncartesian_coil_images(data, trajectory, image_shape, radius, sample_weights, workspace_bytes):
    if data.ndim != 2 or not all(data.shape):
        raise ValueError("Non-Cartesian calibration must have shape (K, N).")
    shape = image_grid_shape(image_shape)
    points = as_tensor(trajectory)
    if (
        points.layout != torch.strided or points.is_nested or not points.is_floating_point()
        or points.shape != (data.shape[-1], 2)
    ):
        raise ValueError("trajectory must be a dense real array with shape (N, 2).")
    dtype = torch.float64 if points.dtype == torch.float64 else torch.float32
    points = points.to(device=data.device, dtype=dtype)
    _check_finite(points, "trajectory")
    frequency = torch.linalg.vector_norm(points.double(), dim=-1)
    selected = frequency < radius
    if not selected.any().item():
        raise ValueError("No non-Cartesian samples lie inside calibration_radius.")
    taper = _calibration_window(frequency[selected], radius)
    weights = _weights(sample_weights, (data.shape[-1],), data)[selected] if sample_weights is not None else None
    mri = NonCartesianMRI(
        shape, points[selected], backend="nufft", workspace_bytes=workspace_bytes,
        execution=ExecutionConfig(device=data.device),
    )
    # Independent image channels here represent one adjoint per receiver.
    return mri.adjoint(_windowed_signal(data[:, selected], taper, weights).unsqueeze(0))[0]


@torch.no_grad()
def estimate_coil_sensitivities(
    kspace: TensorType,
    *,
    trajectory: TensorType | None = None,
    image_shape: tuple[int, int] | None = None,
    calibration_radius: float = 0.12,
    sample_weights: TensorType | None = None,
    support_threshold: float = 0.02,
    workspace_bytes: int = 16 * 1024**2,
) -> torch.Tensor:
    """Estimate unit-RSS coil maps from smoothly windowed central k-space.

    With a trajectory, use KN data and (ky,kx) coordinates in cycles per pixel.
    Otherwise use centered Cartesian KHW data or a centered ACS crop with
    explicit output image_shape. Return fixed KHW maps on the data device.
    """
    if (
        isinstance(calibration_radius, bool) or not isinstance(calibration_radius, Real)
        or not math.isfinite(calibration_radius) or calibration_radius <= 0
    ):
        raise ValueError("calibration_radius must be positive and finite.")
    if (
        isinstance(support_threshold, bool) or not isinstance(support_threshold, Real)
        or not 0 <= support_threshold < 1
    ):
        raise ValueError("support_threshold must be in [0, 1).")
    data = _signal(kspace, "Calibration")
    _check_finite(data, "Calibration")
    if trajectory is None:
        images = _cartesian_coil_images(data, image_shape, calibration_radius, sample_weights)
    else:
        images = _noncartesian_coil_images(data, trajectory, image_shape, calibration_radius, sample_weights, workspace_bytes)
    rss = torch.linalg.vector_norm(images, dim=0)
    supported = rss > (rss.max() * support_threshold)
    return torch.where(supported, images / torch.where(supported, rss, 1.0), 0.0)
