"""Nonuniform Fourier encoding and CG-SENSE for 2D MRI."""

from __future__ import annotations

import math
from dataclasses import replace
from numbers import Integral, Real
from typing import Literal, NamedTuple

import torch

from ..core import ExecutionConfig, TensorLinearSystem, TensorType
from ..core.spec import validate_layout
from ..core.tensors import as_tensor, prepare_tensor, restore_tensor
from ._common import coil_components, complex_coils, image_grid_shape
from ._nufft import GriddedFourier, _GridPlan, make_grid_plan


class _CachedGridding(NamedTuple):
    trajectory: torch.Tensor
    version: int
    plan: _GridPlan
    stream: torch.cuda.Stream | None
    ready: torch.cuda.Event | None


def _fourier_basis(frequencies, positions, scale):
    phase = (frequencies @ positions.mT).mul_(-math.tau)
    return torch.polar(torch.ones_like(phase), phase).mul_(scale)


def _direct_transform(data, trajectory, pixels, workspace_bytes, transpose):
    samples, n_pixels = len(trajectory), len(pixels)
    out_size, in_size = (n_pixels, samples) if transpose else (samples, n_pixels)
    output = data.new_empty((*data.shape[:-1], out_size))
    if not data.numel():
        return output

    # One phase, one real magnitude and one complex Fourier value per pair.
    pair_bytes = 2 * trajectory.element_size() + data.element_size()
    pairs = workspace_bytes // pair_bytes
    sample_block = min(samples, max(1, pairs // n_pixels if n_pixels <= pairs else math.isqrt(pairs)))
    pixel_block = min(n_pixels, pairs // sample_block)
    out_block, in_block = (pixel_block, sample_block) if transpose else (sample_block, pixel_block)
    scale = 1 / math.sqrt(n_pixels)

    with torch.autocast(device_type=data.device.type, enabled=False):
        for start in range(0, out_size, out_block):
            destination = slice(start, start + out_block)
            accumulated = output[..., destination]
            accumulated.zero_()
            for source_start in range(0, in_size, in_block):
                source = slice(source_start, source_start + in_block)
                sample_slice, pixel_slice = (source, destination) if transpose else (destination, source)
                basis = _fourier_basis(trajectory[sample_slice], pixels[pixel_slice], scale)
                operator = basis.conj() if transpose else basis.mT
                accumulated.add_(data[..., source] @ operator)
                del basis, operator
    return output


class _DirectFourier(torch.autograd.Function):
    """Recompute Fourier blocks for derivatives instead of storing the dense encoding."""

    @staticmethod
    def forward(data, trajectory, pixels, workspace_bytes, transpose):
        return _direct_transform(data, trajectory, pixels, workspace_bytes, transpose)

    @staticmethod
    def setup_context(ctx, inputs, output):
        data, trajectory, pixels, ctx.workspace_bytes, ctx.transpose = inputs
        ctx.save_for_backward(trajectory, pixels, data if ctx.needs_input_grad[1] else None)
        ctx.save_for_forward(trajectory, pixels, data)
        ctx.set_materialize_grads(False)

    @staticmethod
    def backward(ctx, gradient):
        if gradient is None:
            return None, None, None, None, None
        trajectory, pixels, data = ctx.saved_tensors
        result = coordinates = None
        if ctx.needs_input_grad[0]:
            result = _DirectFourier.apply(gradient, trajectory, pixels, ctx.workspace_bytes, not ctx.transpose)
        if data is not None:
            # dA/dk_j = -2 pi i A diag(r_j). For the adjoint interchange
            # data and gradient in the real inner product. This also makes
            # mixed second derivatives use the same bounded Fourier blocks.
            image, probe = (gradient, data) if ctx.transpose else (data, gradient)
            columns = []
            for r in pixels.unbind(1):
                moment = _DirectFourier.apply(image * r, trajectory, pixels, ctx.workspace_bytes, False)
                product = (probe.conj() * moment).imag.reshape(-1, trajectory.shape[0])
                columns.append(math.tau * product.sum(0))
            coordinates = torch.stack(columns, dim=1)
        return result, coordinates, None, None, None

    @staticmethod
    def jvp(ctx, direction, displacement, _pixels, _workspace_bytes, _transpose):
        trajectory, pixels, data = ctx.saved_tensors

        def transform(value):
            return _DirectFourier.apply(value, trajectory, pixels, ctx.workspace_bytes, ctx.transpose)

        result = transform(direction) if direction is not None else None
        if displacement is not None:
            for r, delta in zip(pixels.unbind(1), displacement.unbind(1)):
                if ctx.transpose:
                    change = (1j * math.tau) * r * transform(data * delta)
                else:
                    change = (-1j * math.tau) * delta * transform(data * r)
                result = change if result is None else result + change
        return result

    @staticmethod
    def vmap(info, in_dims, data, trajectory, pixels, workspace_bytes, transpose):
        mapped, *calibration_dims = in_dims
        if any(dim is not None for dim in calibration_dims):
            raise ValueError("Non-Cartesian MRI calibration is fixed across mapped inputs.")
        if mapped is None:
            return _DirectFourier.apply(data, trajectory, pixels, workspace_bytes, transpose), None
        result = _DirectFourier.apply(data.movedim(mapped, 0), trajectory, pixels, workspace_bytes, transpose)
        return result, 0


def _inner(left, right):
    return (left.conj() * right).real.sum(-1, keepdim=True)


def _safe_quotient(numerator, denominator, valid):
    return torch.where(valid, numerator / torch.where(valid, denominator, 1), 0)


def _cg_block(normal, threshold, estimate, residual, direction, energy, iterations):
    for _ in range(iterations):
        next_direction = normal(direction)
        curvature = _inner(direction, next_direction)
        active = (energy > threshold) & (curvature > 0)
        step = _safe_quotient(energy, curvature, active)
        estimate = estimate + step * direction
        residual = residual - step * next_direction
        next_energy = _inner(residual, residual)
        continuing = active & (next_energy > threshold)
        coefficient = _safe_quotient(next_energy, energy, continuing)
        direction = torch.where(continuing, residual + coefficient * direction, 0)
        energy = next_energy
    return estimate, residual, direction, energy


def _conjugate_gradient(normal, rhs, iterations, tolerance, checkpoint_interval=None):
    energy = _inner(rhs, rhs)
    threshold = energy * min(tolerance, 1)**2
    state = torch.zeros_like(rhs), rhs, rhs, energy
    if checkpoint_interval is None or not rhs.requires_grad or not torch.is_grad_enabled():
        return _cg_block(normal, threshold, *state, iterations)[0]

    from torch.utils.checkpoint import checkpoint

    for start in range(0, iterations, checkpoint_interval):
        count = min(checkpoint_interval, iterations - start)
        state = checkpoint(
            _cg_block, normal, threshold, *state, count,
            use_reentrant=False, preserve_rng_state=False,
        )
    return state[0]


class NonCartesianMRI(TensorLinearSystem):
    """2D MRI with explicit (ky,kx) trajectories in cycles per pixel.

    A trajectory is a fixed (N,2) array. Centered image coordinates follow
    CartesianMRI's convention, with origin at (H // 2, W // 2).
    Layouts HW and BCHW map to N and BCN, or KN and BCKN with coil maps.
    Set backend="nufft" to use Kaiser–Bessel gridding with a matched adjoint.
    """

    supports_cuda_graph = True
    is_complex = True
    calibration_buffers = ("_trajectory", "_coil_components")

    @torch.inference_mode(False)
    def __init__(
        self,
        image_shape: tuple[int, int],
        trajectory: TensorType,
        *,
        layout: Literal["BCHW", "HW"] = "BCHW",
        coil_sensitivities: TensorType | None = None,
        backend: Literal["direct", "nufft"] = "direct",
        workspace_bytes: int = 16 * 1024**2,
        coil_batch_size: int | None = None,
        execution: ExecutionConfig | None = None,
    ) -> None:
        super().__init__()
        self._image_shape = image_grid_shape(image_shape)
        if not isinstance(layout, str) or layout not in ("BCHW", "HW"):
            raise ValueError("NonCartesianMRI layout must be 'BCHW' or 'HW'.")
        if not isinstance(backend, str) or backend not in ("direct", "nufft"):
            raise ValueError("NonCartesianMRI backend must be 'direct' or 'nufft'.")
        if isinstance(workspace_bytes, bool) or not isinstance(workspace_bytes, Integral) or workspace_bytes < 32:
            raise ValueError("workspace_bytes must be an integer of at least 32 bytes.")
        if coil_batch_size is not None and (
            isinstance(coil_batch_size, bool) or not isinstance(coil_batch_size, Integral) or coil_batch_size < 1
        ):
            raise ValueError("coil_batch_size must be a positive integer or None.")
        execution = ExecutionConfig() if execution is None else execution
        if not isinstance(execution, ExecutionConfig):
            raise TypeError("execution must be an ExecutionConfig.")
        points = as_tensor(trajectory).detach()
        if (
            points.layout != torch.strided or points.is_nested or not points.is_floating_point()
            or points.ndim != 2 or points.shape[1] != 2 or not points.shape[0]
        ):
            raise ValueError("trajectory must be a dense, real floating-point array with shape (N, 2).")
        dtype = torch.float64 if points.dtype == torch.float64 else torch.float32
        device = execution.resolve_device()
        points = points.to(device=device, dtype=dtype, copy=True).resolve_neg().contiguous()
        if not torch.isfinite(points).all().item():
            raise ValueError("trajectory must contain only finite coordinates.")

        self._layout = layout
        self._execution = execution
        self._backend = backend
        self._workspace_bytes = int(workspace_bytes)
        self._coil_batch_size = None if coil_batch_size is None else int(coil_batch_size)
        self._cached_gridding = None
        height, width = self.image_shape
        pixels = torch.cartesian_prod(
            torch.arange(height, device=device) - height // 2,
            torch.arange(width, device=device) - width // 2,
        ) if backend == "direct" else None
        self.register_buffer("_pixels", pixels, persistent=False)
        self.register_buffer("_trajectory", points)
        self.register_buffer("_coil_components", coil_components(coil_sensitivities, self.image_shape, device))

    @torch.inference_mode(False)
    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        self._cached_gridding = None
        return self

    def __getstate__(self):
        state = super().__getstate__()
        state["_cached_gridding"] = None
        return state

    @torch.inference_mode(False)
    def _gridding_plan(self):
        trajectory = self._trajectory
        # A normal module buffer tracks in-place state-dict loading and edits.
        version = -1 if trajectory.is_inference() else trajectory._version
        cached = self._cached_gridding
        stream = torch.cuda.current_stream(trajectory.device) if trajectory.is_cuda else None
        if cached is None or cached.trajectory is not trajectory or cached.version != version:
            plan = make_grid_plan(self.image_shape, trajectory)
            ready = stream.record_event() if stream is not None else None
            cached = _CachedGridding(trajectory, version, plan, stream, ready)
            self._cached_gridding = cached
        if stream is not None and stream != cached.stream:
            stream.wait_event(cached.ready)
            for tensor in cached.plan:
                if tensor is not None:
                    tensor.record_stream(stream)
        return cached.plan

    @property
    def device(self) -> torch.device:
        return self._trajectory.device

    @property
    def execution(self) -> ExecutionConfig:
        return replace(self._execution, device=self.device)

    @property
    def image_shape(self) -> tuple[int, int]:
        return self._image_shape

    @property
    def trajectory(self) -> torch.Tensor:
        """Calibrated coordinates in acquisition order (N,2)."""
        return self._trajectory

    @property
    def layout(self) -> str:
        return self._layout

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def measurement_layout(self) -> str:
        return self.layout[:-2] + ("N" if self._coil_components is None else "KN")

    @property
    def measurement_shape(self) -> tuple[int, ...]:
        samples = self._trajectory.shape[0]
        return (samples,) if self._coil_components is None else (self._coil_components.shape[0], samples)

    @property
    def coil_sensitivities(self) -> torch.Tensor | None:
        return complex_coils(self._coil_components)

    def compute_dtype(self, input_dtype: torch.dtype) -> torch.dtype:
        if self._trajectory.dtype == torch.float64 or (
            self._coil_components is not None and self._coil_components.dtype == torch.float64
        ):
            return torch.complex128
        return super().compute_dtype(input_dtype)

    def _input_tensor(self, value, measurements):
        data = as_tensor(value)
        name = "Measurements" if measurements else "Image"
        layout = self.measurement_layout if measurements else self.layout
        shape = self.measurement_shape if measurements else self.image_shape
        if data.layout != torch.strided or data.is_nested or data.is_quantized:
            raise TypeError(f"{name} must be a dense, unquantized array.")
        validate_layout(data, layout, shape, name)
        return data

    def _prepare(self, value, *, measurements=False, prior_dtype=None):
        data = self._input_tensor(value, measurements)
        output_device = data.device if isinstance(value, torch.Tensor) else self.device
        dtype = torch.complex128 if prior_dtype in (torch.float64, torch.complex128) else self.compute_dtype(data.dtype)
        data = prepare_tensor(data, self._execution, device=self.device, dtype=dtype)
        return data, output_device, *self._encoding_parameters(data)

    def _encoding_parameters(self, data, indices=None):
        maps = self.coil_sensitivities
        maps = maps.to(dtype=data.dtype).flatten(-2) if maps is not None else None
        if self.backend == "nufft":
            return maps, None, None
        # Integer pixel coordinates make frequencies periodic at one cycle per
        # pixel. Reduce the phase argument while retaining acquired coordinates.
        trajectory = self._trajectory if indices is None else self._trajectory.index_select(0, indices)
        trajectory = trajectory.to(dtype=data.real.dtype).fmod(1)
        pixels = self._pixels.to(dtype=data.real.dtype)
        return maps, trajectory, pixels

    def _encode_group(self, data, maps, trajectory, pixels, transpose, gridding):
        if maps is not None and not transpose:
            data = data.unsqueeze(-2) * maps
        if self.backend == "nufft":
            transformed = GriddedFourier.apply(data, *gridding, self._workspace_bytes, transpose)
        else:
            transformed = _DirectFourier.apply(data, trajectory, pixels, self._workspace_bytes, transpose)
        if maps is not None and transpose:
            return (transformed * maps.conj()).sum(-2)
        return transformed

    def _coil_groups(self, maps):
        if maps is None or self._coil_batch_size is None or len(maps) <= self._coil_batch_size:
            return (maps,)
        return maps.split(self._coil_batch_size, dim=0)

    def _encode(self, data, maps, trajectory, pixels, transpose, *, gridding=None):
        if gridding is None and self.backend == "nufft":
            gridding = self._gridding_plan()
        groups = self._coil_groups(maps)
        if len(groups) == 1:
            return self._encode_group(data, maps, trajectory, pixels, transpose, gridding)
        if transpose:
            values = data.split([len(group) for group in groups], dim=-2)
            return sum(
                self._encode_group(part, group, trajectory, pixels, True, gridding)
                for part, group in zip(values, groups)
            )
        return torch.cat([
            self._encode_group(data, group, trajectory, pixels, False, gridding) for group in groups
        ], dim=-2)

    def simulate(self, image: TensorType) -> TensorType:
        """Encode the image at the configured nonuniform sample coordinates."""
        data, device, maps, trajectory, pixels = self._prepare(image)
        result = self._encode(data.flatten(-2), maps, trajectory, pixels, False)
        return restore_tensor(result, self._execution, device=device)

    def adjoint(self, measurements: TensorType) -> TensorType:
        """Apply the matched complex-Hermitian adjoint."""
        data, device, maps, trajectory, pixels = self._prepare(measurements, measurements=True)
        result = self._encode(data, maps, trajectory, pixels, True).unflatten(-1, self.image_shape)
        return restore_tensor(result, self._execution, device=device)

    partition_axes = ("N",)

    def _apply_selection(self, data, axis, indices, *, transpose):
        if axis != "N" or type(self) is not NonCartesianMRI:
            return None
        maps, trajectory, pixels = self._encoding_parameters(data, indices)
        gridding = None
        if self.backend == "nufft":
            plan = self._gridding_plan()
            gridding = _GridPlan(
                plan.indices.index_select(0, indices), plan.weights.index_select(0, indices), plan.deapodization,
            )
        source = data if transpose else data.flatten(-2)
        result = self._encode(source, maps, trajectory, pixels, transpose, gridding=gridding)
        return result.unflatten(-1, self.image_shape) if transpose else result

    def reconstruct(
        self,
        measurements: TensorType,
        *,
        iterations: int = 12,
        regularization: float = 0,
        tolerance: float = 1e-6,
        sample_weights: TensorType | None = None,
        prior_image: TensorType | None = None,
        checkpoint_interval: int | None = None,
    ) -> TensorType:
        """Solve weighted Tikhonov least squares by conjugate gradients.

        Regularization penalizes squared distance to prior_image, or to zero
        if omitted. A positive checkpoint_interval recomputes blocks of that
        many iterations during eager PyTorch backward.
        """
        if isinstance(iterations, bool) or not isinstance(iterations, Integral) or iterations < 1:
            raise ValueError("iterations must be a positive integer.")
        if checkpoint_interval is not None and (
            isinstance(checkpoint_interval, bool) or not isinstance(checkpoint_interval, Integral)
            or checkpoint_interval < 1
        ):
            raise ValueError("checkpoint_interval must be a positive integer or None.")
        for name, value in (("regularization", regularization), ("tolerance", tolerance)):
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative.")
        prior = self._input_tensor(prior_image, False) if prior_image is not None else None
        data, device, maps, trajectory, pixels = self._prepare(
            measurements, measurements=True, prior_dtype=prior.dtype if prior is not None else None,
        )
        if prior is not None and prior.shape[:-2] != data.shape[:-len(self.measurement_shape)]:
            raise ValueError("prior_image must have the same batch and channel dimensions as measurements.")
        weights = 1.0 if sample_weights is None else self._sample_weights(sample_weights, data.real.dtype)
        gridding = self._gridding_plan() if self.backend == "nufft" else None
        groups = self._coil_groups(maps)

        def encode(value, transpose):
            return self._encode(value, maps, trajectory, pixels, transpose, gridding=gridding)

        def normal(value):
            result = float(regularization) * value
            for group in groups:
                predicted = self._encode_group(value, group, trajectory, pixels, False, gridding)
                result = result + self._encode_group(weights * predicted, group, trajectory, pixels, True, gridding)
            return result

        rhs = encode(weights * data, True)
        if prior is not None:
            prior = prepare_tensor(prior, self._execution, device=self.device, dtype=data.dtype)
            rhs = rhs + float(regularization) * prior.flatten(-2)
        estimate = _conjugate_gradient(normal, rhs, iterations, float(tolerance), checkpoint_interval)
        estimate = estimate.unflatten(-1, self.image_shape)
        return restore_tensor(estimate, self._execution, device=device)

    def _sample_weights(self, weights: TensorType, dtype: torch.dtype) -> torch.Tensor:
        weights = as_tensor(weights)
        if (
            weights.layout != torch.strided or weights.is_nested or weights.is_quantized or weights.is_complex()
            or weights.shape != (self._trajectory.shape[0],)
        ):
            raise ValueError("sample_weights must be a dense, real array of shape (N,).")
        weights = weights.detach().to(device=self.device, dtype=dtype)
        if not (torch.isfinite(weights) & (weights >= 0)).all().item():
            raise ValueError("sample_weights must be finite and nonnegative.")
        return weights
