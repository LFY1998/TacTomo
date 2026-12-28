"""Filtering components used by analytical reconstructions (FBP/FDK)."""

from __future__ import annotations

import math
import warnings
from functools import lru_cache
from typing import Union

import torch
import torch.nn as nn

from tactomo.core import OutputFormat, TensorType
from tactomo.core.tensors import as_tensor

from ..config.reconstruction import DEFAULT_FDK_WORKSPACE_BYTES, validate_fdk_workspace
from ..geometry import FanBeamGeometry, ConeBeamGeometry
from ..kernels._operators import apply_linear
from ..types import FilterType


_TORCH_24 = torch.__version__.startswith("2.4.")


def _padded_detector_length(detectors: int) -> int:
    length = 1
    while length < 2 * detectors:
        length *= 2
    return length


def _filter_table(builder, parameters, dtype, device):
    """Reuse small, fixed detector tables only on the stream that created them."""
    if torch.compiler.is_compiling():
        return builder(*parameters, dtype, device)
    stream = None
    if device.type == "cuda":
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                return builder(*parameters, dtype, device)
            stream = torch.cuda.current_stream(device)
    return _cached_filter_table(builder, parameters, dtype, device, stream)


@lru_cache(maxsize=32)
@torch.inference_mode(False)
def _cached_filter_table(builder, parameters, dtype, device, stream):
    return builder(*parameters, dtype, device)


def _ramp_response(padded_size, det_spacing, filter_type, dtype, device):
    return _filter_table(_build_ramp_response, (padded_size, det_spacing, filter_type), dtype, device)


def _build_ramp_response(padded_size, det_spacing, filter_type, dtype, device):
    # The sampled Ram-Lak impulse response includes the detector spacing
    # from the discrete convolution rule. Center the negative-index taps
    # in the second half of the circular FFT buffer.
    index = torch.arange(padded_size, device=device)
    distance = torch.minimum(index, padded_size - index)
    tap = distance.clamp_min(1).to(dtype)
    impulse = torch.where(
        distance % 2 != 0,
        -1.0 / (math.pi**2 * det_spacing * tap.square()),
        0.0,
    )
    impulse = torch.where(distance == 0, 1.0 / (4.0 * det_spacing), impulse)
    response = torch.fft.rfft(impulse).real

    frequency = torch.linspace(0.0, 1.0, padded_size // 2 + 1, dtype=dtype, device=device)
    if filter_type == FilterType.SHEPP_LOGAN:
        response = response * torch.sinc(0.5 * frequency)
    elif filter_type == FilterType.COSINE:
        response = response * torch.cos(0.5 * math.pi * frequency)
    elif filter_type == FilterType.HAMMING:
        response = response * (0.54 + 0.46 * torch.cos(math.pi * frequency))
    elif filter_type == FilterType.HANN:
        response = response * (0.5 + 0.5 * torch.cos(math.pi * frequency))
    return response.contiguous()


def _filter_input(data):
    data = as_tensor(data)
    if data.is_complex():
        raise TypeError("Filtering expects a real NumPy array or PyTorch tensor.")
    return data if data.dtype == torch.float64 else data.float()


def _ramp_filter_rows(rows: torch.Tensor, response: torch.Tensor, padded_size: int) -> torch.Tensor:
    transformed = torch.fft.rfft(rows, n=padded_size, dim=-1)
    transformed.mul_(response)
    return torch.fft.irfft(transformed, n=padded_size, dim=-1)[..., :rows.shape[-1]]


_compiled_ramp_filter = torch.library.custom_op(
    "tactomo_ct::ramp_filter_rows",
    _ramp_filter_rows,
    mutates_args=(),
    schema="(Tensor rows, Tensor response, int padded_size) -> Tensor",
)


@_compiled_ramp_filter.register_fake
def _fake_ramp_filter_rows(rows, response, padded_size):
    return rows.new_empty((*rows.shape[:-1], padded_size))[..., :rows.shape[-1]]


def _save_ramp_filter_context(ctx, inputs, output):
    _, response, ctx.padded_size = inputs
    ctx.save_for_backward(response)


def _ramp_filter_backward(ctx, gradient):
    # Zero padding, real even convolution, and cropping form a symmetric map.
    return _compiled_ramp_filter(gradient, *ctx.saved_tensors, ctx.padded_size), None, None


_compiled_ramp_filter.register_autograd(_ramp_filter_backward, setup_context=_save_ramp_filter_context)


class ParallelBeamFilter(nn.Module):
    """Apply an optionally windowed ramp filter along detector rows."""

    def __init__(
        self, filter_type: FilterType = FilterType.RAMP, backend: OutputFormat = "torch"
    ):
        super().__init__()
        self.filter_type = filter_type
        self.backend = backend

    def _filter_rows(self, rows: torch.Tensor, det_spacing: float) -> torch.Tensor:
        detectors = rows.shape[-1]
        if detectors == 0:
            raise ValueError("Detector rows must contain at least one sample.")
        if not 0 < det_spacing < math.inf:
            raise ValueError("Detector spacing must be positive and finite.")
        if rows.numel() == 0:
            return rows

        padded_size = _padded_detector_length(detectors)
        response = _ramp_response(padded_size, float(det_spacing), self.filter_type, rows.dtype, rows.device)
        if _TORCH_24 and torch.compiler.is_compiling():
            # PyTorch 2.4 cannot trace an FFT across symbolic batch dimensions.
            return _compiled_ramp_filter(rows, response, padded_size)
        return _ramp_filter_rows(rows, response, padded_size)

    def forward(
        self, sinogram: TensorType, det_spacing: float, return_torch: bool = False
    ) -> TensorType:
        """Filter planar projections in (B, C, A, U) order."""
        sino = _filter_input(sinogram)
        if sino.ndim != 4:
            raise ValueError(f"Expected planar projections in (B, C, A, U) order, got {tuple(sino.shape)}.")
        result = self._filter_rows(sino, det_spacing)
        return result if return_torch or self.backend != "numpy" else result.detach().cpu().numpy()


@torch.compiler.assume_constant_result
def _warn_incomplete_parker_scan() -> None:
    warnings.warn(
        "Acquired angular range is too short for Parker redundancy weighting.",
        UserWarning,
        stacklevel=3,
    )


class RedundancyWeighter:
    """Parker weights for circular flat-detector fan and cone acquisition."""

    @staticmethod
    def compute_weights(
        sinogram: torch.Tensor, geometry: Union[FanBeamGeometry, ConeBeamGeometry],
        *, view_start: int | None = None,
    ) -> torch.Tensor:
        """Return a weight broadcastable to (B, C, A, U) or (B, C, A, U, V)."""
        if not isinstance(sinogram, torch.Tensor):
            raise TypeError("Redundancy weighting expects a PyTorch tensor.")
        if isinstance(geometry, FanBeamGeometry):
            detector_shape = (geometry.n_detectors,)
        elif isinstance(geometry, ConeBeamGeometry):
            detector_shape = tuple(geometry.detector_size)
        else:
            raise TypeError("Redundancy weighting needs fan- or cone-beam geometry.")

        count = geometry.n_angles
        view_count = count if view_start is None else sinogram.shape[2]
        view_start = 0 if view_start is None else view_start
        if not 0 <= view_start <= view_start + view_count <= count:
            raise ValueError("Redundancy weights must use a view interval within the acquisition.")
        if sinogram.shape[2:] != (view_count, *detector_shape):
            raise ValueError(
                f"Expected projection shape (B, C, {view_count}, {detector_shape}), "
                f"got {tuple(sinogram.shape)}."
            )
        return _parker_weights(geometry, sinogram.dtype, sinogram.device, view_start, view_count)


def _parker_weights(geometry, dtype, device, view_start, view_count):
    geometry._require_parametric()
    cone = isinstance(geometry, ConeBeamGeometry)
    if cone:
        detectors = geometry.detector_size[0]
        center, spacing, offset = (
            geometry.detector_center[0], geometry.detector_spacing[0], geometry.detector_offset[0]
        )
    else:
        detectors = geometry.n_detectors
        center, spacing, offset = (
            geometry.detector_center, geometry.detector_spacing, geometry.detector_offset
        )
    scan = geometry.scan_range
    if geometry.scan_mode == "full":
        return torch.full((), 0.5, device=device, dtype=dtype)
    if scan < geometry.min_short_scan_angle - 1e-4:
        _warn_incomplete_parker_scan()
        return torch.ones((), device=device, dtype=dtype)

    compute_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    direction = 1.0 if geometry.angle_range[1] > geometry.angle_range[0] else -1.0
    source_to_detector = geometry.source_distance + geometry.detector_distance
    u = (torch.arange(detectors, device=device, dtype=compute_dtype) - center) * spacing + offset
    gamma = direction * torch.atan(u / source_to_detector)
    count = geometry.n_angles
    intervals = count - 1 if geometry.includes_endpoint and count > 1 else count
    beta = torch.arange(
        view_start, view_start + view_count, device=device, dtype=compute_dtype
    )[:, None] * (scan / intervals)

    # The conjugate of (beta, gamma) lies at (beta + pi + 2 gamma, -gamma).
    # The two sine-squared tapers assign conjugate rays complementary weights.
    leading = (scan - math.pi - 2 * gamma).clamp_min(1e-6)
    trailing = (scan - math.pi + 2 * gamma).clamp_min(1e-6)
    rise = torch.sin((0.5 * math.pi) * (beta / leading).clamp(0.0, 1.0)).square()
    fall = torch.sin((0.5 * math.pi) * ((scan - beta) / trailing).clamp(0.0, 1.0)).square()
    weight = (rise * fall).to(dtype).view(1, 1, view_count, detectors)
    return weight.unsqueeze(-1) if cone else weight


def _fan_cosine(detectors, center, spacing, offset, source_to_detector, full, dtype, device):
    u = (torch.arange(detectors, device=device, dtype=dtype) - center) * spacing + offset
    cosine = torch.rsqrt(1.0 + (u / source_to_detector).square())
    return 0.5 * cosine if full else cosine


class FanBeamFilter(ParallelBeamFilter):
    """Cosine weighting, circular-scan redundancy weighting, and a ramp filter."""

    def forward(
        self, sinogram: TensorType, geometry: FanBeamGeometry, return_torch: bool = False
    ) -> TensorType:
        sino = _filter_input(sinogram)
        if sino.ndim != 4:
            raise ValueError(f"Expected fan-beam projections in (B, C, A, U) order, got {tuple(sino.shape)}.")

        if not isinstance(geometry, FanBeamGeometry):
            raise TypeError("Fan-beam filtering requires FanBeamGeometry.")
        geometry._require_parametric()
        if sino.shape[2:] != (geometry.n_angles, geometry.n_detectors):
            raise ValueError("Fan-beam projection shape must match the view and detector counts.")
        spacing = geometry.detector_spacing
        full = geometry.scan_mode == "full"
        parameters = (
            geometry.n_detectors, geometry.detector_center, spacing, geometry.detector_offset,
            geometry.source_distance + geometry.detector_distance, full,
        )
        weights = _filter_table(_fan_cosine, parameters, sino.dtype, sino.device)
        if not full:
            # Parker weights depend on the view. Do not retain a full sinogram.
            weights = RedundancyWeighter.compute_weights(sino, geometry) * weights
        result = self._filter_rows(sino * weights, spacing)
        return result if return_torch or self.backend != "numpy" else result.detach().cpu().numpy()


def _filter_fdk_block(projections, cosine, redundancy, ramp, transpose):
    """Apply the filter or its transpose to a contiguous range of views and V rows."""
    rows = projections.transpose(-1, -2)
    weights = redundancy.transpose(-1, -2) if redundancy.ndim else redundancy
    if not transpose:
        rows = rows * cosine
        rows.mul_(weights)
    padded_size = (ramp.numel() - 1) * 2
    spectrum = torch.fft.rfft(rows, n=padded_size)
    spectrum.mul_(ramp)
    filtered = torch.fft.irfft(spectrum, n=padded_size)[..., :rows.shape[-1]]
    if transpose:
        filtered.mul_(cosine).mul_(weights)
    return filtered.transpose(-1, -2)


def _fdk_cosine(nu, nv, du, dv, cu, cv, ou, ov, sdd, dtype, device):
    u = (torch.arange(nu, device=device, dtype=dtype) - cu) * du + ou
    v = (torch.arange(nv, device=device, dtype=dtype) - cv) * dv + ov
    return torch.rsqrt(1 + (v[:, None] / sdd).square() + (u / sdd).square())


def _fdk_parameters(geometry, filter_type, dtype, device):
    nu, nv = geometry.detector_size
    du, dv = geometry.detector_spacing
    cu, cv = geometry.detector_center
    ou, ov = geometry.detector_offset
    sdd = geometry.source_distance + geometry.detector_distance
    params = (nu, nv, du, dv, cu, cv, ou, ov, sdd)
    # Limit retained detector maps to 128 KiB per entry in the stream-local cache.
    if device.type == "cuda" and dtype == torch.float32 and nu * nv <= 32768:
        cosine = _filter_table(_fdk_cosine, params, dtype, device)
    else:
        cosine = _fdk_cosine(*params, dtype, device)
    padded_size = _padded_detector_length(nu)
    ramp = _ramp_response(padded_size, du, filter_type, dtype, device)
    return cosine, ramp


def _validate_fdk_scan(geometry):
    geometry._require_circular()
    if geometry.n_angles < 2:
        raise ValueError("FDK requires at least two views")
    if geometry.scan_mode == "insufficient":
        raise ValueError(
            f"FDK requires at least {math.degrees(geometry.min_short_scan_angle):.2f} degrees "
            f"for this detector, but the scan spans {math.degrees(geometry.scan_range):.2f} degrees"
        )


@torch.library.custom_op(
    "tactomo_ct::fdk_filter",
    mutates_args=(),
    schema=(
        "(Tensor projections, Tensor cosine, Tensor redundancy, Tensor ramp, int workspace_bytes, "
        "float memory_margin, bool clear_cache, bool verbose, bool transpose) -> Tensor"
    ),
)
def _fdk_filter(
    projections: torch.Tensor,
    cosine: torch.Tensor,
    redundancy: torch.Tensor,
    ramp: torch.Tensor,
    workspace_bytes: int,
    memory_margin: float,
    clear_cache: bool,
    verbose: bool,
    transpose: bool,
) -> torch.Tensor:
    """Filter cone projections with a workspace budget evaluated at runtime."""
    result = torch.empty_like(projections, memory_format=torch.contiguous_format)
    if not projections.numel():
        return result
    if projections.is_cuda and not clear_cache:
        from ..kernels._fdk_fft import try_filter

        if try_filter(projections, result, cosine, redundancy, ramp, transpose, workspace_bytes, _filter_table):
            if verbose and not transpose:
                print("FDK filter uses a fused shared-memory FFT per detector row")
            return result
    batch, channels, views, _, nv = projections.shape
    padded_size = (ramp.numel() - 1) * 2
    # Reserve space for real rows, padded FFT inputs, complex spectra, and FFT scratch.
    workspace_per_view = batch * channels * nv * padded_size * projections.element_size() * 6
    workspace_budget = workspace_bytes
    if projections.is_cuda:
        free_memory, _ = torch.cuda.mem_get_info(projections.device)
        workspace_budget = min(workspace_budget, int(free_memory * (1 - memory_margin)))
    chunk = min(views, max(1, workspace_budget // workspace_per_view))
    if verbose and not transpose:
        print(f"FDK filter processes {chunk} of {views} views at a time")

    for start in range(0, views, chunk):
        view_slice = slice(start, start + chunk)
        weights = redundancy if redundancy.ndim == 0 else redundancy[..., view_slice, :, :]
        result[..., view_slice, :, :] = _filter_fdk_block(
            projections[..., view_slice, :, :], cosine, weights, ramp, transpose
        )
        if clear_cache:
            with torch.cuda.device(projections.device):
                torch.cuda.empty_cache()
    return result


@_fdk_filter.register_fake
def _fdk_filter_fake(projections, cosine, redundancy, ramp, workspace_bytes, memory_margin, clear_cache, verbose, transpose):
    return torch.empty_like(projections, memory_format=torch.contiguous_format)


def _save_fdk_filter_context(ctx, inputs, output):
    _, cosine, redundancy, ramp, workspace_bytes, memory_margin, clear_cache, _, transpose = inputs
    ctx.save_for_backward(cosine, redundancy, ramp)
    ctx.workspace_bytes = workspace_bytes
    ctx.memory_margin = memory_margin
    ctx.transpose = transpose
    ctx.clear_cache = clear_cache


def _fdk_filter_backward(ctx, gradient):
    result = _fdk_filter(
        gradient, *ctx.saved_tensors, ctx.workspace_bytes, ctx.memory_margin, ctx.clear_cache, False, not ctx.transpose
    )
    return result, None, None, None, None, None, None, None, None


_fdk_filter.register_autograd(_fdk_filter_backward, setup_context=_save_fdk_filter_context)


class FDKFilter(nn.Module):
    """Apply cone weights and filter physical frequency along U in BCAUV layout."""

    def __init__(
        self,
        filter_type: FilterType = FilterType.RAMP,
        backend: OutputFormat = "torch",
        memory_margin: float = 0.5,
        aggressive_cuda_cache_clear: bool = False,
        verbose: bool = False,
        *,
        workspace_bytes: int = DEFAULT_FDK_WORKSPACE_BYTES,
    ):
        super().__init__()
        if not 0 <= memory_margin < 1:
            raise ValueError("memory_margin must be in [0, 1)")
        self.filter_type = filter_type
        self.backend = backend
        self.memory_margin = float(memory_margin)
        self.workspace_bytes = validate_fdk_workspace(workspace_bytes)
        self.aggressive_cuda_cache_clear = aggressive_cuda_cache_clear
        self.verbose = verbose

    def forward(
        self,
        projection: TensorType,
        geometry: ConeBeamGeometry,
        return_torch: bool = False,
    ) -> TensorType:
        _validate_fdk_scan(geometry)

        proj = _filter_input(projection)
        if proj.ndim != 5:
            raise ValueError("FDKFilter requires BCAUV layout (batch, channel, angle, U, V).")
        if proj.shape[-3:] != (geometry.n_angles, *geometry.detector_size):
            raise ValueError("FDK projection dimensions do not match the geometry")
        if proj.numel() == 0:
            result = proj.clone()
        else:
            cosine, ramp = _fdk_parameters(geometry, self.filter_type, proj.dtype, proj.device)
            redundancy = RedundancyWeighter.compute_weights(proj, geometry)
            result = apply_linear(
                _fdk_filter, proj,
                (
                    self.workspace_bytes, self.memory_margin,
                    proj.is_cuda and self.aggressive_cuda_cache_clear, self.verbose,
                ),
                False, cosine, redundancy, ramp,
            )

        return result.detach().cpu().numpy() if self.backend == "numpy" and not return_torch else result
