"""Calibrated, differentiable Fourier reconstruction of real OCT fringes."""

from __future__ import annotations

import math
from dataclasses import replace
from numbers import Integral
from typing import Literal, Sequence

import numpy as np
import torch

from ..core import ExecutionConfig, TensorType
from ..core._linear import MatchedLinearTransform
from ..core.tensors import prepare_tensor, restore_tensor
from . import _fft_cuda
from .geometry import OCTCalibration, _spectral_vector
from .spectral_domain import _dense_tensor


class _FFTPlan:
    def __init__(self, calibration, window, fft_size, rows_per_chunk, device):
        physical = np.asarray(calibration.wavenumbers, dtype=np.float64)
        self.reversed = physical[0] > physical[-1]
        indices = np.arange(physical.size, dtype=np.int64)
        if self.reversed:
            indices = indices[::-1]
        increasing = physical[indices]
        interval = (increasing[-1] - increasing[0]) / (increasing.size - 1)
        if interval <= 0:
            raise ValueError("The uniform wavenumber interval must be representable.")
        uniform = np.linspace(increasing[0], increasing[-1], increasing.size)
        self.n_spectral = int(increasing.size)
        self.fft_size = fft_size
        self.n_depths = (fft_size + 1) // 2
        self.rows_per_chunk = rows_per_chunk
        depth_spacing = math.pi / calibration.refractive_index / fft_size / interval
        bins = np.arange(self.n_depths, dtype=np.float64)
        depth = depth_spacing * bins
        if not np.isfinite(depth).all() or depth_spacing <= 0:
            raise ValueError("Calibrated FFT depths must be representable.")
        # 2 n k_min z_j = 2π j (k_min / Δk) / N.
        carrier_cycles = (increasing[0] / interval / fft_size) % 1
        carrier = np.exp(-1j * math.tau * carrier_cycles * bins)
        self.depths = torch.as_tensor(depth, device=device)
        self.same_grid = np.array_equal(increasing, uniform)

        left = np.searchsorted(increasing, uniform, side="right").clip(1, increasing.size - 1) - 1
        fraction = (uniform - increasing[left]) / (increasing[left + 1] - increasing[left])
        lower, upper = indices[left], indices[left + 1]
        self.lower = torch.as_tensor(lower, device=device)
        self.upper = torch.as_tensor(upper, device=device)
        phase = calibration.dispersion_phase_rad
        weights = np.asarray(window) / max(window)
        weights = weights / weights.sum()
        if phase is not None:
            phase = np.asarray(phase)[indices]
            phase = (1 - fraction) * phase[left] + fraction * phase[left + 1]
            if np.any(phase):
                weights = weights * np.exp(-1j * phase)
        self.factors = tuple(self._precision(fraction, weights, carrier, dtype, device) for dtype in (
            torch.float32, torch.float64,
        ))
        background = np.asarray(calibration.background)
        self.backgrounds = tuple(
            torch.as_tensor(background, dtype=factors[0].dtype, device=device) for factors in self.factors
        )
        self.cuda_regridding = None
        if device.type == "cuda" and max(2 * self.n_spectral, fft_size) < 2**31 and _fft_cuda.available(device):
            self.cuda_regridding = _fft_cuda.CUDARegridding(lower, upper, fraction, device)
            zeros = np.zeros_like(background)
            self.zero_backgrounds = tuple(
                torch.as_tensor(zeros, dtype=factors[0].dtype, device=device) for factors in self.factors
            )

    @staticmethod
    def _precision(fraction, weight, carrier, dtype, device):
        complex_dtype = torch.complex128 if dtype == torch.float64 else torch.complex64
        return (
            torch.as_tensor(fraction, dtype=dtype, device=device),
            torch.as_tensor(weight, dtype=complex_dtype if np.iscomplexobj(weight) else dtype, device=device),
            torch.as_tensor(carrier, dtype=complex_dtype, device=device),
        )

    def _reorder(self, values):
        return values.flip(-1) if self.reversed else values

    def evaluate(self, data, transpose, *, subtract_background=False):
        size = self.n_spectral if transpose else self.n_depths
        precision = int(data.real.dtype == torch.float64)
        fraction, weight, carrier = self.factors[precision]
        background = self.backgrounds[precision] if subtract_background else None
        output = data.new_empty((*data.shape[:-1], size), dtype=fraction.dtype if transpose else carrier.dtype)
        if not data.numel():
            return output
        regridding = self.cuda_regridding
        if data.is_cuda:
            stream = torch.cuda.current_stream(data.device)
            for tensor in (fraction, weight, carrier, self.lower, self.upper):
                tensor.record_stream(stream)
            if background is not None:
                background.record_stream(stream)
        rows = data.reshape(-1, data.shape[-1])
        destination = output.reshape(-1, size)
        with torch.autocast(device_type=data.device.type, enabled=False):
            if transpose:
                for source, target in zip(rows.split(self.rows_per_chunk), destination.split(self.rows_per_chunk)):
                    self._transpose_chunk(source, target, fraction, weight, carrier.conj())
            else:
                if regridding is not None and background is None:
                    background = self.zero_backgrounds[precision]
                for source, target in zip(rows.split(self.rows_per_chunk), destination.split(self.rows_per_chunk)):
                    self._forward_chunk(source, target, background, fraction, weight, carrier)
        return output

    def _forward_chunk(self, raw, output, background, fraction, weight, carrier):
        if self.cuda_regridding is not None:
            prepared = self.cuda_regridding.prepare(raw, background, fraction, weight)
        else:
            prepared = self._prepare_torch(raw, background, fraction, weight)
        transform = torch.fft.fft if weight.is_complex() else torch.fft.rfft
        spectrum = transform(prepared, n=self.fft_size)
        torch.mul(spectrum[..., :self.n_depths], carrier, out=output)

    def _transpose_chunk(self, depth, output, fraction, weight, conjugate_carrier):
        spectrum = depth * conjugate_carrier
        phased = torch.fft.ifft(spectrum, n=self.fft_size, norm="forward")
        if self.cuda_regridding is not None:
            self.cuda_regridding.transpose(phased, weight, output)
            return
        uniform = (phased[..., :self.n_spectral] * weight.conj()).real
        if self.same_grid:
            output.copy_(self._reorder(uniform))
        else:
            output.zero_()
            output.index_add_(-1, self.lower, uniform * (1 - fraction))
            output.index_add_(-1, self.upper, uniform * fraction)

    def _prepare_torch(self, raw, background, fraction, weight):
        if background is not None:
            raw = raw - background
        if self.same_grid:
            uniform = self._reorder(raw)
        else:
            low = raw.index_select(-1, self.lower)
            high = raw.index_select(-1, self.upper)
            uniform = torch.lerp(low, high, fraction)
        return uniform * weight


class _BackgroundCorrectedFFT(torch.autograd.Function):
    """Use the matched linear transform for derivatives of the affine FFT."""

    @staticmethod
    def forward(data, plan):
        return plan.evaluate(data, False, subtract_background=True)

    @staticmethod
    def setup_context(ctx, inputs, output):
        _, ctx.plan = inputs
        ctx.set_materialize_grads(False)

    @staticmethod
    def backward(ctx, gradient):
        if gradient is None:
            return None, None
        return MatchedLinearTransform.apply(gradient, ctx.plan, True), None

    @staticmethod
    def jvp(ctx, direction, _plan):
        return None if direction is None else MatchedLinearTransform.apply(direction, ctx.plan, False)

    @staticmethod
    def vmap(info, in_dims, data, plan):
        batch = in_dims[0]
        if batch is None:
            return _BackgroundCorrectedFFT.apply(data, plan), None
        return _BackgroundCorrectedFFT.apply(data.movedim(batch, 0), plan), 0


class OCTFFTReconstructor(torch.nn.Module):
    """Resample real detector fringes to linear k, correct phase, and FFT.

    Output depth bins include zero and exclude the even FFT Nyquist. The
    complex cross-term amplitude is referenced to k=0. Real interferograms
    use the nominal positive-depth branch.
    """

    @torch.inference_mode(False)
    def __init__(
        self,
        calibration: OCTCalibration,
        *,
        fft_size: int | None = None,
        window: Literal["boxcar", "hann"] | Sequence[float] = "hann",
        layout: Literal["Z", "XZ", "BXZ"] = "XZ",
        execution: ExecutionConfig | None = None,
        line_chunk_size: int = 2048,
    ):
        super().__init__()
        if not isinstance(calibration, OCTCalibration):
            raise TypeError("calibration must be an OCTCalibration.")
        if not isinstance(layout, str) or layout not in ("Z", "XZ", "BXZ"):
            raise ValueError("OCTFFTReconstructor layout must be 'Z', 'XZ', or 'BXZ'.")
        execution = ExecutionConfig() if execution is None else execution
        if not isinstance(execution, ExecutionConfig):
            raise TypeError("execution must be an ExecutionConfig.")
        count = len(calibration.wavenumbers)
        fft_size = count if fft_size is None else fft_size
        if isinstance(fft_size, bool) or not isinstance(fft_size, Integral) or fft_size < count:
            raise ValueError("fft_size must be an integer at least as large as the number of wavenumbers.")
        if isinstance(line_chunk_size, bool) or not isinstance(line_chunk_size, Integral) or line_chunk_size < 1:
            raise ValueError("line_chunk_size must be a positive integer.")
        if isinstance(window, str):
            if window not in ("boxcar", "hann"):
                raise ValueError("window must be 'boxcar', 'hann', or a sequence of weights on the uniform k grid.")
            window = np.hanning(count) if window == "hann" and count > 2 else np.ones(count)
        weights = _spectral_vector("window", window, count)
        if min(weights) < 0 or max(weights) == 0:
            raise ValueError("Window weights must be nonnegative with a positive sum.")
        self._calibration = calibration
        self._layout = layout
        self._execution = execution
        self._fft_size = int(fft_size)
        self._window = weights
        self._line_chunk_size = int(line_chunk_size)
        self.register_buffer("_placement", torch.empty(0, dtype=torch.bool, device=execution.resolve_device()), persistent=False)
        self._place_plan()

    def _place_plan(self):
        self._plan = _FFTPlan(self.calibration, self._window, self._fft_size, self._line_chunk_size, self.device)

    @torch.inference_mode(False)
    def _apply(self, fn, recurse=True):
        old_device = self.device
        super()._apply(fn, recurse=recurse)
        if self.device != old_device:
            self._place_plan()
        return self

    @property
    def calibration(self) -> OCTCalibration:
        return self._calibration

    @property
    def device(self) -> torch.device:
        return self._placement.device

    @property
    def layout(self) -> str:
        return self._layout

    @property
    def execution(self) -> ExecutionConfig:
        return replace(self._execution, device=self.device)

    @property
    def measurement_layout(self) -> str:
        return self.layout[:-1] + "K"

    @property
    def measurement_shape(self) -> tuple[int]:
        return (self._plan.n_spectral,)

    @property
    def image_shape(self) -> tuple[int]:
        return (self._plan.n_depths,)

    @property
    def depths_mm(self) -> torch.Tensor:
        """Strictly increasing physical depth coordinates on the compute device."""
        return self._plan.depths.clone()

    def reconstruct(self, intensity: TensorType) -> TensorType:
        """Convert raw intensity or a signed fringe to positive-depth complex OCT."""
        data = _dense_tensor(intensity, "Interferogram")
        if data.is_complex():
            raise TypeError("An interferogram must be real-valued.")
        if data.ndim != len(self.measurement_layout) or tuple(data.shape[-1:]) != self.measurement_shape:
            raise ValueError(f"Data in {self.measurement_layout} layout require trailing shape {self.measurement_shape}.")
        destination = data.device if isinstance(intensity, torch.Tensor) else self.device
        dtype = torch.float64 if data.dtype == torch.float64 else torch.float32
        data = prepare_tensor(data, self._execution, device=self.device, dtype=dtype)
        profile = _BackgroundCorrectedFFT.apply(data, self._plan)
        return restore_tensor(profile, self._execution, device=destination)

    def forward(self, intensity: TensorType) -> TensorType:
        return self.reconstruct(intensity)
