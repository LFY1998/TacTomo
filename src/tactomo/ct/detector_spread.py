"""Linear detector-plane spread of the readout signal."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import nn
from torch.nn import functional as F

from tactomo.core import TensorType
from tactomo.core._linear import MatchedLinearTransform

from .scatter_footprint import _footprint_blur, _normalized_footprint, _prepare_footprint


_DIRECT_TAP_LIMIT = 225


@dataclass(frozen=True, init=False)
class DetectorSpread:
    """Measured cell masses for a centered detector point-spread function.

    Weights have odd shape ``(U,)`` for planar CT or ``(U, V)`` for cone
    CT. Increasing indices from the midpoint send signal toward positive
    detector offsets. Construction normalizes a copy to unit mass. A scalar
    ``pitch_mm`` sets equal spacing along all axes. Changes in detector pitch
    use cell overlap with a piecewise-constant density in each source cell.
    Signal that spreads beyond the detector panel is lost.
    """

    pitch_mm: float | tuple[float, float]
    _masses: tuple[float, ...] = field(repr=False)
    _shape: tuple[int, ...] = field(repr=False)
    _dtype: torch.dtype = field(repr=False)

    def __init__(self, weights: TensorType, pitch_mm: float | tuple[float, float]):
        masses, pitch = _normalized_footprint(weights, pitch_mm, name="Detector spread")
        object.__setattr__(self, "pitch_mm", pitch)
        object.__setattr__(self, "_masses", tuple(masses.flatten().tolist()))
        object.__setattr__(self, "_shape", tuple(masses.shape))
        object.__setattr__(self, "_dtype", masses.dtype)

    @property
    def weights(self) -> torch.Tensor:
        """Return a CPU copy of the normalized source cell masses."""
        return torch.tensor(self._masses, dtype=self._dtype, device="cpu").reshape(self._shape)


class _DetectorSpread(nn.Module):
    """Apply the same finite-panel spread independently on each leading index."""

    @torch.inference_mode(False)
    def __init__(self, spread: DetectorSpread, panel, pitch_mm):
        super().__init__()
        if not isinstance(spread, DetectorSpread):
            raise TypeError("spread must be a DetectorSpread.")
        self._panel = tuple(panel)
        self.register_buffer("kernel", _prepare_footprint(spread, self._panel, pitch_mm, name="detector spread"))

    def _apply_spread(self, values, transpose):
        if tuple(values.shape[-len(self._panel):]) != self._panel:
            raise ValueError(f"Detector spread requires trailing panel shape {self._panel}.")
        if not values.is_floating_point():
            raise TypeError("Detector spread requires real floating-point values.")
        if values.dtype not in (torch.float32, torch.float64):
            values = values.float()
        return MatchedLinearTransform.apply(values, self, transpose)

    def evaluate(self, values, transpose):
        if not values.numel():
            return values
        kernel = self.kernel.to(values)
        if kernel.is_cuda and not torch.compiler.is_compiling():
            # Keep eager CUDA storage alive for this stream. AOT cannot trace record_stream.
            kernel.record_stream(torch.cuda.current_stream(kernel.device))
        if kernel.numel() == 1:
            return values * kernel.reshape(())
        with torch.autocast(device_type=values.device.type, enabled=False):
            if kernel.numel() > _DIRECT_TAP_LIMIT:
                return _footprint_blur(values, kernel, adjoint=transpose)
            # Torch convolution is cross-correlation. Reverse the centered
            # kernel to send the stored positive offsets toward positive cells.
            window = kernel if transpose else kernel.flip(tuple(range(kernel.ndim)))
            convolve = F.conv1d if kernel.ndim == 1 else F.conv2d
            radius = tuple(size // 2 for size in kernel.shape)
            rows = values.reshape(-1, 1, *self._panel)
            if kernel.ndim == 2 and values.device.type == "cpu" and values.dtype == torch.float32:
                # Channels-last lets the CPU backend avoid a large convolution workspace.
                rows = rows.to(memory_format=torch.channels_last)
            return convolve(rows, window[None, None], padding=radius).reshape_as(values)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self._apply_spread(values, False)

    def adjoint(self, values: torch.Tensor) -> torch.Tensor:
        return self._apply_spread(values, True)

    def covariance_multiply(self, variance: torch.Tensor, probe: torch.Tensor) -> torch.Tensor:
        """Apply ``B diag(variance) Bᵀ`` for pre-spread per-cell variances."""
        return self(variance * self.adjoint(probe))
