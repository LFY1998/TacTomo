"""Detector noise moments from repeated dark and illuminated frames."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real

import torch

from tactomo.core import TensorType
from tactomo.core.tensors import as_tensor


def _real64(values, name, *, device=None, allow_empty=False):
    tensor = as_tensor(values)
    if tensor.is_complex() or tensor.layout != torch.strided or tensor.is_nested or tensor.is_quantized:
        raise TypeError(f"{name} must be a dense, real array.")
    if not allow_empty and not tensor.numel():
        raise ValueError(f"{name} must be nonempty.")
    tensor = tensor.to(device=device, dtype=torch.float64)
    if not torch.isfinite(tensor).all().item():
        raise ValueError(f"{name} must contain finite values.")
    return tensor


def _require_broadcast(value, target, name):
    try:
        result = torch.broadcast_shapes(value.shape, target)
    except RuntimeError as exc:
        raise ValueError(f"{name} must broadcast to shape {tuple(target)}.") from exc
    if result != target:
        raise ValueError(f"{name} must broadcast without adding axes to shape {tuple(target)}.")


@dataclass(frozen=True)
class DetectorNoiseCalibration:
    """Additive channel covariance and a diagonal shot-noise variance model.

    The final dimension of ``dark_mean`` lists simultaneous channels, and
    preceding dimensions list detector cells. ``shot_gain`` broadcasts over
    that shape. ``read_covariance`` broadcasts over the cells and ends in
    (channels, channels). All quantities use raw detector readout units.
    """

    dark_mean: TensorType
    shot_gain: TensorType
    read_covariance: TensorType

    @torch.inference_mode(False)
    @torch.no_grad()
    def __post_init__(self):
        dark = _real64(self.dark_mean, "dark_mean")
        gain = _real64(self.shot_gain, "shot_gain", device=dark.device)
        covariance = _real64(self.read_covariance, "read_covariance", device=dark.device)
        if dark.ndim < 1:
            raise ValueError("dark_mean must end in a channel dimension.")
        channels = dark.shape[-1]
        if gain.shape[-1:] != (channels,) or (gain < 0).any().item():
            raise ValueError("shot_gain must end in the channel dimension and be nonnegative.")
        if covariance.shape[-2:] != (channels, channels):
            raise ValueError("read_covariance must end in two channel dimensions.")
        _require_broadcast(gain, dark.shape, "shot_gain")
        _require_broadcast(covariance, (*dark.shape, channels), "read_covariance")

        scale = covariance.abs().amax(dim=(-2, -1), keepdim=True)
        normalized = covariance / torch.where(scale > 0, scale, 1.0)
        tolerance = 32 * torch.finfo(normalized.dtype).eps * channels
        if ((normalized - normalized.mT).abs() > tolerance).any().item():
            raise ValueError("read_covariance must be symmetric.")
        symmetric = 0.5 * normalized + 0.5 * normalized.mT
        if (
            (covariance.diagonal(dim1=-2, dim2=-1) < 0).any().item()
            or (channels > 1 and (torch.linalg.eigvalsh(symmetric) < -tolerance).any().item())
        ):
            raise ValueError("read_covariance must be positive semidefinite.")

        object.__setattr__(self, "dark_mean", dark.detach().clone())
        object.__setattr__(self, "shot_gain", gain.detach().clone())
        object.__setattr__(self, "read_covariance", 0.5 * covariance + 0.5 * covariance.mT)

    def covariance(self, signal: TensorType, *, variance_floor: float = 0.0) -> torch.Tensor:
        """Predict covariance from the readout above dark, in raw readout units.

        Leading signal axes may include batches and views. Fixed gains and
        read covariance broadcast over those axes. The result is float64 on
        the signal device, with an extra channel dimension. ``variance_floor``
        adds independent variance to each channel.
        """
        if (
            isinstance(variance_floor, bool) or not isinstance(variance_floor, Real)
            or not math.isfinite(variance_floor) or variance_floor < 0
        ):
            raise ValueError("variance_floor must be finite and nonnegative.")
        observed = _real64(signal, "signal", allow_empty=True)
        channels = self.dark_mean.shape[-1]
        if observed.shape[-1:] != (channels,):
            raise ValueError("signal must end in the calibrated channel dimension.")
        gain = self.shot_gain.to(device=observed.device)
        read = self.read_covariance.to(device=observed.device)
        _require_broadcast(gain, observed.shape, "shot_gain")
        _require_broadcast(read, (*observed.shape, channels), "read_covariance")
        variance = observed.clamp_min(0) * gain + variance_floor
        result = read + torch.diag_embed(variance)
        if not torch.isfinite(result).all().item():
            raise ValueError("The predicted covariance exceeds the finite float64 range.")
        return result


def _sample_read_covariance(dark, dark_mean, pool):
    residual = dark - dark_mean
    repeats = dark.shape[0]
    if pool:
        residual = residual.reshape(-1, dark.shape[-1])
        cells = residual.shape[0] // repeats
        standardized = residual / math.sqrt((repeats - 1) * cells)
    else:
        standardized = residual.movedim(0, -2) / math.sqrt(repeats - 1)
    return standardized.mT @ standardized


def _fit_shot_gain(net, excess, *, pool):
    axes = tuple(range(net.ndim - 1)) if pool else (0,)
    scale = net.amax(dim=axes, keepdim=True)
    safe_scale = torch.where(scale > 0, scale, 1.0)
    predictor = net / safe_scale
    slope_norm = predictor.square().sum(dim=axes, keepdim=True)
    slope = (predictor * excess).sum(dim=axes, keepdim=True)
    slope = slope.clamp_min(0) / torch.where(slope_norm > 0, slope_norm, 1.0) / safe_scale
    return slope.reshape(slope.shape[-1:] if pool else slope.shape[1:])


@torch.no_grad()
def fit_detector_noise(
    dark_frames: TensorType,
    flat_frames: TensorType,
    *,
    pool_detector: bool = True,
) -> DetectorNoiseCalibration:
    """Fit local dark offsets, read covariance and effective shot gains.

    Dark frames have shape ``(R, *panel, C)``. Flat frames have shape
    ``(L, Rf, *panel, C)`` with levels ``L`` and at least two repetitions
    ``R`` and ``Rf``. Use fixed readout settings and simultaneous channel
    measurements in each frame. The covariance uses within-cell dark
    residuals. The nonnegative slope fits temporal flat variance in excess
    of dark variance against positive dark-subtracted flat means.

    Pooling shares the covariance and slopes across cells while retaining
    each cell's measured dark offset. The shot slope is valid for flat
    levels whose effective spectrum and noise statistics match the scan.
    It describes a variance increase per unit mean readout.
    """
    if not isinstance(pool_detector, bool):
        raise TypeError("pool_detector must be a bool.")
    flats = _real64(flat_frames, "flat_frames")
    dark = _real64(dark_frames, "dark_frames", device=flats.device)
    if dark.ndim < 2 or flats.ndim != dark.ndim + 1 or dark.shape[1:] != flats.shape[2:]:
        raise ValueError("Use dark frames (R, *panel, C) and flat frames (L, Rf, *panel, C) with the same panel and channels.")
    if dark.shape[0] < 2 or flats.shape[1] < 2:
        raise ValueError("Each dark and flat acquisition requires at least two repeated frames.")

    dark_mean = dark.mean(dim=0)
    read_covariance = _sample_read_covariance(dark, dark_mean, pool_detector)
    flat_variance, flat_mean = torch.var_mean(flats, dim=1, correction=1)
    net = (flat_mean - dark_mean).clamp_min(0)
    dark_variance = read_covariance.diagonal(dim1=-2, dim2=-1)
    shot_gain = _fit_shot_gain(net, flat_variance - dark_variance, pool=pool_detector)
    return DetectorNoiseCalibration(dark_mean, shot_gain, read_covariance)
