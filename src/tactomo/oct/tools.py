"""Prepare calibrated OCT detector fringes and depth images."""

from __future__ import annotations

from typing import Literal

import torch

from ..core import TensorType
from ..tools import amplitude_to_db
from ._kspace import _resample_uniform_k, _uniform_k_grid
from .geometry import OCTCalibration
from .spectral_domain import _dense_tensor


__all__ = ["bscan_decibels", "linearize_kspace"]


def linearize_kspace(
    interferogram: TensorType,
    calibration: OCTCalibration,
    *,
    layout: Literal["K", "XK", "BXK"] = "XK",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return background-subtracted fringes and a uniform rising k axis in rad/mm.

    ``K`` is detector order, ``X`` lateral position, and ``B`` batch. The
    calibration's background is subtracted in detector order. The output
    has the same number of samples with K now increasing uniformly across
    the calibrated range. Windowing and dispersion correction happen later.
    Both tensors remain on the input device. The k axis is float64.
    """
    if not isinstance(calibration, OCTCalibration):
        raise TypeError("calibration must be an OCTCalibration.")
    if layout not in ("K", "XK", "BXK"):
        raise ValueError("layout must be 'K', 'XK', or 'BXK'.")
    data = _dense_tensor(interferogram, "Interferogram")
    count = len(calibration.wavenumbers)
    if data.ndim != len(layout) or data.shape[-1] != count:
        raise ValueError(f"An interferogram with layout {layout} needs {count} samples on its K axis.")
    if data.is_complex():
        raise TypeError("An interferogram must be real-valued.")
    data = data.to(dtype=torch.float64 if data.dtype == torch.float64 else torch.float32)
    grid = _uniform_k_grid(calibration.wavenumbers)
    corrected = data - data.new_tensor(calibration.background)
    fringe = _resample_uniform_k(
        corrected, torch.as_tensor(grid.lower, device=data.device), torch.as_tensor(grid.upper, device=data.device),
        data.new_tensor(grid.fraction), same_grid=grid.same_grid, reverse=grid.reverse,
    )
    return fringe, torch.as_tensor(grid.wavenumbers, device=data.device)


def bscan_decibels(
    profile: TensorType,
    *,
    layout: Literal["XZ", "BXZ"] = "XZ",
    dynamic_range_db: float = 60.0,
    reference: float | None = None,
) -> torch.Tensor:
    """Display real or complex OCT depth profiles in relative amplitude dB.

    X is lateral position and Z is depth. The array-wide peak is the default
    reference, including when several B-scans share a batch. Provide a
    fixed positive amplitude to compare separate acquisitions. Output is
    clipped to the requested negative dB floor and 0 dB.
    """
    if layout not in ("XZ", "BXZ"):
        raise ValueError("layout must be 'XZ' or 'BXZ'.")
    data = _dense_tensor(profile, "OCT depth profile")
    if data.ndim != len(layout) or not data.numel():
        raise ValueError(f"A profile with layout {layout} must have {len(layout)} nonempty axes.")
    if not data.is_floating_point() and not data.is_complex():
        data = data.to(dtype=torch.float32)
    return amplitude_to_db(data.abs(), dynamic_range_db=dynamic_range_db, reference=reference)
