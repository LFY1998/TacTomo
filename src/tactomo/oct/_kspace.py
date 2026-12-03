"""Shared linear-in-wavenumber interpolation for detector fringes."""

from typing import NamedTuple

import numpy as np
import torch


class _UniformKGrid(NamedTuple):
    wavenumbers: np.ndarray
    spacing: float
    reverse: bool
    same_grid: bool
    lower: np.ndarray
    upper: np.ndarray
    fraction: np.ndarray


def _uniform_k_grid(wavenumbers):
    physical = np.asarray(wavenumbers, dtype=np.float64)
    reverse = bool(physical[0] > physical[-1])
    order = np.arange(physical.size, dtype=np.int64)
    if reverse:
        order = order[::-1]
    increasing = physical[order]
    interval = (increasing[-1] - increasing[0]) / (increasing.size - 1)
    if interval <= 0:
        raise ValueError("The uniform wavenumber interval must be representable.")
    uniform = np.linspace(increasing[0], increasing[-1], increasing.size)
    left = np.searchsorted(increasing, uniform, side="right").clip(1, increasing.size - 1) - 1
    fraction = (uniform - increasing[left]) / (increasing[left + 1] - increasing[left])
    return _UniformKGrid(
        uniform, interval, reverse, np.array_equal(increasing, uniform), order[left], order[left + 1], fraction,
    )


def _resample_uniform_k(raw, lower, upper, fraction, *, same_grid, reverse):
    if same_grid:
        return raw.flip(-1) if reverse else raw
    return torch.lerp(raw.index_select(-1, lower), raw.index_select(-1, upper), fraction)
