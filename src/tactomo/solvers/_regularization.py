"""Explicit first-order solver settings and spatial penalties."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real

import torch

from ..core import BlockSource, TensorType


def _positive(name, value):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive.")


@dataclass(frozen=True)
class _FirstOrder:
    iterations: int = 50
    operator_norm: float | None = None
    power_iterations: int = 10
    nonnegative: bool = False

    def __post_init__(self):
        for name in ("iterations", "power_iterations"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if self.operator_norm is not None:
            _positive("operator_norm", self.operator_norm)
        if not isinstance(self.nonnegative, bool):
            raise TypeError("nonnegative must be a bool.")


@dataclass(frozen=True)
class PDHG(_FirstOrder):
    """Primal-dual hybrid gradient with TV, L1 or no regularizer.

    operator_norm is an optional positive bound for ||sqrt(W) A||. Otherwise
    estimate it per sample with power_iterations steps of power iteration.
    """


@dataclass(frozen=True)
class FISTA(_FirstOrder):
    """Accelerated proximal gradient with L1 or no regularizer.

    operator_norm is an optional positive bound for ||sqrt(W) A||. Otherwise
    estimate it per sample with power_iterations steps of power iteration.
    """


@dataclass(frozen=True)
class WeightedLeastSquares:
    """Half the weighted squared residual, with fixed broadcastable weights."""

    weights: TensorType | BlockSource | None = None


def _penalty(weight):
    if isinstance(weight, bool) or not isinstance(weight, Real) or not math.isfinite(weight) or weight < 0:
        raise ValueError("weight must be finite and nonnegative.")


@dataclass(frozen=True)
class L1:
    """Sum of absolute pixel or voxel magnitudes times weight."""

    weight: float

    def __post_init__(self):
        _penalty(self.weight)


@dataclass(frozen=True)
class TV:
    """Isotropic total variation, with spacings in trailing image-axis order."""

    weight: float
    spacing: tuple[float, ...] | None = None

    def __post_init__(self):
        _penalty(self.weight)
        if self.spacing is not None:
            if not isinstance(self.spacing, tuple) or not self.spacing:
                raise ValueError("spacing must be a tuple with one entry per image axis.")
            for pitch in self.spacing:
                _positive("spacing", pitch)


def gradient(image, spacing):
    """Forward differences with zero normal derivative at the last sample."""
    fields = []
    for axis, step in enumerate(spacing, start=image.ndim - len(spacing)):
        last = image.narrow(axis, image.size(axis) - 1, 1)
        fields.append(torch.diff(image, dim=axis, append=last) / step)
    return torch.stack(fields, dim=-1)


def gradient_adjoint(field, spacing):
    """Hermitian transpose of gradient, including both boundary conditions."""
    first = field.ndim - len(spacing) - 1
    total = None
    for axis, (component, step) in enumerate(zip(field.unbind(-1), spacing), start=first):
        interior = component.narrow(axis, 0, component.size(axis) - 1)
        zero = torch.zeros_like(component.narrow(axis, 0, 1))
        diff = torch.diff(interior, dim=axis, prepend=zero, append=zero) / (-step)
        total = diff if total is None else total + diff
    return total


def prox_image(image, threshold, nonnegative):
    """Proximal map of optional L1 and a real nonnegative constraint."""
    if nonnegative:
        return torch.clamp_min(image if threshold is None else image - threshold, 0)
    if threshold is None:
        return image
    magnitude = image.abs()
    # Avoid dividing at the origin even when an inactive branch is masked.
    keep = magnitude > threshold
    denominator = torch.where(keep, magnitude, 1)
    return torch.where(keep, image * (1 - threshold / denominator), 0)
