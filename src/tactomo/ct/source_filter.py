"""Sampled beam-shaping filtration for flat-panel CT geometries."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from numbers import Real

import torch

from tactomo.core import TensorType
from tactomo.core.tensors import as_tensor

from .geometry import ConeBeamGeometry, FanBeamGeometry
from .source_field import _panel_coordinate


def _sample_vector(name: str, values: TensorType | Sequence[float]) -> tuple[float, ...]:
    message = f"{name} must be a finite real vector."
    try:
        if isinstance(values, TensorType):
            vector = as_tensor(values)
        else:
            values = tuple(values)
            if any(isinstance(value, bool) or not isinstance(value, Real) for value in values):
                raise ValueError(message)
            vector = torch.tensor(values, dtype=torch.float64, device="cpu")
    except (TypeError, RuntimeError, OverflowError) as error:
        raise ValueError(message) from error
    if (
        vector.layout != torch.strided or vector.is_nested or vector.is_quantized or vector.is_meta
        or vector.is_complex() or vector.dtype == torch.bool or vector.ndim != 1 or not vector.numel()
    ):
        raise ValueError(message)
    vector = vector.detach().to(device="cpu", dtype=torch.float64)
    if not torch.isfinite(vector).all():
        raise ValueError(message)
    return tuple(vector.tolist())


@dataclass(frozen=True)
class BowtieFilter:
    """One material's beam-shaping filter sampled by signed transverse fan angle.

    Use strictly increasing angles in degrees in (-90, 90) and full ray
    lengths through the material in mm. Positive angles follow positive U on
    the panel, with the central ray at zero. Provide a coefficient in mm⁻¹ per
    source energy bin. Piecewise linear interpolation requires coverage of all
    detector cells, up to 1e-8 degrees of endpoint roundoff.

    On a cone beam, `axial_path_scaling` extends the central-plane measurement
    to an axially extruded filter. Set it to False to repeat the measured path
    lengths across detector V. Fan-beam paths are used directly.
    """

    fan_angles_deg: TensorType | Sequence[float]
    ray_lengths_mm: TensorType | Sequence[float]
    attenuation_mm_inv: TensorType | Sequence[float]
    axial_path_scaling: bool = field(default=True, kw_only=True)

    def __post_init__(self) -> None:
        angles = _sample_vector("fan_angles_deg", self.fan_angles_deg)
        lengths = _sample_vector("ray_lengths_mm", self.ray_lengths_mm)
        coefficients = _sample_vector("attenuation_mm_inv", self.attenuation_mm_inv)
        if (
            len(angles) < 2 or angles[0] <= -90 or angles[-1] >= 90
            or any(left >= right for left, right in zip(angles, angles[1:]))
        ):
            raise ValueError("fan_angles_deg must contain at least two strictly increasing values in (-90, 90).")
        if len(lengths) != len(angles) or any(length < 0 for length in lengths):
            raise ValueError("ray_lengths_mm must contain one nonnegative length per fan angle.")
        if any(coefficient < 0 for coefficient in coefficients):
            raise ValueError("attenuation_mm_inv must contain nonnegative coefficients.")
        if not isinstance(self.axial_path_scaling, bool):
            raise ValueError("axial_path_scaling must be a bool.")
        object.__setattr__(self, "fan_angles_deg", angles)
        object.__setattr__(self, "ray_lengths_mm", lengths)
        object.__setattr__(self, "attenuation_mm_inv", coefficients)

    def path_lengths_mm(self, geometry: FanBeamGeometry | ConeBeamGeometry) -> torch.Tensor:
        """Return interpolated filter lengths on the detector as a CPU float64 tensor."""
        if not isinstance(geometry, (FanBeamGeometry, ConeBeamGeometry)):
            raise ValueError("BowtieFilter requires a flat fan-beam or cone-beam geometry.")
        geometry._require_parametric()
        distance = geometry.source_distance + geometry.detector_distance
        cone = isinstance(geometry, ConeBeamGeometry)
        if cone:
            u_columns, v_rows = geometry.detector_size
            u_pitch, v_pitch = geometry.detector_spacing
            u_offset, v_offset = geometry.detector_offset
        else:
            u_columns, u_pitch, u_offset = geometry.n_detectors, geometry.detector_spacing, geometry.detector_offset
        u = _panel_coordinate(u_columns, u_pitch, u_offset, distance)
        fan_angles = u.atan().rad2deg()

        angles = torch.tensor(self.fan_angles_deg, dtype=torch.float64, device="cpu")
        lengths = torch.tensor(self.ray_lengths_mm, dtype=torch.float64, device="cpu")
        lower, upper = self.fan_angles_deg[0], self.fan_angles_deg[-1]
        if (fan_angles < lower - 1e-8).any() or (fan_angles > upper + 1e-8).any():
            raise ValueError("fan_angles_deg coverage must include every detector cell's signed fan angle.")
        fan_angles = fan_angles.clamp(lower, upper)
        right = torch.searchsorted(angles, fan_angles).clamp(1, angles.numel() - 1)
        left = right - 1
        fraction = (fan_angles - angles[left]) / (angles[right] - angles[left])
        paths = torch.lerp(lengths[left], lengths[right], fraction)
        if not cone:
            return paths
        if not self.axial_path_scaling:
            return paths[:, None].expand(-1, v_rows).contiguous()
        v = _panel_coordinate(v_rows, v_pitch, v_offset, distance)
        transverse = torch.hypot(u, torch.ones_like(u))[:, None]
        paths = paths[:, None] * (torch.hypot(transverse, v) / transverse)
        if not torch.isfinite(paths).all():
            raise ValueError("The detector geometry produces nonfinite path lengths through the filter.")
        return paths

    def transmission(self, geometry: FanBeamGeometry | ConeBeamGeometry) -> torch.Tensor:
        """Return energy-dependent transmission `(U[, V], E)` on CPU in float32."""
        paths = self.path_lengths_mm(geometry)
        coefficients = torch.tensor(self.attenuation_mm_inv, dtype=torch.float64, device="cpu")
        return (-paths[..., None] * coefficients).exp().to(torch.float32)
