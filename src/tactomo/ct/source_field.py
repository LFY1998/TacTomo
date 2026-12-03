"""Spatially varying incident fluence from a tilted X-ray anode."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import torch

from tactomo.core import TensorType
from tactomo.core.tensors import as_tensor

from .geometry import ConeBeamGeometry, FanBeamGeometry
from .geometry.base import finite_real


def _panel_coordinate(count: int, spacing: float, offset: float, distance: float) -> torch.Tensor:
    cells = torch.arange(count, dtype=torch.float64, device="cpu") - (count - 1) / 2
    return (cells * spacing + offset) / distance


@dataclass(frozen=True)
class AnodeHeelEffect:
    """Relative point-source fluence from a fixed depth in a planar anode.

    Supply one anode attenuation coefficient in mm⁻¹ per source energy bin.
    The signed angle is measured from the anode surface to the central ray.
    Positive angles initially brighten toward the cathode (positive U or V),
    and negative angles reverse the orientation. V requires a cone beam.
    The optional geometric factor accounts for solid angle on a flat panel.
    Fluence is normalized to the central ray even for a shifted detector.
    """

    anode_angle_deg: float
    emission_depth_mm: float
    attenuation_mm_inv: TensorType | Sequence[float]
    axis: Literal["u", "v"] = field(default="u", kw_only=True)
    include_geometric_falloff: bool = field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        finite_real("anode_angle_deg", self.anode_angle_deg)
        angle = float(self.anode_angle_deg)
        if not 0 < abs(angle) <= 90 or math.radians(angle) == 0:
            raise ValueError("anode_angle_deg must have magnitude in (0, 90] degrees.")
        finite_real("emission_depth_mm", self.emission_depth_mm)
        if self.emission_depth_mm < 0:
            raise ValueError("emission_depth_mm must be nonnegative.")
        if not isinstance(self.axis, str) or self.axis not in ("u", "v"):
            raise ValueError("axis must be 'u' or 'v'.")
        if not isinstance(self.include_geometric_falloff, bool):
            raise ValueError("include_geometric_falloff must be a bool.")

        values = self.attenuation_mm_inv
        try:
            coefficients = (
                as_tensor(values) if isinstance(values, TensorType)
                else torch.as_tensor(values, dtype=torch.float64, device="cpu")
            )
        except (TypeError, ValueError, RuntimeError, OverflowError) as error:
            raise ValueError("attenuation_mm_inv must be a nonempty real vector.") from error
        if (
            coefficients.layout != torch.strided or coefficients.is_nested or coefficients.is_quantized or coefficients.is_meta
            or coefficients.is_complex() or coefficients.ndim != 1 or not coefficients.numel()
        ):
            raise ValueError("attenuation_mm_inv must be a nonempty real vector.")
        coefficients = coefficients.detach().to(device="cpu", dtype=torch.float64)
        if not bool((torch.isfinite(coefficients) & (coefficients >= 0)).all()):
            raise ValueError("attenuation_mm_inv must contain finite, nonnegative coefficients.")
        object.__setattr__(self, "anode_angle_deg", angle)
        object.__setattr__(self, "emission_depth_mm", float(self.emission_depth_mm))
        object.__setattr__(self, "attenuation_mm_inv", tuple(coefficients.tolist()))

    def relative_fluence(self, geometry: FanBeamGeometry | ConeBeamGeometry) -> torch.Tensor:
        """Return a CPU float32 field with shape `(U, E)` or `(U, V, E)`."""
        if not isinstance(geometry, (FanBeamGeometry, ConeBeamGeometry)):
            raise ValueError("AnodeHeelEffect requires a flat fan-beam or cone-beam geometry.")
        geometry._require_parametric()
        distance = geometry.source_distance + geometry.detector_distance
        if isinstance(geometry, ConeBeamGeometry):
            u, v = (
                _panel_coordinate(count, pitch, offset, distance)
                for count, pitch, offset in zip(
                    geometry.detector_size, geometry.detector_spacing, geometry.detector_offset
                )
            )
            u, v = u[:, None], v[None, :]
            coordinate = u if self.axis == "u" else v
            obliquity = (1 + u.square() + v.square()).rsqrt()
        else:
            if self.axis == "v":
                raise ValueError("axis='v' requires cone-beam geometry.")
            coordinate = _panel_coordinate(
                geometry.n_detectors, geometry.detector_spacing, geometry.detector_offset, distance
            )
            obliquity = (1 + coordinate.square()).rsqrt()

        angle = math.radians(abs(self.anode_angle_deg))
        central_sine = math.sin(angle)
        cosine = math.cos(angle) if abs(self.anode_angle_deg) < 90 else 0.0
        signed_cosine = math.copysign(cosine, self.anode_angle_deg)
        takeoff_sine = (central_sine + signed_cosine * coordinate) * obliquity
        visible = takeoff_sine > 0
        safe_sine = torch.where(visible, takeoff_sine, central_sine)
        coefficients = torch.tensor(self.attenuation_mm_inv, dtype=torch.float64, device="cpu")
        if self.emission_depth_mm > 0:
            # Subtract reciprocals in factored form to preserve precision near the central ray.
            extra_path = (central_sine - safe_sine) / central_sine / safe_sine * self.emission_depth_mm
            log_fluence = -extra_path[..., None] * coefficients
            log_fluence.masked_fill_(coefficients == 0, 0)
        else:
            log_fluence = torch.zeros((*obliquity.shape, len(coefficients)), dtype=torch.float64, device="cpu")
        if self.include_geometric_falloff:
            log_fluence.add_(3 * obliquity.log()[..., None])
        fluence = log_fluence.exp_().masked_fill_(~visible[..., None], 0).to(torch.float32)
        if not bool(torch.isfinite(fluence).all()):
            raise ValueError("Relative anode fluence exceeds the finite float32 range.")
        return fluence
