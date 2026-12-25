"""First-order cone correction from the transverse Radon consistency relation."""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import torch
from torch.nn.functional import pad

from .geometry import ConeBeamGeometry, ParallelBeamGeometry


class _ConeMoment(NamedTuple):
    values: torch.Tensor
    covered: torch.Tensor
    spacing: float


def _auxiliary_grid(
    source: ConeBeamGeometry, center: np.ndarray, angular_spacing: float,
) -> tuple[ParallelBeamGeometry, float] | None:
    nu, nv = source.detector_size
    if nu < 8 or nv < 2 or source.n_views < 8:
        return None

    origin, panel, step_u, step_v = source.view_vectors.reshape(-1, 4, 3).transpose(1, 0, 2)
    origin_xy = origin[:, :2] - center
    ray = panel[:, :2] - origin[:, :2]
    # Leave a measured column at each edge to absorb angular interpolation error.
    edges = ray[:, None, :] + np.array([-(nu - 3) / 2, (nu - 3) / 2])[None, :, None] * step_u[:, None, :2]
    offset = (edges[..., 0] * origin_xy[:, None, 1] - edges[..., 1] * origin_xy[:, None, 0])
    offset /= np.linalg.norm(edges, axis=-1)
    extent = np.minimum(-np.min(offset, axis=-1), np.max(offset, axis=-1)).min()
    if not np.isfinite(extent) or extent <= 0:
        return None

    radius = np.linalg.norm(origin_xy, axis=-1)
    pitch = np.abs(step_v[:, 2]) * radius / np.linalg.norm(ray, axis=-1)
    delta = max(2 * source.voxel_size[2], 3 * float(np.median(pitch)))
    angular_spacing = max(angular_spacing, math.pi / source.n_views)
    geometry = ParallelBeamGeometry(
        source.volume_size[1::-1], max(8, round(math.pi / angular_spacing)), nu - 2,
        detector_spacing=2 * float(extent) / (nu - 3), angle_endpoint=False,
        image_center=tuple(center), unit=source.unit,
    )
    return geometry, delta


def _wrap_views(values: torch.Tensor, width: int = 1) -> torch.Tensor:
    # A half turn changes the sign of the transverse offset.
    return torch.cat((values[..., -width:, :].flip(-1), values, values[..., :width, :].flip(-1)), dim=-2)


def _cone_moment(
    below: torch.Tensor, above: torch.Tensor, covered: torch.Tensor, dz: float, spacing: float,
) -> _ConeMoment:
    dtype = torch.float64 if below.dtype == torch.float64 else torch.float32
    below, above = below.to(dtype), above.to(dtype)
    valid = covered & torch.isfinite(below) & torch.isfinite(above)
    field = torch.where(valid, (above - below) / (2 * dz), 0.0)
    smoothing = 4
    for _ in range(smoothing):
        angles = _wrap_views(field)
        field = (angles[..., :-2, :] + 2 * angles[..., 1:-1, :] + angles[..., 2:, :]) / 4

    angles = _wrap_views(field)
    # For d=(sin(theta),-cos(theta)), d_theta R = d_s ∫ t μ dt.
    # The signed first moment of d_z μ is the derivative in cone slope.
    derivative = (angles[..., 2:, :] - angles[..., :-2, :]) * (field.shape[-2] / (2 * math.pi))
    trapezoids = (derivative[..., :-1] + derivative[..., 1:]) * (spacing / 2)
    integral = pad(trapezoids.cumsum(dim=-1), (1, 0))
    total = integral[..., -1:]

    # The integrated derivative needs an air boundary and a complete path
    # from that boundary. Truncated data can still use the opposite side.
    signal = torch.maximum(below.abs(), above.abs())
    peak = torch.where(valid, signal, 0.0).amax(dim=-1, keepdim=True)
    edges = torch.stack((signal[..., :4].mean(dim=-1), signal[..., -4:].mean(dim=-1)), dim=-1)
    air = edges <= 0.04 * peak
    margin = smoothing + 1
    air = _wrap_views(air, margin).unfold(-2, 2 * margin + 1, 1).all(dim=-1)
    valid = _wrap_views(valid, margin).unfold(-2, 2 * margin + 1, 1).all(dim=-1)
    left_air = air[..., :1] & valid[..., :4].all(-1, keepdim=True)
    right_air = air[..., 1:] & valid[..., -4:].all(-1, keepdim=True)
    left = left_air & valid.cumprod(dim=-1, dtype=torch.int32).bool()
    right = right_air & valid.flip(-1).cumprod(dim=-1, dtype=torch.int32).bool().flip(-1)
    across = torch.linspace(0, 1, field.shape[-1], dtype=dtype, device=field.device)
    # Blend antiderivatives from either side when both boundaries are valid.
    values = torch.where(left & right, integral - across * total, torch.where(left, integral, integral - total))
    return _ConeMoment(values, left | right, spacing)


def _sample_moment(moment: _ConeMoment, theta: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    n_angles, nu = moment.values.shape[-2:]
    angle = torch.remainder(theta, math.tau) * (n_angles / math.pi)
    view = angle.floor().long()
    fraction = angle - view
    query = offset / moment.spacing + (nu - 1) / 2
    in_detector = (query >= -1e-8) & (query <= nu - 1 + 1e-8)
    query = query.clamp(0, nu - 1)

    def at_view(index):
        opposite = index >= n_angles
        index = index.remainder(n_angles)
        row = torch.where(opposite, nu - 1 - query, query)
        u0, u1 = row.floor().long(), row.ceil().long()
        weight = (row - u0).to(moment.values.dtype)
        projected = torch.lerp(moment.values[..., index, u0], moment.values[..., index, u1], weight)
        valid = moment.covered[..., index, u0] & moment.covered[..., index, u1]
        return torch.where(opposite, -projected, projected), valid

    before, ok_before = at_view(view.remainder(2 * n_angles))
    after, ok_after = at_view((view + 1).remainder(2 * n_angles))
    valid = in_detector & ok_before & (ok_after | (fraction == 0))
    return torch.where(valid, torch.lerp(before, after, fraction.to(before.dtype)), 0.0)
