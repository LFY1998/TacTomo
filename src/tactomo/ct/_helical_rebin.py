"""Projection-domain interpolation onto an axial fan or parallel grid."""

from __future__ import annotations

import math
from numbers import Integral, Real
from typing import Literal, NamedTuple

import numpy as np
import torch

from tactomo.core import TensorType
from tactomo.core.tensors import as_tensor

from ._helical_consistency import _ConeMoment, _auxiliary_grid, _cone_moment, _sample_moment
from .geometry import ConeBeamGeometry, FanBeamGeometry, ParallelBeamGeometry
from .geometry.base import finite_real


_Method = Literal["180li", "360li", "cone-linear", "cone-consistency"]
_PlanarGeometry = FanBeamGeometry | ParallelBeamGeometry
_Result = TensorType | tuple[TensorType, TensorType]
_DEFAULT_RAY_CHUNK = 65536


class _Orbit(NamedTuple):
    center: np.ndarray
    radius: float
    angle_start: float
    direction: float
    angle_end: float
    angle_tolerance: float
    turns: torch.Tensor
    phases: torch.Tensor
    views: torch.Tensor


def _find_orbit(xy: np.ndarray, grid_center: np.ndarray) -> tuple[np.ndarray, float]:
    def check(center):
        radii = np.linalg.norm(xy - center, axis=-1)
        radius = float(radii.mean())
        return radius, radius > 0 and np.max(np.abs(radii - radius)) <= 1e-5 * radius

    radius, valid = check(grid_center)
    if valid:
        return grid_center, radius

    origin = xy.mean(axis=0)
    offsets = xy - origin
    scale = np.max(np.abs(offsets))
    if scale > 0:
        scaled = offsets / scale
        design = np.column_stack((2 * scaled, np.ones(len(xy))))
        solution, _, rank, _ = np.linalg.lstsq(design, np.sum(scaled**2, axis=-1), rcond=None)
        center = origin + scale * solution[:2]
        radius, valid = check(center)
        if rank == 3 and valid:
            return center, radius
    raise ValueError("Helical rebinning requires source positions on a common circle in XY.")


def _orbit(geometry: ConeBeamGeometry, z: float, device: torch.device) -> _Orbit:
    source, detector, step_u, step_v = geometry.view_vectors.reshape(-1, 4, 3).transpose(1, 0, 2)
    source_z = source[:, 2]
    dz = np.diff(source_z)
    if not len(dz) or not np.any(dz) or (np.any(dz > 0) and np.any(dz < 0)):
        raise ValueError("Helical rebinning requires monotonic, nonconstant source Z positions.")
    if (
        np.any(np.abs(step_u[:, 2]) > 1e-6 * np.linalg.norm(step_u[:, :2], axis=-1))
        or np.any(np.linalg.norm(step_v[:, :2], axis=-1) > 1e-6 * np.abs(step_v[:, 2]))
    ):
        raise ValueError("Helical rebinning requires horizontal U and vertical V detector axes.")

    center, radius = _find_orbit(source[:, :2], np.asarray(geometry.volume_center[:2]))
    radial = center - source[:, :2]
    radial /= np.linalg.norm(radial, axis=-1, keepdims=True)
    angles = np.unwrap(np.arctan2(radial[:, 1], radial[:, 0]))
    direction = float(np.sign(angles[-1] - angles[0]))
    phases = direction * (angles - angles[0])
    steps = np.diff(phases)
    if np.any(steps <= 0) or np.any(steps >= math.pi - 1e-12):
        raise ValueError("Helical rebinning requires ordered views with angular gaps smaller than pi.")
    # Parameterized planar geometries publish float32 angles through view_vectors.
    tolerance = min(8e-7, float(steps.min()) / 8)
    stop = float(phases[-1])
    turns = torch.arange(1 + int((stop + tolerance) / math.tau), dtype=torch.float64, device=device)
    # Store the source-to-panel vector and heights relative to the requested Z.
    views = np.column_stack((radial, detector - source, step_u[:, :2], source_z - z, step_v[:, 2]))
    return _Orbit(
        center, radius, float(angles[0]), direction, stop, tolerance, turns * math.tau,
        torch.as_tensor(phases, device=device), torch.as_tensor(views, device=device),
    )


def _cross(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


class _Samples(NamedTuple):
    views: torch.Tensor
    view_weight: torch.Tensor
    u: torch.Tensor
    source_z: torch.Tensor
    first_height: torch.Tensor
    row_height: torch.Tensor
    reversed_rows: torch.Tensor
    valid: torch.Tensor


def _samples(
    orbit: _Orbit, theta: torch.Tensor, gamma: torch.Tensor, distance: torch.Tensor,
    detector_size: tuple[int, int], method: _Method,
) -> _Samples:
    phase = theta - gamma
    if method != "360li":
        phase = torch.stack((phase, theta + math.pi + gamma), dim=-1)
        gamma = torch.stack((gamma, -gamma), dim=-1)
    else:
        phase, gamma = phase[:, None], gamma[:, None]
    phase = torch.remainder(orbit.direction * (phase - orbit.angle_start), math.tau)
    phase = torch.where(phase >= math.tau - orbit.angle_tolerance, 0.0, phase)
    phase = (phase[..., None] + orbit.turns).flatten(1)
    gamma = gamma[..., None].expand(-1, -1, len(orbit.turns)).flatten(1)

    in_scan = phase <= orbit.angle_end + orbit.angle_tolerance
    right = torch.searchsorted(orbit.phases, phase).clamp(1, len(orbit.phases) - 1)
    left = right - 1
    start, stop = orbit.phases[left], orbit.phases[right]
    # Collapse snapped pairs so exact views do not depend on neighboring detector coverage.
    left = torch.where((phase - stop).abs() <= orbit.angle_tolerance, right, left)
    right = torch.where((phase - start).abs() <= orbit.angle_tolerance, left, right)
    fraction = torch.where(left == right, 0.0, ((phase - start) / (stop - start)).clamp(0, 1))
    views = torch.stack((left, right), dim=-1)
    params = orbit.views[views]
    radial, delta, step_u = params[..., :2], params[..., 2:5], params[..., 5:7]
    source_z, step_v = params[..., 7], params[..., 8]
    tangent = torch.stack((-radial[..., 1], radial[..., 0]), dim=-1)
    direction = gamma.cos()[..., None, None] * radial + gamma.sin()[..., None, None] * tangent
    # Intersect the transverse ray with the flat panel in XY. The row height
    # is measured at the ray's closest transverse point to the orbit axis.
    denominator = _cross(direction, step_u)
    intersects = denominator.abs() > 1e-12 * torch.linalg.vector_norm(step_u, dim=-1)
    denominator = torch.where(intersects, denominator, 1.0)
    length = _cross(delta[..., :2], step_u) / denominator
    nu, nv = detector_size
    u = _cross(delta[..., :2], direction) / denominator + (nu - 1) / 2
    tolerance = 1e-8 * max(1, nu - 1)
    valid = in_scan & (
        intersects & (length >= distance[:, None, None]) & (u >= -tolerance) & (u <= nu - 1 + tolerance)
    ).all(dim=-1)
    axial_scale = distance[:, None, None] / torch.where(length > 0, length, 1.0)
    row_height = axial_scale * step_v.abs()
    first_height = source_z + axial_scale * delta[..., 2] - row_height * ((nv - 1) / 2)
    return _Samples(views, fraction, u.clamp(0, nu - 1), source_z, first_height, row_height, step_v < 0, valid)


def _sample_rows(
    data: torch.Tensor, samples: _Samples, distance: torch.Tensor,
    chosen: tuple[torch.Tensor, torch.Tensor], row: torch.Tensor,
) -> torch.Tensor:
    nv = data.shape[-1]
    v = torch.where(samples.reversed_rows[chosen], nv - 1 - row, row).long()
    u = samples.u[chosen]
    u_low, u_high = u.floor().long(), u.ceil().long()
    view = samples.views[chosen]

    dtype = torch.float64 if data.dtype == torch.float64 else torch.float32
    sampled = torch.lerp(
        data[..., view, u_low, v].to(dtype), data[..., view, u_high, v].to(dtype), (u - u_low).to(dtype),
    )
    dz = samples.first_height[chosen] + row * samples.row_height[chosen] - samples.source_z[chosen]
    horizontal = sampled * torch.rsqrt(1 + (dz / distance[:, None, None]).square()).to(dtype)
    return torch.lerp(horizontal[..., 0], horizontal[..., 1], samples.view_weight[chosen].to(dtype))


def _zero_weight(lower: torch.Tensor, upper: torch.Tensor) -> torch.Tensor:
    gap = upper - lower
    return (-lower / torch.where(gap > 0, gap, 1.0)).clamp(0, 1)


def _cone_bracket(
    source_z: torch.Tensor, local: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # For an XY ray parameterized in the target direction, the transverse
    # midpoint slope has opposite signs on the direct and conjugate chords.
    direct, conjugate = source_z.chunk(2, dim=-1)
    slope = torch.cat((-direct, conjugate), dim=-1)
    below = local & (slope <= 0)
    above = local & (slope >= 0)
    lower, low = torch.where(below, slope, -math.inf).max(dim=-1)
    upper, high = torch.where(above, slope, math.inf).min(dim=-1)
    bracketed = below.any(dim=-1) & above.any(dim=-1)
    lower = torch.where(bracketed, lower, 0.0)
    upper = torch.where(bracketed, upper, 0.0)
    return low, high, _zero_weight(lower, upper), bracketed


def _interpolate(
    data: torch.Tensor, samples: _Samples, distance: torch.Tensor, reachable: torch.Tensor, method: _Method,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    nv = data.shape[-1]
    fraction = samples.view_weight
    first = torch.lerp(samples.first_height[..., 0], samples.first_height[..., 1], fraction)
    step = torch.lerp(samples.row_height[..., 0], samples.row_height[..., 1], fraction)
    row = -first / step
    nearest = row.round()
    row = torch.where((row - nearest).abs() <= 1e-8, nearest, row)
    lower, upper = row.floor().clamp(0, nv - 1), row.ceil().clamp(0, nv - 1)
    h_lower, h_upper = first + lower * step, first + upper * step
    tolerance = 1e-8 * step
    use_lower = samples.valid & (h_lower <= tolerance)
    use_upper = samples.valid & (h_upper >= -tolerance)

    # If a single virtual view brackets Z, use the least oblique such view.
    # Otherwise bracket across turns and, for 180 LI, across conjugate views.
    source_z = torch.lerp(samples.source_z[..., 0], samples.source_z[..., 1], fraction)
    local = use_lower & use_upper
    best_local = torch.where(local, source_z.abs(), math.inf).argmin(dim=-1)
    has_local = local.any(dim=-1)
    low = torch.where(has_local, best_local, torch.where(use_lower, h_lower, -math.inf).argmax(dim=-1))
    high = torch.where(has_local, best_local, torch.where(use_upper, h_upper, math.inf).argmin(dim=-1))
    covered = reachable & use_lower.any(dim=-1) & use_upper.any(dim=-1)

    rays = torch.arange(len(distance), device=data.device)
    if method in ("cone-linear", "cone-consistency") and nv > 1:
        cone_low, cone_high, cone_weight, bracketed = _cone_bracket(source_z, local)
        low = torch.where(bracketed, cone_low, low)
        high = torch.where(bracketed, cone_high, high)
        # Interpolate the two views at Z before interpolating in signed
        # slope. Without a slope bracket, the same gathers implement 180 LI.
        selected = (rays[:, None], torch.stack((low, high), dim=-1))
        row_low, row_high = lower[selected], upper[selected]
        h_low, h_high = h_lower[selected], h_upper[selected]
        chosen = (selected[0], selected[1].repeat_interleave(2, dim=-1))
        rows = torch.stack((row_low, row_high), dim=-1).flatten(1)[..., None]
        angular = _sample_rows(data, samples, distance, chosen, rows)
        angular = angular.unflatten(-1, (2, 2))
        per_view = torch.lerp(angular[..., 0], angular[..., 1], _zero_weight(h_low, h_high).to(angular.dtype))
        first = torch.where(bracketed, per_view[..., 0], angular[..., 0, 0])
        second = torch.where(bracketed, per_view[..., 1], angular[..., 1, 1])
        fraction = torch.where(bracketed, cone_weight, _zero_weight(h_low[:, 0], h_high[:, 1]))
        result = torch.lerp(first, second, fraction.to(first.dtype))
        slope = None
        if method == "cone-consistency":
            orientation = torch.where(selected[1] < source_z.shape[-1] // 2, 1.0, -1.0)
            height = torch.stack((h_low[:, 0], h_high[:, 1]), dim=-1)
            signed = orientation * (height - source_z[selected]) / distance[:, None]
            slope = torch.where(bracketed, 0.0, torch.lerp(signed[:, 0], signed[:, 1], fraction))
        return result, covered, slope

    chosen = (rays[:, None], torch.stack((low, high), dim=-1))
    row = torch.stack((lower[rays, low], upper[rays, high]), dim=-1)[..., None]
    angular = _sample_rows(data, samples, distance, chosen, row)
    axial_weight = _zero_weight(h_lower[rays, low], h_upper[rays, high]).to(angular.dtype)
    return torch.lerp(angular[..., 0], angular[..., 1], axial_weight), covered, None


def _rebin_grid(
    data: torch.Tensor, target: _PlanarGeometry, orbit: _Orbit, method: _Method, ray_chunk_size: int,
    *, moment: _ConeMoment | None = None, offsets: tuple[float, ...] = (0.0,),
) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    fan = isinstance(target, FanBeamGeometry)
    vectors = target.view_vectors.reshape(-1, 3, 2).copy()
    vectors[:, 1] -= orbit.center
    if fan:
        vectors[:, 0] -= orbit.center
    planar = torch.as_tensor(vectors, device=data.device)
    # Bound the candidate workspace as well as the number of target rays per chunk.
    candidates = len(orbit.turns) * (1 if method == "360li" else 2)
    chunk_size = min(int(ray_chunk_size), max(1, 524288 // candidates))
    chunks = [([], []) for _ in offsets]
    size = target.n_views * target.n_detectors
    for start in range(0, size, chunk_size):
        rays = torch.arange(start, min(start + chunk_size, size), device=data.device)
        origin, center, step_u = planar[rays // target.n_detectors].unbind(dim=1)
        pixel = center + (rays.remainder(target.n_detectors) - target.detector_center)[:, None] * step_u
        direction = pixel - origin if fan else origin
        direction = direction / torch.linalg.vector_norm(direction, dim=-1, keepdim=True)
        offset = _cross(direction, pixel)
        reachable = offset.abs() < orbit.radius
        ratio = (offset / orbit.radius).clamp(-1 + 1e-12, 1 - 1e-12)
        gamma = ratio.asin()
        distance = orbit.radius * gamma.cos()
        theta = torch.atan2(direction[:, 1], direction[:, 0])
        geometry = _samples(orbit, theta, gamma, distance, tuple(data.shape[-2:]), method)
        for shift, (results, masks) in zip(offsets, chunks):
            # Both neighboring axial planes share every transverse intersection.
            at_z = geometry._replace(
                source_z=geometry.source_z - shift, first_height=geometry.first_height - shift,
            ) if shift else geometry
            result, covered, slope = _interpolate(data, at_z, distance, reachable, method)
            if moment is not None and slope is not None:
                correction = _sample_moment(moment, theta + math.pi / 2, offset)
                result = result - slope.to(result.dtype) * correction
            results.append(result.to(data.dtype))
            masks.append(covered)

    target_shape = (target.n_views, target.n_detectors)
    return tuple(
        (torch.cat(results, dim=-1).reshape(*data.shape[:-3], *target_shape), torch.cat(masks).reshape(target_shape))
        for results, masks in chunks
    )


def _estimate_moment(
    data: torch.Tensor, source: ConeBeamGeometry, orbit: _Orbit, ray_chunk_size: int,
) -> _ConeMoment | None:
    grid = _auxiliary_grid(source, orbit.center, orbit.angle_end / (source.n_views - 1))
    if grid is None:
        return None
    auxiliary, delta = grid
    (below, below_mask), (above, above_mask) = _rebin_grid(
        data, auxiliary, orbit, "cone-linear", ray_chunk_size, offsets=(-delta, delta),
    )
    return _cone_moment(below, above, below_mask & above_mask, delta, auxiliary.detector_spacing)


def _rebin(
    projections: TensorType, source: ConeBeamGeometry, target: _PlanarGeometry, *,
    z: float, method: _Method, fill_value: float | None, return_mask: bool, ray_chunk_size: int,
) -> _Result:
    if not isinstance(source, ConeBeamGeometry):
        raise TypeError("source must be a ConeBeamGeometry.")
    if source.unit != target.unit:
        raise ValueError("Source and target geometries must use the same physical unit.")
    finite_real("z", z)
    if method not in ("180li", "360li", "cone-linear", "cone-consistency"):
        raise ValueError("method must be '180li', '360li', 'cone-linear', or 'cone-consistency'.")
    if isinstance(ray_chunk_size, bool) or not isinstance(ray_chunk_size, Integral) or ray_chunk_size <= 0:
        raise ValueError("ray_chunk_size must be a positive integer.")
    if fill_value is not None and (isinstance(fill_value, bool) or not isinstance(fill_value, Real)):
        raise TypeError("fill_value must be a real scalar or None.")
    data = as_tensor(projections)
    if data.layout != torch.strided or data.is_nested or data.dtype not in (
        torch.float16, torch.bfloat16, torch.float32, torch.float64,
    ):
        raise TypeError("projections must be a dense float16, bfloat16, float32, or float64 array.")
    shape = (source.n_views, *source.detector_size)
    if data.ndim < 3 or tuple(data.shape[-3:]) != shape:
        raise ValueError(f"projections must have trailing (A,U,V) axes of shape {shape}.")

    orbit = _orbit(source, float(z), data.device)
    moment = None
    if method == "cone-consistency":
        moment = _estimate_moment(data, source, orbit, ray_chunk_size)
        if moment is None:
            method = "cone-linear"
    ((output, mask),) = _rebin_grid(data, target, orbit, method, ray_chunk_size, moment=moment)
    if fill_value is not None:
        output = torch.where(mask, output, float(fill_value))
    else:
        missing = int((~mask).sum())
        if missing:
            raise ValueError(f"{missing} target rays lack helical coverage. Set fill_value to handle gaps.")
    if isinstance(projections, np.ndarray):
        output, mask = output.numpy(), mask.numpy()
    return (output, mask) if return_mask else output


def helical_to_fan_slice(
    projections: TensorType, source: ConeBeamGeometry, target: FanBeamGeometry, *, z: float,
    method: _Method = "180li", fill_value: float | None = None, return_mask: bool = False,
    ray_chunk_size: int = _DEFAULT_RAY_CHUNK,
) -> _Result:
    """Approximate fan-beam line integrals on the axial plane at world coordinate ``z``.

    Input ends in ``(A,U,V)`` and output ends in the target's ``(A,U)``.
    ``z`` uses the source geometry's physical unit. The projected source orbit
    must be circular in XY with horizontal U and vertical V panel axes.
    ``180li`` uses both transverse orientations and ``360li`` uses the target
    orientation. ``cone-linear`` also interpolates between views that bracket
    zero signed cone slope, with ``180li`` as a per-ray fallback.
    ``cone-consistency`` additionally estimates the first-order slope error
    from two neighboring axial grids when a slope bracket is absent and a
    transverse boundary is supported. All methods interpolate across rows.

    Missing coverage raises unless ``fill_value`` is set. ``return_mask``
    also returns an unbatched geometry mask on the target grid. NumPy and Torch
    inputs preserve array type and dtype. Torch inputs stay on their device and
    are differentiable in the line integrals. ``ray_chunk_size`` bounds the
    number of target rays handled together.
    """
    if not isinstance(target, FanBeamGeometry):
        raise TypeError("target must be a FanBeamGeometry.")
    return _rebin(
        projections, source, target, z=z, method=method, fill_value=fill_value,
        return_mask=return_mask, ray_chunk_size=ray_chunk_size,
    )


def helical_to_parallel_slice(
    projections: TensorType, source: ConeBeamGeometry, target: ParallelBeamGeometry, *, z: float,
    method: _Method = "180li", fill_value: float | None = None, return_mask: bool = False,
    ray_chunk_size: int = _DEFAULT_RAY_CHUNK,
) -> _Result:
    """Approximate parallel line integrals directly on the axial plane at world ``z``.

    The options, shape conventions and coverage policy match
    :func:`helical_to_fan_slice`. This evaluates the target parallel rays in
    one pass through the helical data.
    """
    if not isinstance(target, ParallelBeamGeometry):
        raise TypeError("target must be a ParallelBeamGeometry.")
    return _rebin(
        projections, source, target, z=z, method=method, fill_value=fill_value,
        return_mask=return_mask, ray_chunk_size=ray_chunk_size,
    )
