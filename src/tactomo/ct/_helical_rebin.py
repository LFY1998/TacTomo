"""Projection-domain interpolation onto an axial fan or parallel grid."""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator
from numbers import Integral, Real
from typing import Literal, NamedTuple

import numpy as np
import torch

from tactomo.core import ExecutionConfig, TensorType
from tactomo.core.tensors import as_tensor

from ._helical_consistency import _auxiliary_grid, _cone_moment, _sample_moment
from ._helical_stencil import HelicalInterpolation, RayStencil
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


def _pair_weights(fraction: torch.Tensor) -> torch.Tensor:
    return torch.stack((1 - fraction, fraction), dim=-1)


def _row_stencil(
    samples: _Samples, distance: torch.Tensor, chosen: tuple[torch.Tensor, torch.Tensor],
    row: torch.Tensor, row_weights: torch.Tensor, source_shape: tuple[int, int, int],
) -> RayStencil:
    _, nu, nv = source_shape
    v = torch.where(samples.reversed_rows[chosen], nv - 1 - row, row).long()
    u = samples.u[chosen]
    u_low = u.floor().long()
    base = samples.views[chosen] * nu
    indices = torch.stack(((base + u_low) * nv + v, (base + u.ceil().long()) * nv + v), dim=-1)
    if math.prod(source_shape) <= 2**31:
        indices = indices.int()

    dz = samples.first_height[chosen] + row * samples.row_height[chosen] - samples.source_z[chosen]
    horizontal = torch.rsqrt(1 + (dz / distance[:, None, None]).square())
    view_weights = _pair_weights(samples.view_weight[chosen])
    weights = row_weights[..., None] * view_weights * horizontal
    weights = weights[..., None] * _pair_weights(u - u_low)
    return RayStencil(indices.flatten(1), weights.flatten(1))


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


def _interpolation_stencil(
    samples: _Samples, distance: torch.Tensor, reachable: torch.Tensor, method: _Method,
    source_shape: tuple[int, int, int],
) -> tuple[RayStencil, torch.Tensor, torch.Tensor | None]:
    nv = source_shape[-1]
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

    rays = torch.arange(len(distance), device=distance.device)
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
        fraction = torch.where(bracketed, cone_weight, _zero_weight(h_low[:, 0], h_high[:, 1]))
        # With no opposing slope, use only the low row of the first view and
        # the high row of the second view, as in the original 180° interpolation.
        vertical = _zero_weight(h_low, h_high)
        fallback = torch.stack((torch.zeros_like(fraction), torch.ones_like(fraction)), dim=-1)
        vertical = torch.where(bracketed[:, None], vertical, fallback)
        weights = (_pair_weights(fraction)[..., None] * _pair_weights(vertical)).flatten(1)
        stencil = _row_stencil(samples, distance, chosen, rows, weights, source_shape)
        slope = None
        if method == "cone-consistency":
            orientation = torch.where(selected[1] < source_z.shape[-1] // 2, 1.0, -1.0)
            height = torch.stack((h_low[:, 0], h_high[:, 1]), dim=-1)
            signed = orientation * (height - source_z[selected]) / distance[:, None]
            slope = torch.where(bracketed, 0.0, torch.lerp(signed[:, 0], signed[:, 1], fraction))
        return stencil, covered, slope

    chosen = (rays[:, None], torch.stack((low, high), dim=-1))
    row = torch.stack((lower[rays, low], upper[rays, high]), dim=-1)[..., None]
    axial_weight = _zero_weight(h_lower[rays, low], h_upper[rays, high])
    stencil = _row_stencil(samples, distance, chosen, row, _pair_weights(axial_weight), source_shape)
    return stencil, covered, None


class _MomentQuery(NamedTuple):
    theta: torch.Tensor
    offset: torch.Tensor
    slope: torch.Tensor


class _Block(NamedTuple):
    stencil: RayStencil
    covered: torch.Tensor
    correction: _MomentQuery | None


def _grid_blocks(
    source_shape: tuple[int, int, int], target: _PlanarGeometry, orbit: _Orbit, method: _Method,
    ray_chunk_size: int, offsets: tuple[float, ...] = (0.0,),
) -> Iterator[_Block]:
    device = orbit.views.device
    fan = isinstance(target, FanBeamGeometry)
    vectors = target.view_vectors.reshape(-1, 3, 2).copy()
    vectors[:, 1] -= orbit.center
    if fan:
        vectors[:, 0] -= orbit.center
    planar = torch.as_tensor(vectors, device=device)
    # Bound the candidate workspace as well as the number of target rays per chunk.
    candidates = len(orbit.turns) * (1 if method == "360li" else 2)
    chunk_size = min(int(ray_chunk_size), max(1, 524288 // candidates))
    size = target.n_views * target.n_detectors
    for start in range(0, size, chunk_size):
        rays = torch.arange(start, min(start + chunk_size, size), device=device)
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
        geometry = _samples(orbit, theta, gamma, distance, source_shape[1:], method)
        for shift in offsets:
            # Both neighboring axial planes share every transverse intersection.
            at_z = geometry
            if shift:
                at_z = geometry._replace(source_z=geometry.source_z - shift, first_height=geometry.first_height - shift)
            stencil, covered, slope = _interpolation_stencil(at_z, distance, reachable, method, source_shape)
            correction = None if slope is None else _MomentQuery(theta + math.pi / 2, offset, slope)
            yield _Block(stencil, covered, correction)


def _validate_geometry(source, target, z, method, ray_chunk_size):
    if not isinstance(source, ConeBeamGeometry):
        raise TypeError("source must be a ConeBeamGeometry.")
    if not isinstance(target, (FanBeamGeometry, ParallelBeamGeometry)):
        raise TypeError("target must be a FanBeamGeometry or ParallelBeamGeometry.")
    if source.unit != target.unit:
        raise ValueError("Source and target geometries must use the same physical unit.")
    finite_real("z", z)
    if method not in ("180li", "360li", "cone-linear", "cone-consistency"):
        raise ValueError("method must be '180li', '360li', 'cone-linear', or 'cone-consistency'.")
    if isinstance(ray_chunk_size, bool) or not isinstance(ray_chunk_size, Integral) or ray_chunk_size <= 0:
        raise ValueError("ray_chunk_size must be a positive integer.")


def _projection_tensor(projections, shape, fill_value):
    if fill_value is not None and (isinstance(fill_value, bool) or not isinstance(fill_value, Real)):
        raise TypeError("fill_value must be a real scalar or None.")
    data = as_tensor(projections)
    if data.layout != torch.strided or data.is_nested or data.dtype not in (
        torch.float16, torch.bfloat16, torch.float32, torch.float64,
    ):
        raise TypeError("projections must be a dense float16, bfloat16, float32, or float64 array.")
    if data.ndim < 3 or tuple(data.shape[-3:]) != shape:
        raise ValueError(f"projections must have trailing (A,U,V) axes of shape {shape}.")
    return data


def _apply_blocks(
    data: torch.Tensor, blocks: Iterable[_Block], target_shape: tuple[int, int],
    auxiliary: tuple[ParallelBeamGeometry, float] | None, interpolation: HelicalInterpolation | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    leading = data.shape[:-3]
    if interpolation is None:
        # Stream one-shot inference, discarding each block's geometry immediately.
        projected = ((block, block.stencil.sample(data)) for block in blocks)
    else:
        projected = zip(blocks, interpolation(data))

    moment = None
    if auxiliary is not None:
        grid, delta = auxiliary
        shape = (grid.n_views, grid.n_detectors)
        below, above, valid = [], [], []
        remaining = math.prod(shape)
        while remaining:
            low, first = next(projected)
            high, second = next(projected)
            below.append(first)
            above.append(second)
            valid.append(low.covered & high.covered)
            remaining -= first.shape[-1]
        moment = _cone_moment(
            torch.cat(below, -1).reshape(*leading, *shape),
            torch.cat(above, -1).reshape(*leading, *shape),
            torch.cat(valid).reshape(shape), delta, grid.detector_spacing,
        )

    results, masks = [], []
    for block, value in projected:
        if block.correction is not None:
            theta, offset, slope = block.correction
            correction = _sample_moment(moment, theta, offset)
            value = value - slope.to(correction.dtype) * correction
        results.append(value.to(data.dtype))
        masks.append(block.covered)
    output = torch.cat(results, dim=-1).reshape(*leading, *target_shape)
    return output, torch.cat(masks).reshape(target_shape)


def _output(output, mask, fill_value, return_mask, numpy_input):
    if fill_value is not None:
        output = torch.where(mask, output, float(fill_value))
        # torch.where saves its condition for backward. A caller may refine
        # the returned coverage in place, for instance to exclude bad bins.
        if return_mask and output.requires_grad:
            mask = mask.clone()
    else:
        missing = int((~mask).sum())
        if missing:
            raise ValueError(f"{missing} target rays lack helical coverage. Set fill_value to handle gaps.")
    if numpy_input:
        output, mask = output.numpy(), mask.numpy()
    return (output, mask) if return_mask else output


def _prepare(source, target, z, method, ray_chunk_size, device, *, cache=False):
    orbit = _orbit(source, float(z), device)
    shape = (source.n_views, *source.detector_size)
    auxiliary = None
    if method == "cone-consistency":
        auxiliary = _auxiliary_grid(source, orbit.center, orbit.angle_end / (source.n_views - 1))
        if auxiliary is None:
            method = "cone-linear"

    target_blocks = _grid_blocks(shape, target, orbit, method, ray_chunk_size)
    if cache and auxiliary is not None:
        target_blocks = tuple(target_blocks)
        # Test once at plan construction. If every covered ray already has
        # zero effective slope the two extra axial planes cannot affect it.
        needs_moment = torch.stack([
            ((block.correction.slope != 0) & block.covered).any() for block in target_blocks
        ]).any()
        if not needs_moment:
            auxiliary = None
            target_blocks = tuple(block._replace(correction=None) for block in target_blocks)

    def blocks():
        if auxiliary is not None:
            grid, delta = auxiliary
            yield from _grid_blocks(shape, grid, orbit, "cone-linear", ray_chunk_size, (-delta, delta))
        yield from target_blocks

    return auxiliary, blocks()


class HelicalRebinPlan:
    """Precompute the fixed projection geometry for repeated axial rebins.

    Construct on the same device as the input (CPU by default). The plan
    accepts new projections with arbitrary leading axes and floating dtype.
    It retains the interpolation tables for one Z coordinate and target grid.
    Data-dependent cone consistency and boundary checks run on every call.
    """

    @torch.inference_mode(False)
    def __init__(
        self, source: ConeBeamGeometry, target: _PlanarGeometry, *, z: float, method: _Method = "180li",
        ray_chunk_size: int = _DEFAULT_RAY_CHUNK, device: torch.device | str = "cpu",
    ):
        _validate_geometry(source, target, z, method, ray_chunk_size)
        device = ExecutionConfig(device=device).resolve_device()
        self._source_shape = (source.n_views, *source.detector_size)
        self._target_shape = (target.n_views, target.n_detectors)
        self._auxiliary, blocks = _prepare(source, target, z, method, ray_chunk_size, device, cache=True)
        self._blocks = tuple(blocks)
        self._interpolation = HelicalInterpolation(
            self._source_shape, tuple(block.stencil for block in self._blocks),
        )
        self.device = self._blocks[0].covered.device
        self._stream = torch.cuda.current_stream(self.device) if self.device.type == "cuda" else None
        self._ready = self._stream.record_event() if self._stream else None

    def __call__(
        self, projections: TensorType, *, fill_value: float | None = None, return_mask: bool = False,
    ) -> _Result:
        """Apply the plan, preserving dtype, device, leading axes and input gradients."""
        data = _projection_tensor(projections, self._source_shape, fill_value)
        if data.device != self.device:
            raise ValueError(f"HelicalRebinPlan is on {self.device}, projections are on {data.device}.")
        if self._stream is not None:
            stream = torch.cuda.current_stream(self.device)
            if stream != self._stream:
                stream.wait_event(self._ready)
                for block in self._blocks:
                    for tensor in (*block.stencil, block.covered, *(block.correction or ())):
                        tensor.record_stream(stream)
        output, mask = _apply_blocks(data, self._blocks, self._target_shape, self._auxiliary, self._interpolation)
        return _output(output, mask, fill_value, return_mask, isinstance(projections, np.ndarray))


def _rebin(
    projections: TensorType, source: ConeBeamGeometry, target: _PlanarGeometry, *,
    z: float, method: _Method, fill_value: float | None, return_mask: bool, ray_chunk_size: int,
) -> _Result:
    _validate_geometry(source, target, z, method, ray_chunk_size)
    shape = (source.n_views, *source.detector_size)
    data = _projection_tensor(projections, shape, fill_value)
    auxiliary, blocks = _prepare(source, target, z, method, ray_chunk_size, data.device)
    interpolation = None
    if torch.is_grad_enabled() and data.requires_grad:
        blocks = tuple(blocks)
        interpolation = HelicalInterpolation(shape, tuple(block.stencil for block in blocks))
    output, mask = _apply_blocks(data, blocks, (target.n_views, target.n_detectors), auxiliary, interpolation)
    return _output(output, mask, fill_value, return_mask, isinstance(projections, np.ndarray))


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
