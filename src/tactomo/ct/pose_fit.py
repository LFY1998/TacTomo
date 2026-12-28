"""Small-parameter, robust CT geometry calibration from a fixed reference image."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math

import torch

from ..core import TensorType
from ..core.tensors import as_tensor
from ._continuous_sampling import as_planar_ray_indices
from .differentiable import project_with_poses
from .geometry import ConeBeamGeometry, FanBeamGeometry, ParallelBeamGeometry
from .geometry.base import finite_real, positive_count
from .types import TensorLayout


@dataclass(frozen=True)
class PoseFit:
    """Detached final estimate, accepted mean losses and local rank diagnostic."""

    parameters: torch.Tensor
    view_vectors: torch.Tensor
    loss_history: tuple[float, ...]
    jacobian_rank: int
    status: str


def _fixed(value, name, *, mask=False):
    data = as_tensor(value)
    if (data.layout != torch.strided or data.is_quantized or data.is_nested
            or not (data.dtype in (torch.float32, torch.float64) or (mask and data.dtype == torch.bool))):
        raise TypeError(f"{name} must be a dense float32 or float64 array" + (" or Boolean mask." if mask else "."))
    return data.detach()


def _samples(array, ray_shape, ids, device):
    # Index before the transfer. In particular a broadcast mask should not
    # first be flattened into a dense copy of a full cone acquisition.
    if ids is not None:
        coordinates = torch.unravel_index(ids.to(array.device), ray_shape)
        array = array[(..., *coordinates)]
    else:
        array = array.flatten(-len(ray_shape))
    return array.to(device=device, dtype=torch.float64)


def _observations(measurements, weights, selection, leading, ray_shape, device):
    full = (*leading, *ray_shape)
    data = _fixed(measurements, "measurements")
    if data.shape != full:
        raise ValueError(f"measurements must have the full acquisition shape {full}.")
    ids = None
    if selection is not None:
        ids = as_planar_ray_indices(
            selection, projection_shape=(ray_shape[0], math.prod(ray_shape[1:])), device=device,
        )
    y = _samples(data, ray_shape, ids, device)
    if weights is None:
        weight = y.new_ones(()).expand_as(y)
    else:
        raw = _fixed(weights, "weights", mask=True)
        try:
            raw = raw.expand(full)
        except RuntimeError as exc:
            raise ValueError("weights must broadcast to the full acquisition shape.") from exc
        weight = _samples(raw, ray_shape, ids, device)
    total = weight.sum()
    if not bool((weight >= 0).all() & total.isfinite() & (total > 0)):
        raise ValueError("Selected weights must be finite, nonnegative and have positive sum.")
    y = torch.where(weight > 0, y, 0)
    if not bool(y.isfinite().all()):
        raise ValueError("Active measurements must be finite.")
    return ids, y, weight, total


def _objective(project, p, ids, data, weights, total, chunk, delta, *, linearize):
    """Accumulate weighted normal equations, retaining only one Jacobian block."""
    count = p.numel()
    loss = p.new_zeros(())
    h = p.new_zeros((count, count))
    gradient = p.new_zeros(count)
    for start in range(0, data.size(-1), chunk):
        stop = min(start + chunk, data.size(-1))
        rays = torch.arange(start, stop, device=p.device) if ids is None else ids[start:stop]
        observed = data[..., start:stop].reshape(-1)
        w = weights[..., start:stop].reshape(-1)
        if linearize:
            jacobian, predicted = torch.func.jacfwd(project, has_aux=True)(p, rays)
            jacobian = jacobian.double()
        else:
            predicted, _ = project(p, rays)
        residual = predicted.double() - observed
        if delta is None:
            loss += 0.5 * w.dot(residual.square())
        else:
            magnitude = residual.abs()
            clipped = magnitude.clamp_max(delta)
            loss += w.dot(clipped * (magnitude - 0.5 * clipped))
            w = w * (delta / magnitude.clamp_min(delta))
        if linearize:
            weighted = jacobian.T * w
            h += weighted @ jacobian
            gradient += weighted @ residual
            del jacobian, weighted
    return loss / total, h / total, gradient / total


@torch.inference_mode(False)
@torch.no_grad()
def fit_ct_poses(
    image: torch.Tensor,
    geometry: ParallelBeamGeometry | FanBeamGeometry | ConeBeamGeometry,
    measurements: TensorType,
    initial: TensorType,
    poses: Callable[[torch.Tensor], torch.Tensor],
    *,
    layout: str | TensorLayout = "BCHW",
    ray_indices: TensorType | None = None,
    weights: TensorType | None = None,
    ray_chunk_size: int | None = None,
    huber_delta: float | None = None,
    max_iterations: int = 12,
    damping: float = 1e-3,
    tolerance: float = 1e-6,
) -> PoseFit:
    """Fit a low-dimensional pose model with damped Gauss-Newton updates.

    poses maps a 1-D float64 tensor on the image device to physical per-view
    vectors. It must support torch.func.jacfwd and produce valid poses. The
    image and observations are fixed. Supply full AU or AUV measurements
    including declared leading axes, even when selecting training rays.
    Zero weights mask missing observations. Scaling all weights equally has
    no effect. huber_delta is in line-integral units.

    The fit is detached. For end-to-end training use project_with_poses.
    Check status and jacobian_rank before applying the fitted parameters.
    """
    if not isinstance(geometry, (ParallelBeamGeometry, FanBeamGeometry, ConeBeamGeometry)):
        raise TypeError("Expected parallel, fan or cone CT geometry.")
    if not isinstance(image, torch.Tensor):
        raise TypeError("image must be a Torch tensor.")
    image = _fixed(image, "image")
    layout = TensorLayout(layout)
    cone = isinstance(geometry, ConeBeamGeometry)
    shape = geometry.volume_size if cone else geometry.img_size_2d
    leading = tuple(image.shape[:len(layout.leading_axes)])
    if layout.spatial_rank != len(shape) or image.ndim != len(layout) or image.shape != (*leading, *shape):
        raise ValueError(f"Expected image layout {layout.value} with spatial shape {shape}.")
    if not callable(poses):
        raise TypeError("poses must be callable.")
    p = _fixed(initial, "initial").to(device=image.device, dtype=torch.float64).clone()
    if p.ndim != 1 or not p.numel() or not bool(p.isfinite().all()):
        raise ValueError("initial must be a nonempty finite parameter vector.")
    positive_count("max_iterations", max_iterations)
    finite_real("damping", damping, positive=True)
    finite_real("tolerance", tolerance, positive=True)
    if huber_delta is not None:
        finite_real("huber_delta", huber_delta, positive=True)
    if ray_chunk_size is None:
        ray_chunk_size = max(1, 262144 // (max(shape) * max(1, math.prod(leading)) * p.numel()))
    positive_count("ray_chunk_size", ray_chunk_size)
    detector = geometry.detector_size if cone else (geometry.n_detectors,)
    observations = _observations(
        measurements, weights, ray_indices, leading, (geometry.n_views, *detector), image.device,
    )

    def project(parameters, rays):
        value = project_with_poses(
            image, geometry, poses(parameters), layout=layout, ray_indices=rays, ray_chunk_size=ray_chunk_size,
        ).reshape(-1)
        return value, value

    def objective(parameters, linearize):
        return _objective(project, parameters, *observations, ray_chunk_size, huber_delta, linearize=linearize)

    history = []
    identity = torch.eye(p.numel(), device=p.device, dtype=p.dtype)
    for step in range(max_iterations + 1):
        cost, h, gradient = objective(p, True)
        if not bool(cost.isfinite() & h.isfinite().all() & gradient.isfinite().all()):
            raise ValueError("Nonfinite projection or pose derivative. Check the image and pose model.")
        history.append(float(cost))
        # Measure column dependence independently of the parameters' units.
        scale = h.diag().clamp_min(0).sqrt()
        scale = torch.where(scale == 0, 1, scale)
        normal = h / scale / scale[:, None]
        spectrum = torch.linalg.eigvalsh(normal)
        rank = int((spectrum > spectrum[-1] * 1e-12).sum())
        if rank < p.numel():
            status = "rank_deficient"
            break
        if step == max_iterations:
            status = "max_iterations"
            break
        status = "stalled"
        for trial in range(8):
            update = torch.linalg.solve(normal + damping * identity, -gradient / scale) / scale
            if bool(update.norm() <= tolerance * (1 + p.norm())):
                if not trial:
                    status = "converged"
                break
            candidate = p + update
            proposed, _, _ = objective(candidate, False)
            if bool(proposed < cost):
                p = candidate
                damping = max(damping / 3, 1e-12)
                status = "accepted"
                break
            damping *= 10
        if status != "accepted":
            break
    return PoseFit(p, poses(p).detach().clone(), tuple(history), rank, status)
