"""Differentiable ray integration and image sampling of continuous 2D fields."""

from __future__ import annotations

from collections.abc import Callable
from numbers import Integral
from typing import Literal

import torch
from torch.utils.checkpoint import checkpoint as recompute

from tactomo.core import ExecutionConfig, TensorType

from ._continuous_rays import centered_planar_vectors, clip_planar_rays, planar_ray_data
from ._continuous_sampling import CTRayBatch, as_planar_ray_indices, sample_planar_rays, validate_ray_generator
from .geometry import FanBeamGeometry, ParallelBeamGeometry
from .geometry.base import fixed_tuple, positive_count

__all__ = ["ContinuousCTProjector", "CTRayBatch"]


_POINTS_PER_CHUNK = 65_536


class ContinuousCTProjector:
    """Evaluate line integrals and images of an external scalar PyTorch field.

    The field accepts ``(N, 2)`` coordinates in ``(x, y)`` order and returns
    one real floating-point value per point, in shape ``(N,)`` or ``(N, 1)``.
    Field evaluations must be pointwise. Its trainable parameters stay in the
    caller's model and both methods follow the current PyTorch gradient mode.

    Physical coordinates use the geometry's world-unit convention. Normalized
    coordinates map the fixed field-of-view edges to ``[-1, 1]`` independently
    along X and Y. In both cases integrals use physical ray lengths. All outputs
    are Torch tensors and field coordinates and results use the given ``dtype``.
    """

    @torch.inference_mode(False)
    def __init__(
        self,
        geometry: ParallelBeamGeometry | FanBeamGeometry,
        *,
        device: torch.device | str | None = None,
        coordinates: Literal["physical", "normalized"] = "physical",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if not isinstance(geometry, (ParallelBeamGeometry, FanBeamGeometry)):
            raise TypeError("geometry must be a ParallelBeamGeometry or FanBeamGeometry")
        if not isinstance(coordinates, str) or coordinates not in ("physical", "normalized"):
            raise ValueError("coordinates must be 'physical' or 'normalized'")
        if dtype not in (torch.float32, torch.float64):
            raise TypeError("dtype must be torch.float32 or torch.float64")
        self._geometry = geometry
        self._fan = isinstance(geometry, FanBeamGeometry)
        self._coordinates = coordinates
        self._dtype = dtype
        device = ExecutionConfig(device=device).resolve_device()
        self._vectors, self._center, self._half_extent = planar_ray_data(geometry, device)

    @property
    def geometry(self) -> ParallelBeamGeometry | FanBeamGeometry:
        return self._geometry

    @property
    def device(self) -> torch.device:
        return self._vectors.device

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    @property
    def image_shape(self) -> tuple[int, int]:
        """Reference image shape ``(H, W)`` for the fixed field of view."""
        return self._geometry.img_size_2d

    @property
    def projection_shape(self) -> tuple[int, int]:
        """Acquired sinogram shape ``(A, U)`` in native geometry order."""
        return self._geometry.n_angles, self._geometry.n_detectors

    def sample_rays(
        self,
        measurements: TensorType,
        ray_count: int,
        *,
        valid_mask: TensorType | None = None,
        replacement: bool = True,
        generator: torch.Generator | None = None,
    ) -> CTRayBatch:
        """Select measured rays and gather values with the same indices.

        Measurements and optional Boolean mask have shape ``(A, U)``.
        Returned indices use ``view * n_detectors + detector``. Repeated
        selections keep their order and carry the corresponding repeated value.
        """
        return sample_planar_rays(
            measurements, ray_count, projection_shape=self.projection_shape, device=self.device,
            valid_mask=valid_mask, replacement=replacement, generator=generator,
        )

    def _evaluate(self, field, points):
        values = field(points.reshape(-1, 2).to(self.dtype))
        count = points.numel() // 2
        if not isinstance(values, torch.Tensor) or values.is_nested or values.shape not in ((count,), (count, 1)):
            raise ValueError("field must return a Torch tensor of shape (N,) or (N, 1)")
        if values.device != self.device or not values.is_floating_point() or values.layout != torch.strided:
            raise ValueError("field must return a real floating-point tensor on the projector device")
        return values.reshape(points.shape[:-1]).to(self.dtype)

    def project(
        self,
        field: Callable[[torch.Tensor], torch.Tensor],
        ray_indices: TensorType | None = None,
        *,
        view_vectors: torch.Tensor | None = None,
        samples_per_ray: int = 64,
        jitter: bool = False,
        generator: torch.Generator | None = None,
        ray_chunk_size: int | None = None,
        checkpoint: bool = False,
    ) -> torch.Tensor:
        """Integrate selected rays by uniform stratified quadrature in the FOV.

        Omit ``ray_indices`` for a full ``(A, U)`` sinogram or pass a flat
        1D Torch or NumPy integer array for a result in selection order. An empty
        selection returns an empty tensor. By default each stratum is sampled
        at its midpoint. Jitter uses an independent random offset per ray
        occurrence, shared across that ray's strata, and is independent of
        ``ray_chunk_size`` for a fixed generator state and ray selection.

        Optional ``view_vectors`` are differentiable poses in the same world
        coordinates and ``(A, 6)`` order as ``geometry.view_vectors``. Pass all
        views even for selected rays. The image center and FOV remain fixed.
        Ray clipping is piecewise differentiable away from changes of face
        or visibility. With no override, reuse the fixed geometry tables.

        By default the number of rays per chunk targets 65,536 field points.
        With ``checkpoint=True``, recompute the coordinates and field
        activations per chunk during ordinary eager autograd backward.
        """
        positive_count("samples_per_ray", samples_per_ray)
        samples_per_ray = int(samples_per_ray)
        if ray_chunk_size is None:
            ray_chunk_size = max(1, _POINTS_PER_CHUNK // samples_per_ray)
        positive_count("ray_chunk_size", ray_chunk_size)
        if not isinstance(jitter, bool) or not isinstance(checkpoint, bool):
            raise TypeError("jitter and checkpoint must be bools")

        views, detectors = self.projection_shape
        vectors = self._vectors if view_vectors is None else centered_planar_vectors(
            view_vectors, self._center, views, fan=self._fan,
        )
        full = ray_indices is None
        indices = (
            torch.arange(views * detectors, device=self.device) if full else
            as_planar_ray_indices(ray_indices, projection_shape=self.projection_shape, device=self.device)
        )
        if not indices.numel():
            return vectors[:0, 0].to(self.dtype, copy=True)
        if jitter:
            validate_ray_generator(generator, self.device)
            offsets = torch.rand(indices.shape, device=self.device, dtype=torch.float64, generator=generator)
        else:
            offsets = self._center.new_tensor(0.5).expand_as(indices)
        strata = torch.arange(samples_per_ray, device=self.device, dtype=torch.float64)

        def integrate(ray_ids, phase, poses):
            entry, displacement, lengths = clip_planar_rays(
                poses, self._half_extent, detectors, ray_ids, fan=self._fan,
            )
            fractions = (strata + phase[:, None]) / samples_per_ray
            relative = entry[:, None, :] + fractions[..., None] * displacement[:, None, :]
            if self._coordinates == "normalized":
                points = (relative / self._half_extent).clamp(-1, 1)
            else:
                points = relative.clamp(-self._half_extent, self._half_extent) + self._center
            average = self._evaluate(field, points).mean(dim=-1)
            return torch.where(lengths > 0, average * lengths.to(self.dtype), 0)

        use_checkpoint = checkpoint and torch.is_grad_enabled()
        chunks = zip(indices.split(int(ray_chunk_size)), offsets.split(int(ray_chunk_size)))
        result = torch.cat([
            recompute(integrate, rays, phase, vectors, use_reentrant=False)
            if use_checkpoint else integrate(rays, phase, vectors)
            for rays, phase in chunks
        ])
        return result.reshape(self.projection_shape) if full else result

    def render(
        self,
        field: Callable[[torch.Tensor], torch.Tensor],
        image_shape: int | tuple[int, int] | None = None,
        *,
        point_chunk_size: int | None = None,
        checkpoint: bool = False,
    ) -> torch.Tensor:
        """Evaluate the field at pixel centers of a differentiable ``(H, W)`` image.

        The field of view stays fixed when the resolution changes. The image's
        columns and rows increase with X and Y respectively. Omit the shape for
        the geometry's reference resolution or pass a square size or ``(H, W)``.
        ``checkpoint=True`` recomputes each block during training backward.
        """
        if image_shape is None:
            height, width = self.image_shape
        elif isinstance(image_shape, Integral):
            height = width = image_shape
        else:
            height, width = fixed_tuple("image_shape", image_shape, 2)
        positive_count("image height", height)
        positive_count("image width", width)
        height, width = int(height), int(width)
        if point_chunk_size is None:
            point_chunk_size = _POINTS_PER_CHUNK
        positive_count("point_chunk_size", point_chunk_size)
        if not isinstance(checkpoint, bool):
            raise TypeError("checkpoint must be a bool")

        def evaluate_pixels(start, stop, center):
            pixels = torch.arange(start, stop, device=center.device)
            columns = (pixels % width).to(torch.float64)
            rows = (pixels // width).to(torch.float64)
            points = torch.stack(((2 * columns + 1) / width - 1, (2 * rows + 1) / height - 1), dim=-1)
            if self._coordinates == "physical":
                points = points * self._half_extent + center
            return self._evaluate(field, points)

        use_checkpoint = checkpoint and torch.is_grad_enabled()
        size = height * width
        point_chunk_size = int(point_chunk_size)
        chunks = (
            (start, min(size, start + point_chunk_size), self._center)
            for start in range(0, size, point_chunk_size)
        )
        return torch.cat([
            recompute(evaluate_pixels, *args, use_reentrant=False) if use_checkpoint else evaluate_pixels(*args)
            for args in chunks
        ]).reshape(height, width)
