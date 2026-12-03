"""Ordered subsets algebraic reconstruction with the matched Joseph operators."""

from __future__ import annotations

import math
import random
from typing import NamedTuple

import torch

from tactomo.core import TensorType

from ..components.projectors import ProjectionOperator
from ..config import OSSARTConfig
from ..geometry import ConeBeamGeometry, FanBeamGeometry, ParallelBeamGeometry
from ..types import ReconstructionMethod
from ._sart_masks import apply_clamp_activity, pack_clamp_activity
from .base import ReconstructionAlgorithm


_MAX_PINNED_ACTIVITY_BYTES = 64 * 1024**2


class _Subset(NamedTuple):
    indices: torch.Tensor
    view_a: torch.Tensor
    view_b: torch.Tensor
    inverse_rows: torch.Tensor
    inverse_columns: torch.Tensor | None

    @property
    def views(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.view_a, self.view_b


def _inverse_weights(weights: torch.Tensor) -> torch.Tensor:
    # Pixels and rays with zero sensitivity must contribute zero.
    return weights.reciprocal_().nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)


def _column_weights(projector, inverse_rows, views):
    return _inverse_weights(projector._adjoint_norm(torch.ones_like(inverse_rows), views))


def _subset_update(projector, image, measured, subset, relaxation):
    columns = subset.inverse_columns
    if columns is None:
        columns = _column_weights(projector, subset.inverse_rows, subset.views)
    residual = projector._project_norm(image, subset.views)
    residual.neg_().add_(measured.index_select(2, subset.indices)).mul_(subset.inverse_rows)
    correction = projector._adjoint_norm(residual, subset.views)
    image.add_(correction.mul_(columns), alpha=relaxation)


class _ClampArchive:
    """Record realized clamp decisions within a device storage budget."""

    def __init__(self, device_budget):
        self.masks = []
        self.device_budget = device_budget
        self.pinned_budget = _MAX_PINNED_ACTIVITY_BYTES
        self.copy_event = None

    def append(self, image):
        # Recomputing the pre-clamp image could change decisions near zero
        # because the native CUDA transpose uses floating-point atomics.
        packed = pack_clamp_activity(image)
        size = packed.numel()
        if not packed.is_cuda:
            self.masks.append(packed)
            return
        if size <= self.device_budget:
            self.device_budget -= size
            self.masks.append(packed)
            return
        host = self._try_pinned(size)
        if host is None:
            host = packed.cpu()
        else:
            host.copy_(packed, non_blocking=True)
            if self.copy_event is None:
                self.copy_event = torch.cuda.Event()
            self.copy_event.record(torch.cuda.current_stream(packed.device))
        self.masks.append(host)

    def _try_pinned(self, size):
        if size > self.pinned_budget:
            return None
        try:
            host = torch.empty(size, dtype=torch.uint8, device="cpu", pin_memory=True)
        except RuntimeError:
            self.pinned_budget = 0
            return None
        self.pinned_budget -= size
        return host

    def finish(self):
        # Saved-tensor hooks can inspect the host tensors immediately.
        if self.copy_event is not None:
            self.copy_event.synchronize()
        return self.masks


class _Replay(NamedTuple):
    projector: ProjectionOperator
    measurement_shape: torch.Size
    steps: tuple[tuple[int, float], ...]
    subset_count: int

    def unpack(self, saved):
        width = len(_Subset._fields)
        end = width * self.subset_count
        subsets = [_Subset(*saved[offset:offset + width]) for offset in range(0, end, width)]
        return subsets, saved[end:]


def _apply_mask(vector, mask):
    asynchronous = vector.is_cuda and mask.device.type == "cpu" and mask.is_pinned()
    packed = mask.to(device=vector.device, non_blocking=asynchronous)
    return apply_clamp_activity(vector, packed)


class _SARTJacobian(torch.autograd.Function):
    """Apply the realized linearized updates without recording a graph per step."""

    @staticmethod
    def forward(ctx, vector, replay, transpose, *saved):
        ctx.replay = replay
        ctx.transpose = transpose
        ctx.save_for_backward(*saved)
        subsets, activity = replay.unpack(saved)
        projector = replay.projector
        if not transpose:
            tangent = vector.new_zeros((*vector.shape[:2], *projector.image_shape))
            for step, (subset_index, relaxation) in enumerate(replay.steps):
                _subset_update(projector, tangent, vector, subsets[subset_index], relaxation)
                if activity:
                    tangent = _apply_mask(tangent, activity[step])
            return tangent

        gradient = vector
        measurement_gradient = vector.new_zeros(replay.measurement_shape)
        for step in range(len(replay.steps) - 1, -1, -1):
            subset_index, relaxation = replay.steps[step]
            subset = subsets[subset_index]
            if activity:
                gradient = _apply_mask(gradient, activity[step])
            columns = subset.inverse_columns
            if columns is None:
                columns = _column_weights(projector, subset.inverse_rows, subset.views)

            # If x' = x + λ C Aᵀ R (y - A x), set q = R A (λ C grad_x').
            # This step contributes q to grad_y and grad_x' - Aᵀ q to grad_x.
            weighted = (gradient * relaxation).mul_(columns)
            ray_gradient = projector._project_norm(weighted, subset.views).mul_(subset.inverse_rows)
            measurement_gradient.index_add_(2, subset.indices, ray_gradient)
            if step:
                del weighted, columns
                correction = projector._adjoint_norm(ray_gradient, subset.views)
                gradient = correction.neg_().add_(gradient)
        return measurement_gradient

    @staticmethod
    def backward(ctx, gradient):
        saved = ctx.saved_tensors
        result = _SARTJacobian.apply(gradient, ctx.replay, not ctx.transpose, *saved)
        return result, None, None, *((None,) * len(saved))


class _ReplayedSART(torch.autograd.Function):
    """Retain the realized update sequence and its clamp decisions."""

    @staticmethod
    def forward(ctx, measured, reconstructor):
        subsets = reconstructor._prepare_subsets(measured)
        steps = []
        activity = _ClampArchive(reconstructor.config.activity_cache_bytes) if reconstructor.config.nonnegative else None
        result = reconstructor._iterate(measured, subsets, steps=steps, activity=activity)
        ctx.replay = _Replay(reconstructor.projector, measured.shape, tuple(steps), len(subsets))
        ctx.save_for_backward(
            *(tensor for subset in subsets for tensor in subset),
            *(activity.finish() if activity is not None else ()),
        )
        return result

    @staticmethod
    def backward(ctx, gradient):
        return _SARTJacobian.apply(gradient, ctx.replay, True, *ctx.saved_tensors), None


class IterativeReconstruction(ReconstructionAlgorithm):
    """Common interface for iterative reconstruction."""

    def __init__(
        self, projector: ProjectionOperator, max_iterations: int = 50, tolerance: float = 1e-7
    ):
        super().__init__(projector)
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.convergence_history: list[float] = []


class SARTReconstructor(IterativeReconstruction):
    """OS-SART with matched row and column normalization.

    First-order backward replays the realized updates using at most the configured
    sensitivity cache. Nonnegative updates preserve one activity bit per
    voxel, batch item, channel, and realized update, with a CUDA tape budget.
    """

    def __init__(self, projector: ProjectionOperator, config: OSSARTConfig):
        super().__init__(projector, config.max_iterations, config.tolerance)
        self.validate_compatibility(ReconstructionMethod.SART)
        self.config = config

    def _build_subset_indices(self, device: torch.device, n_views: int) -> list[torch.Tensor]:
        n_subsets = min(self.config.n_subsets, n_views)
        if self.config.adaptive_subset_size:
            n_subsets = min(n_subsets, math.ceil(n_views / self.config.target_subset_size))
        if self.config.subset_mode == "interleaved":
            return [torch.arange(start, n_views, n_subsets, device=device) for start in range(n_subsets)]
        return list(torch.arange(n_views, device=device).tensor_split(n_subsets))

    @torch.no_grad()
    def _prepare_subsets(self, measured):
        indices = self._build_subset_indices(measured.device, self.geometry.n_views)
        sensitivity_bytes = math.prod(self.projector.image_shape) * measured.element_size()
        cached_subsets = self.config.sensitivity_cache_bytes // sensitivity_bytes
        view_tables = self.projector._ray_view_tensors()
        ones_image = measured.new_ones((1, 1, *self.projector.image_shape))
        subsets = []
        for number, index in enumerate(indices):
            views = tuple(table.index_select(0, index) for table in view_tables)
            rows = _inverse_weights(self.projector._project_norm(ones_image, views))
            columns = _column_weights(self.projector, rows, views) if number < cached_subsets else None
            subsets.append(_Subset(index, *views, rows, columns))
        return subsets

    def _iterate(self, measured, subsets, *, steps=None, activity=None):
        reconstruction = measured.new_zeros((*measured.shape[:2], *self.projector.image_shape))
        rng = random.Random(self.config.shuffle_seed)
        history: list[float] = []
        deferred_fidelity = []
        for iteration in range(self.max_iterations):
            relaxation = max(
                self.config.relaxation_min,
                self.config.relaxation * self.config.relaxation_decay**iteration,
            )
            order = list(range(len(subsets)))
            if self.config.shuffle_subsets:
                rng.shuffle(order)

            for index in order:
                _subset_update(self.projector, reconstruction, measured, subsets[index], relaxation)
                if self.config.nonnegative:
                    if activity is not None:
                        activity.append(reconstruction)
                    reconstruction.clamp_min_(0.0)
                if steps is not None:
                    steps.append((index, relaxation))

            with torch.no_grad():
                errors = []
                for subset in subsets:
                    difference = self.projector._project_norm(reconstruction, subset.views)
                    difference.sub_(measured.index_select(2, subset.indices))
                    errors.append(difference.square_().sum())
                    del difference
                fidelity = torch.stack(errors).sum() / measured.numel()

            if self.tolerance == 0:
                deferred_fidelity.append(fidelity)
                continue
            error = fidelity.item()
            if not math.isfinite(error):
                raise RuntimeError(f"OS-SART produced a non-finite residual at iteration {iteration + 1}.")
            history.append(error)
            if len(history) > 1 and abs(history[-2] - error) < self.tolerance:
                break

        if deferred_fidelity:
            history = torch.stack(deferred_fidelity).tolist()
            if not all(map(math.isfinite, history)):
                raise RuntimeError("OS-SART produced a non-finite residual.")

        self.convergence_history = history
        return reconstruction

    def reconstruct(self, sinogram: TensorType) -> TensorType:
        """Reconstruct all batch items with the same subset sequence."""
        measured, layout = self.projector._prepare_sinogram_input(sinogram)
        if not measured.numel():
            self.convergence_history = []
            reconstruction = self.projector._adjoint_norm(measured)
        elif torch.is_grad_enabled() and measured.requires_grad:
            reconstruction = _ReplayedSART.apply(measured, self)
        else:
            reconstruction = self._iterate(measured, self._prepare_subsets(measured))
        return self.projector._restore_output(reconstruction, layout)


class ParallelBeamSARTReconstructor(SARTReconstructor):
    """OS-SART for parallel-beam projection."""

    def __init__(self, projector: ProjectionOperator, config: OSSARTConfig):
        if not isinstance(projector.geometry, ParallelBeamGeometry):
            raise TypeError("ParallelBeamSARTReconstructor expects parallel-beam geometry.")
        super().__init__(projector, config)


class FanBeamSARTReconstructor(SARTReconstructor):
    """OS-SART for fan-beam projection."""

    def __init__(self, projector: ProjectionOperator, config: OSSARTConfig):
        if not isinstance(projector.geometry, FanBeamGeometry):
            raise TypeError("FanBeamSARTReconstructor expects fan-beam geometry.")
        super().__init__(projector, config)


class ConeBeamSARTReconstructor(SARTReconstructor):
    """OS-SART for cone-beam projection."""

    def __init__(self, projector: ProjectionOperator, config: OSSARTConfig):
        if not isinstance(projector.geometry, ConeBeamGeometry):
            raise TypeError("ConeBeamSARTReconstructor expects cone-beam geometry.")
        super().__init__(projector, config)
